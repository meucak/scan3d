package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
)

type Config struct {
	Port             string
	BackendContainer string
	BackendURL       string
	DockerSock       string
	IdleTimeout      time.Duration
	WakeTimeout      time.Duration
	StopTimeoutSec   int
	ReaperInterval   time.Duration
	GateSecret       string
	AppVersion       string
	GithubPagesURL   string
	TunnelStatusPath string
	BeaconConfigPath string
	BeaconStatusPath string
	TunnelMetricsURL string
}

type BackendController interface {
	IsRunning(ctx context.Context) (bool, error)
	Start(ctx context.Context) error
	Stop(ctx context.Context) error
	WaitHealthy(ctx context.Context) error
	ActiveJobs(ctx context.Context) (int, error)
}

type DockerBackend struct {
	container      string
	backendURL     string
	gateSecret     string
	stopTimeoutSec int
	dockerHTTP     *http.Client
	backendHTTP    *http.Client
}

func NewDockerBackend(cfg Config) *DockerBackend {
	dialer := &net.Dialer{Timeout: 4 * time.Second}
	unixTransport := &http.Transport{
		DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
			return dialer.DialContext(ctx, "unix", cfg.DockerSock)
		},
	}
	return &DockerBackend{
		container:      cfg.BackendContainer,
		backendURL:     strings.TrimRight(cfg.BackendURL, "/"),
		gateSecret:     cfg.GateSecret,
		stopTimeoutSec: cfg.StopTimeoutSec,
		dockerHTTP: &http.Client{
			Transport: unixTransport,
			Timeout:   time.Duration(cfg.StopTimeoutSec+15) * time.Second,
		},
		backendHTTP: &http.Client{
			Timeout: 3 * time.Second,
		},
	}
}

func (d *DockerBackend) IsRunning(ctx context.Context) (bool, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, "http://docker/containers/"+url.PathEscape(d.container)+"/json", nil)
	if err != nil {
		return false, err
	}
	resp, err := d.dockerHTTP.Do(req)
	if err != nil {
		return false, err
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusNotFound {
		return false, fmt.Errorf("container %q not found", d.container)
	}
	if resp.StatusCode >= 300 {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return false, fmt.Errorf("docker inspect status %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}
	var payload struct {
		State struct {
			Running bool `json:"Running"`
		} `json:"State"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
		return false, err
	}
	return payload.State.Running, nil
}

func (d *DockerBackend) Start(ctx context.Context) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://docker/containers/"+url.PathEscape(d.container)+"/start", nil)
	if err != nil {
		return err
	}
	resp, err := d.dockerHTTP.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusNoContent || resp.StatusCode == http.StatusNotModified {
		return nil
	}
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
	return fmt.Errorf("docker start status %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
}

func (d *DockerBackend) Stop(ctx context.Context) error {
	endpoint := fmt.Sprintf("http://docker/containers/%s/stop?t=%d", url.PathEscape(d.container), d.stopTimeoutSec)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, nil)
	if err != nil {
		return err
	}
	resp, err := d.dockerHTTP.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusNoContent || resp.StatusCode == http.StatusNotModified {
		return nil
	}
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
	return fmt.Errorf("docker stop status %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
}

func (d *DockerBackend) WaitHealthy(ctx context.Context) error {
	ticker := time.NewTicker(250 * time.Millisecond)
	defer ticker.Stop()
	for {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, d.backendURL+"/api/health", nil)
		if err == nil {
			resp, err := d.backendHTTP.Do(req)
			if err == nil {
				_, _ = io.Copy(io.Discard, resp.Body)
				resp.Body.Close()
				if resp.StatusCode == http.StatusOK {
					return nil
				}
			}
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-ticker.C:
		}
	}
}

func (d *DockerBackend) ActiveJobs(ctx context.Context) (int, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, d.backendURL+"/_internal/idle-status", nil)
	if err != nil {
		return 0, err
	}
	if d.gateSecret != "" {
		req.Header.Set("X-Scan3D-Gate-Secret", d.gateSecret)
	}
	resp, err := d.backendHTTP.Do(req)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return 0, fmt.Errorf("idle-status HTTP %d", resp.StatusCode)
	}
	var payload struct {
		OK         bool `json:"ok"`
		ActiveJobs int  `json:"active_jobs"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
		return 0, err
	}
	return payload.ActiveJobs, nil
}

type Gate struct {
	cfg        Config
	controller BackendController
	proxy      http.Handler

	lifecycleMu sync.Mutex
	waking      bool
	wakeDone    chan struct{}
	wakeErr     error

	backendRunning atomic.Bool
	inFlight       atomic.Int64
	lastActivityNs atomic.Int64
}

func NewGate(cfg Config, controller BackendController, proxy http.Handler) *Gate {
	g := &Gate{
		cfg:        cfg,
		controller: controller,
		proxy:      proxy,
	}
	g.lastActivityNs.Store(time.Now().UnixNano())
	return g
}

func (g *Gate) touchActivity() {
	g.lastActivityNs.Store(time.Now().UnixNano())
}

func (g *Gate) idleDuration() time.Duration {
	return time.Since(time.Unix(0, g.lastActivityNs.Load()))
}

func (g *Gate) SyncInitialState(ctx context.Context) {
	running, err := g.controller.IsRunning(ctx)
	if err != nil {
		log.Printf("[scan3d-gate] initial inspect warning: %v", err)
		return
	}
	g.backendRunning.Store(running)
	if running {
		g.touchActivity()
	}
	log.Printf("[scan3d-gate] initial state: backend_running=%v idle_timeout=%s", running, g.cfg.IdleTimeout)
}

func (g *Gate) EnsureAwake(ctx context.Context) error {
	if g.backendRunning.Load() {
		return nil
	}

	g.lifecycleMu.Lock()
	if g.backendRunning.Load() {
		g.lifecycleMu.Unlock()
		return nil
	}
	if g.waking {
		ch := g.wakeDone
		g.lifecycleMu.Unlock()
		select {
		case <-ch:
			return g.wakeErr
		case <-ctx.Done():
			return ctx.Err()
		}
	}

	g.waking = true
	g.wakeDone = make(chan struct{})
	g.wakeErr = nil
	ch := g.wakeDone
	g.lifecycleMu.Unlock()

	wakeCtx, cancel := context.WithTimeout(context.Background(), g.cfg.WakeTimeout)
	defer cancel()

	t0 := time.Now()
	log.Printf("[scan3d-gate] waking backend container %q...", g.cfg.BackendContainer)
	err := g.controller.Start(wakeCtx)
	if err == nil {
		err = g.controller.WaitHealthy(wakeCtx)
	}

	g.lifecycleMu.Lock()
	if err == nil {
		g.backendRunning.Store(true)
		g.touchActivity()
		log.Printf("[scan3d-gate] backend container %q READY in %s", g.cfg.BackendContainer, time.Since(t0).Round(time.Millisecond))
	} else {
		log.Printf("[scan3d-gate] backend wake FAILED after %s: %v", time.Since(t0).Round(time.Millisecond), err)
	}
	g.wakeErr = err
	g.waking = false
	close(ch)
	g.lifecycleMu.Unlock()

	select {
	case <-ctx.Done():
		return ctx.Err()
	default:
		return err
	}
}

func (g *Gate) MaybeSleep(ctx context.Context) bool {
	if !g.backendRunning.Load() {
		return false
	}
	if g.inFlight.Load() > 0 {
		return false
	}
	if g.idleDuration() < g.cfg.IdleTimeout {
		return false
	}

	g.lifecycleMu.Lock()
	defer g.lifecycleMu.Unlock()

	if !g.backendRunning.Load() || g.waking {
		return false
	}
	if g.inFlight.Load() > 0 || g.idleDuration() < g.cfg.IdleTimeout {
		return false
	}

	// Verify actual container running state first
	running, err := g.controller.IsRunning(ctx)
	if err != nil {
		log.Printf("[scan3d-gate] reaper inspect error: %v", err)
		return false
	}
	if !running {
		g.backendRunning.Store(false)
		return false
	}

	// Never stop while a 3D reconstruction job is queued or running!
	activeJobs, err := g.controller.ActiveJobs(ctx)
	if err != nil {
		log.Printf("[scan3d-gate] reaper idle-status check failed (%v); deferring sleep", err)
		return false
	}
	if activeJobs > 0 {
		g.touchActivity()
		log.Printf("[scan3d-gate] %d active reconstruction job(s); keeping backend awake", activeJobs)
		return false
	}

	log.Printf("[scan3d-gate] idle for %s with 0 active jobs -> stopping %q to reclaim RAM", g.idleDuration().Round(time.Second), g.cfg.BackendContainer)
	if err := g.controller.Stop(ctx); err != nil {
		log.Printf("[scan3d-gate] stop error: %v", err)
		return false
	}
	g.backendRunning.Store(false)
	log.Printf("[scan3d-gate] backend %q is now SLEEPING (0 MB RAM)", g.cfg.BackendContainer)
	return true
}

func (g *Gate) readTunnelReady() bool {
	raw, err := os.ReadFile(g.cfg.TunnelStatusPath)
	if err != nil {
		return false
	}
	var st struct {
		URL       string  `json:"url"`
		Ready     bool    `json:"ready"`
		UpdatedAt float64 `json:"updated_at"`
	}
	if err := json.Unmarshal(raw, &st); err != nil {
		return false
	}
	return strings.HasPrefix(st.URL, "https://") && st.Ready && (float64(time.Now().Unix())-st.UpdatedAt) < 180
}

func hasDeviceAuth(r *http.Request) bool {
	auth := strings.TrimSpace(r.Header.Get("Authorization"))
	if len(auth) > 7 && strings.EqualFold(auth[:7], "bearer ") && strings.TrimSpace(auth[7:]) != "" {
		return true
	}
	if ck, err := r.Cookie("scan3d_device"); err == nil && strings.TrimSpace(ck.Value) != "" {
		return true
	}
	return false
}

func writeCORSHeaders(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Access-Control-Allow-Origin", "*")
	w.Header().Set("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
	w.Header().Set("Access-Control-Allow-Headers", "*")
	if strings.EqualFold(r.Header.Get("Access-Control-Request-Private-Network"), "true") {
		w.Header().Set("Access-Control-Allow-Private-Network", "true")
	}
}

func writeSecurityHeaders(w http.ResponseWriter) {
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("X-Frame-Options", "SAMEORIGIN")
	w.Header().Set("Referrer-Policy", "no-referrer")
}

func (g *Gate) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	path := r.URL.Path

	// Block internal backend control endpoints from external access
	if strings.HasPrefix(path, "/_internal") {
		http.NotFound(w, r)
		return
	}

	// Gate self-health endpoint (never wakes backend)
	if path == "/_gate/health" {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"ok":               true,
			"gate":             "scan3d-gate",
			"backend_running":  g.backendRunning.Load(),
			"in_flight":        g.inFlight.Load(),
			"idle_sec":         int(g.idleDuration().Seconds()),
			"idle_timeout_sec": int(g.cfg.IdleTimeout.Seconds()),
		})
		return
	}

	// Fast CORS preflight while sleeping (pre-warm backend for real API endpoints)
	if r.Method == http.MethodOptions && !g.backendRunning.Load() {
		writeCORSHeaders(w, r)
		w.Header().Set("Access-Control-Max-Age", "600")
		if path != "/api/health" && path != "/api/info" && strings.HasPrefix(path, "/api/") {
			go func() {
				_ = g.EnsureAwake(context.Background())
			}()
		}
		w.WriteHeader(http.StatusNoContent)
		return
	}

	// Passive health probes: answer instantly without waking backend when unauthenticated!
	isHealthPath := (r.Method == http.MethodGet || r.Method == http.MethodHead) && (path == "/api/health" || path == "/api/info")
	forceWake := r.URL.Query().Get("wake") == "1"
	authed := hasDeviceAuth(r)

	if isHealthPath && !authed && !forceWake {
		writeCORSHeaders(w, r)
		writeSecurityHeaders(w)
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Cache-Control", "no-store")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"ok":            true,
			"app":           "scan3d",
			"version":       g.cfg.AppVersion,
			"auth_required": true,
			"authenticated": false,
			"tunnel_ready":  g.readTunnelReady(),
			"pages_url":     g.cfg.GithubPagesURL,
			"sleeping":      !g.backendRunning.Load(),
			"on_demand":     true,
		})
		return
	}

	// Real user request (browser UI, authenticated healthcheck, login, scans, exports, wake=1)
	g.inFlight.Add(1)
	defer func() {
		g.touchActivity()
		g.inFlight.Add(-1)
	}()
	g.touchActivity()

	if err := g.EnsureAwake(r.Context()); err != nil {
		writeCORSHeaders(w, r)
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Retry-After", "3")
		w.WriteHeader(http.StatusServiceUnavailable)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"ok":     false,
			"detail": "Scan3D motoru başlatılıyor, lütfen birkaç saniye içinde tekrar deneyin.",
			"error":  err.Error(),
		})
		return
	}

	g.proxy.ServeHTTP(w, r)
}

func (g *Gate) RunReaper(ctx context.Context) {
	ticker := time.NewTicker(g.cfg.ReaperInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			checkCtx, cancel := context.WithTimeout(ctx, 20*time.Second)
			// Keep backendRunning synced if container was started/stopped externally (CLI or Fleet Deck)
			if !g.waking {
				if running, err := g.controller.IsRunning(checkCtx); err == nil {
					prev := g.backendRunning.Swap(running)
					if !prev && running {
						g.touchActivity()
					}
				}
			}
			g.MaybeSleep(checkCtx)
			cancel()
		}
	}
}

func (g *Gate) RunBeaconSync(ctx context.Context) {
	client := &http.Client{Timeout: 10 * time.Second}
	var lastPublished string

	syncOnce := func() {
		raw, err := os.ReadFile(g.cfg.TunnelStatusPath)
		if err != nil {
			return
		}
		var st struct {
			Provider  string  `json:"provider"`
			URL       string  `json:"url"`
			Ready     bool    `json:"ready"`
			UpdatedAt float64 `json:"updated_at"`
		}
		if err := json.Unmarshal(raw, &st); err != nil {
			return
		}
		pubURL := strings.TrimRight(strings.TrimSpace(st.URL), "/")
		if !strings.HasPrefix(pubURL, "https://") || !st.Ready || (float64(time.Now().Unix())-st.UpdatedAt) >= 180 {
			return
		}
		if pubURL == lastPublished {
			return
		}

		// Verify public HTTPS tunnel routes back to scan3d-gate before publishing
		vReq, err := http.NewRequestWithContext(ctx, http.MethodGet, pubURL+"/api/health", nil)
		if err != nil {
			return
		}
		vReq.Header.Set("User-Agent", "Scan3D-Gate/"+g.cfg.AppVersion)
		vResp, err := client.Do(vReq)
		if err != nil {
			return
		}
		vBody, _ := io.ReadAll(io.LimitReader(vResp.Body, 4096))
		vResp.Body.Close()
		if vResp.StatusCode != http.StatusOK || !strings.Contains(string(vBody), `"scan3d"`) {
			return
		}

		cfgBytes, err := os.ReadFile(g.cfg.BeaconConfigPath)
		if err != nil {
			return
		}
		var bcfg struct {
			GistID      string `json:"gist_id"`
			Filename    string `json:"filename"`
			GithubToken string `json:"github_token"`
		}
		if err := json.Unmarshal(cfgBytes, &bcfg); err != nil {
			return
		}
		if strings.TrimSpace(bcfg.GistID) == "" || strings.TrimSpace(bcfg.GithubToken) == "" {
			return
		}
		if strings.TrimSpace(bcfg.Filename) == "" {
			bcfg.Filename = "scan3d-beacon.json"
		}

		nowISO := time.Now().UTC().Format(time.RFC3339)
		beaconContent, _ := json.MarshalIndent(map[string]any{
			"app":        "scan3d",
			"version":    g.cfg.AppVersion,
			"provider":   st.Provider,
			"tunnel_url": pubURL,
			"updated_at": nowISO,
		}, "", "  ")
		patchPayload, _ := json.Marshal(map[string]any{
			"files": map[string]any{
				bcfg.Filename: map[string]any{
					"content": string(beaconContent) + "\n",
				},
			},
		})

		pReq, err := http.NewRequestWithContext(ctx, http.MethodPatch, "https://api.github.com/gists/"+bcfg.GistID, bytes.NewReader(patchPayload))
		if err != nil {
			return
		}
		pReq.Header.Set("Authorization", "Bearer "+strings.TrimSpace(bcfg.GithubToken))
		pReq.Header.Set("Accept", "application/vnd.github+json")
		pReq.Header.Set("Content-Type", "application/json")
		pReq.Header.Set("User-Agent", "Scan3D/"+g.cfg.AppVersion)
		pReq.Header.Set("X-GitHub-Api-Version", "2022-11-28")

		pResp, err := client.Do(pReq)
		if err != nil {
			log.Printf("[scan3d-gate-beacon] publish error: %v", err)
			return
		}
		_, _ = io.Copy(io.Discard, pResp.Body)
		pResp.Body.Close()

		ok := pResp.StatusCode >= 200 && pResp.StatusCode < 300
		if ok {
			lastPublished = pubURL
			log.Printf("[scan3d-gate-beacon] published live tunnel (%s): %s", st.Provider, pubURL)
		} else {
			log.Printf("[scan3d-gate-beacon] publish HTTP %d", pResp.StatusCode)
		}

		statusBytes, _ := json.Marshal(map[string]any{
			"synced":     ok,
			"url":        pubURL,
			"provider":   st.Provider,
			"updated_at": nowISO,
		})
		tmpPath := g.cfg.BeaconStatusPath + ".tmp"
		_ = os.MkdirAll(filepath.Dir(g.cfg.BeaconStatusPath), 0o755)
		if err := os.WriteFile(tmpPath, statusBytes, 0o644); err == nil {
			_ = os.Rename(tmpPath, g.cfg.BeaconStatusPath)
		}
	}

	timer := time.NewTimer(4 * time.Second)
	defer timer.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-timer.C:
			syncOnce()
			timer.Reset(20 * time.Second)
		}
	}
}

func envStr(key, def string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return def
}

func envInt(key string, def int) int {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			return n
		}
	}
	return def
}

func loadConfig() Config {
	return Config{
		Port:             envStr("GATE_PORT", "8100"),
		BackendContainer: envStr("BACKEND_CONTAINER", "scan3d"),
		BackendURL:       envStr("BACKEND_URL", "http://scan3d:8100"),
		DockerSock:       envStr("DOCKER_SOCK", "/var/run/docker.sock"),
		IdleTimeout:      time.Duration(envInt("IDLE_TIMEOUT_SEC", 600)) * time.Second,
		WakeTimeout:      time.Duration(envInt("WAKE_TIMEOUT_SEC", 30)) * time.Second,
		StopTimeoutSec:   envInt("STOP_TIMEOUT_SEC", 12),
		ReaperInterval:   time.Duration(envInt("REAPER_INTERVAL_SEC", 20)) * time.Second,
		GateSecret:       envStr("SCAN3D_GATE_SECRET", ""),
		AppVersion:       envStr("APP_VERSION", "2.7.0"),
		GithubPagesURL:   envStr("GITHUB_PAGES_URL", "https://meucak.github.io/scan3d/"),
		TunnelStatusPath: envStr("TUNNEL_STATUS_PATH", "/app/data/logs/tunnel-status.json"),
		BeaconConfigPath: envStr("BEACON_CONFIG_PATH", "/app/data/.beacon_config.json"),
		BeaconStatusPath: envStr("BEACON_STATUS_PATH", "/app/data/logs/beacon-status.json"),
		TunnelMetricsURL: envStr("TUNNEL_METRICS_URL", "http://scan3d-tunnel:20241"),
	}
}

func main() {
	cfg := loadConfig()
	target, err := url.Parse(cfg.BackendURL)
	if err != nil {
		log.Fatalf("invalid BACKEND_URL %q: %v", cfg.BackendURL, err)
	}

	controller := NewDockerBackend(cfg)
	rp := httputil.NewSingleHostReverseProxy(target)
	rp.Transport = &http.Transport{
		Proxy: http.ProxyFromEnvironment,
		DialContext: (&net.Dialer{
			Timeout:   5 * time.Second,
			KeepAlive: 30 * time.Second,
		}).DialContext,
		MaxIdleConns:          32,
		IdleConnTimeout:       90 * time.Second,
		ResponseHeaderTimeout: 10 * time.Minute,
	}

	var gate *Gate
	rp.ErrorHandler = func(w http.ResponseWriter, r *http.Request, proxyErr error) {
		if errors.Is(proxyErr, context.Canceled) {
			return
		}
		// If backend died unexpectedly, reset state so next request cleanly wakes it
		if gate != nil {
			checkCtx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
			if running, err := controller.IsRunning(checkCtx); err == nil && !running {
				gate.backendRunning.Store(false)
			}
			cancel()
		}
		log.Printf("[scan3d-gate] proxy error on %s %s: %v", r.Method, r.URL.Path, proxyErr)
		writeCORSHeaders(w, r)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadGateway)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"ok":     false,
			"detail": "Scan3D backend geçici olarak erişilemedi, tekrar deneyin.",
		})
	}

	gate = NewGate(cfg, controller, rp)
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	initCtx, cancelInit := context.WithTimeout(ctx, 5*time.Second)
	gate.SyncInitialState(initCtx)
	cancelInit()

	go gate.RunReaper(ctx)
	go gate.RunBeaconSync(ctx)

	srv := &http.Server{
		Addr:              ":" + cfg.Port,
		Handler:           gate,
		ReadHeaderTimeout: 15 * time.Second,
		IdleTimeout:       120 * time.Second,
	}

	go func() {
		<-ctx.Done()
		shCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(shCtx)
	}()

	log.Printf("[scan3d-gate] listening on :%s -> %s (idle sleep=%s)", cfg.Port, cfg.BackendURL, cfg.IdleTimeout)
	if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
		log.Fatalf("listen failed: %v", err)
	}
}
