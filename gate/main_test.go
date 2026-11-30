package main

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

type fakeBackend struct {
	mu         sync.Mutex
	running    bool
	startCalls atomic.Int32
	stopCalls  atomic.Int32
	activeJobs atomic.Int32
	startDelay time.Duration
}

func (f *fakeBackend) IsRunning(_ context.Context) (bool, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.running, nil
}

func (f *fakeBackend) Start(_ context.Context) error {
	f.startCalls.Add(1)
	if f.startDelay > 0 {
		time.Sleep(f.startDelay)
	}
	f.mu.Lock()
	f.running = true
	f.mu.Unlock()
	return nil
}

func (f *fakeBackend) Stop(_ context.Context) error {
	f.stopCalls.Add(1)
	f.mu.Lock()
	f.running = false
	f.mu.Unlock()
	return nil
}

func (f *fakeBackend) WaitHealthy(_ context.Context) error { return nil }

func (f *fakeBackend) ActiveJobs(_ context.Context) (int, error) {
	return int(f.activeJobs.Load()), nil
}

func newTestGate(fb *fakeBackend, idleTimeout time.Duration) (*Gate, *atomic.Int32) {
	var proxyHits atomic.Int32
	proxy := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		proxyHits.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"proxied": true, "path": r.URL.Path})
	})
	cfg := Config{
		BackendContainer: "scan3d",
		IdleTimeout:      idleTimeout,
		WakeTimeout:      5 * time.Second,
		ReaperInterval:   50 * time.Millisecond,
		AppVersion:       "2.7.0",
		GithubPagesURL:   "https://meucak.github.io/scan3d/",
	}
	return NewGate(cfg, fb, proxy), &proxyHits
}

func TestPassiveHealthDoesNotWakeBackend(t *testing.T) {
	fb := &fakeBackend{}
	gate, hits := newTestGate(fb, time.Minute)

	req := httptest.NewRequest(http.MethodGet, "/api/health", nil)
	rec := httptest.NewRecorder()
	gate.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d", rec.Code)
	}
	if fb.startCalls.Load() != 0 || hits.Load() != 0 {
		t.Fatalf("passive health woke backend: starts=%d hits=%d", fb.startCalls.Load(), hits.Load())
	}
	var body map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
		t.Fatal(err)
	}
	if body["app"] != "scan3d" || body["sleeping"] != true {
		t.Fatalf("unexpected sleeping payload: %+v", body)
	}
}

func TestAuthenticatedHealthAndBrowserWakeOnceUnderConcurrency(t *testing.T) {
	fb := &fakeBackend{startDelay: 40 * time.Millisecond}
	gate, hits := newTestGate(fb, time.Minute)

	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			var req *http.Request
			if idx%2 == 0 {
				req = httptest.NewRequest(http.MethodGet, "/api/health", nil)
				req.Header.Set("Authorization", "Bearer dev_tok_123")
			} else {
				req = httptest.NewRequest(http.MethodGet, "/", nil)
			}
			rec := httptest.NewRecorder()
			gate.ServeHTTP(rec, req)
			if rec.Code != http.StatusOK {
				t.Errorf("req %d expected 200, got %d", idx, rec.Code)
			}
		}(i)
	}
	wg.Wait()

	if fb.startCalls.Load() != 1 {
		t.Fatalf("expected singleflight 1 start call, got %d", fb.startCalls.Load())
	}
	if hits.Load() != 8 {
		t.Fatalf("expected 8 proxied calls, got %d", hits.Load())
	}
}

func TestIdleSleepBlockedByActiveJobAndPassiveHealthDoesNotResetIdle(t *testing.T) {
	fb := &fakeBackend{running: true}
	gate, _ := newTestGate(fb, 80*time.Millisecond)
	gate.backendRunning.Store(true)
	gate.lastActivityNs.Store(time.Now().Add(-200 * time.Millisecond).UnixNano())

	// 1. Passive unauthenticated health probe MUST NOT bump lastActivity
	rec := httptest.NewRecorder()
	gate.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/health", nil))
	if gate.idleDuration() < 150*time.Millisecond {
		t.Fatalf("passive health reset idle duration: %s", gate.idleDuration())
	}

	// 2. Active reconstruction job MUST prevent sleep
	fb.activeJobs.Store(1)
	if gate.MaybeSleep(context.Background()) {
		t.Fatal("reaper stopped backend while active_jobs=1!")
	}
	if fb.stopCalls.Load() != 0 {
		t.Fatalf("expected 0 stop calls while busy, got %d", fb.stopCalls.Load())
	}

	// 3. Once job finishes and idle timeout passes, backend MUST sleep
	fb.activeJobs.Store(0)
	gate.lastActivityNs.Store(time.Now().Add(-200 * time.Millisecond).UnixNano())
	if !gate.MaybeSleep(context.Background()) {
		t.Fatal("reaper failed to sleep idle backend")
	}
	if fb.stopCalls.Load() != 1 || gate.backendRunning.Load() {
		t.Fatalf("expected stopped backend, stopCalls=%d running=%v", fb.stopCalls.Load(), gate.backendRunning.Load())
	}
}

func TestInternalEndpointBlockedExternally(t *testing.T) {
	fb := &fakeBackend{}
	gate, _ := newTestGate(fb, time.Minute)

	rec := httptest.NewRecorder()
	gate.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/_internal/idle-status", nil))
	if rec.Code != http.StatusNotFound {
		t.Fatalf("expected 404 for /_internal, got %d", rec.Code)
	}
	if fb.startCalls.Load() != 0 {
		t.Fatal("/_internal woke backend")
	}
}
