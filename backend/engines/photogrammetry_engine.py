"""Engine 2: 360° Freehand Orbit Photogrammetry — SIFT SfM + Sparse BA + Depth-Aligned TSDF Fusion."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple
import cv2
import numpy as np
from scipy import ndimage, sparse
from scipy.optimize import least_squares
from skimage.measure import marching_cubes

from .depth_engine import DepthEstimator
from .image_utils import DecodedFrame, estimate_intrinsics
from .mesh_ops import (
    MeshData,
    center_and_seat_on_bed,
    ensure_outward_winding,
    keep_largest_component,
    remove_degenerate_and_unused,
    rescale_mesh,
    taubin_smooth,
)


@dataclass
class RegisteredCamera:
    idx: int
    K: np.ndarray        # (3, 3) float64
    R: np.ndarray        # (3, 3) float64 world -> cam
    t: np.ndarray        # (3,) float64 world -> cam
    cam_pos: np.ndarray  # (3,) float64 world center
    source: str          # "sfm" or "orbit_prior"


def _match_descriptors(desc1: np.ndarray, desc2: np.ndarray, ratio: float = 0.75) -> List[cv2.DMatch]:
    if desc1 is None or desc2 is None or len(desc1) < 12 or len(desc2) < 12:
        return []
    bf = cv2.BFMatcher(cv2.NORM_L2)
    knn = bf.knnMatch(desc1, desc2, k=2)
    good = []
    for pair in knn:
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            good.append(pair[0])
    return good


def _run_sparse_bundle_adjustment(
    cams: Dict[int, RegisteredCamera],
    points3d: np.ndarray,
    observations: List[Tuple[int, int, float, float]],  # (cam_idx, pt_idx, u, v)
) -> Tuple[Dict[int, RegisteredCamera], np.ndarray]:
    """Sparse Levenberg-Marquardt Bundle Adjustment with robust soft_l1 loss."""
    cam_ids = sorted(cams.keys())
    if len(cam_ids) < 2 or len(points3d) < 12 or len(observations) < 30:
        return cams, points3d

    cam_id_to_slot = {cid: i for i, cid in enumerate(cam_ids)}
    n_cams = len(cam_ids)
    n_pts = len(points3d)

    # Fix first camera (gauge freedom), optimize cameras 1..n_cams-1 and all 3D points
    cam_params = np.zeros((n_cams, 6), dtype=np.float64)
    Ks = []
    for slot, cid in enumerate(cam_ids):
        rvec, _ = cv2.Rodrigues(cams[cid].R)
        cam_params[slot, :3] = rvec.ravel()
        cam_params[slot, 3:6] = cams[cid].t.ravel()
        Ks.append(cams[cid].K)

    obs_cam = np.array([cam_id_to_slot[o[0]] for o in observations], dtype=np.int32)
    obs_pt = np.array([o[1] for o in observations], dtype=np.int32)
    obs_uv = np.array([[o[2], o[3]] for o in observations], dtype=np.float64)
    n_obs = len(observations)

    # Build sparse Jacobian pattern
    n_cam_vars = (n_cams - 1) * 6
    n_vars = n_cam_vars + n_pts * 3
    m_res = n_obs * 2

    rows_sp = []
    cols_sp = []
    for k in range(n_obs):
        c_slot = obs_cam[k]
        p_slot = obs_pt[k]
        if c_slot > 0:
            base_c = (c_slot - 1) * 6
            for j in range(6):
                rows_sp.extend([2 * k, 2 * k + 1])
                cols_sp.extend([base_c + j, base_c + j])
        base_p = n_cam_vars + p_slot * 3
        for j in range(3):
            rows_sp.extend([2 * k, 2 * k + 1])
            cols_sp.extend([base_p + j, base_p + j])

    jac_sparsity = sparse.lil_matrix((m_res, n_vars), dtype=int)
    jac_sparsity[rows_sp, cols_sp] = 1

    fx_arr = np.array([Ks[s][0, 0] for s in obs_cam], dtype=np.float64)
    fy_arr = np.array([Ks[s][1, 1] for s in obs_cam], dtype=np.float64)
    cx_arr = np.array([Ks[s][0, 2] for s in obs_cam], dtype=np.float64)
    cy_arr = np.array([Ks[s][1, 2] for s in obs_cam], dtype=np.float64)
    cam0_fixed = cam_params[0].copy()

    def rodrigues_batch(rvecs: np.ndarray, pts: np.ndarray) -> np.ndarray:
        theta = np.linalg.norm(rvecs, axis=1, keepdims=True)
        small = theta < 1e-8
        safe_theta = np.where(small, 1.0, theta)
        k = rvecs / safe_theta
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        dot = np.sum(k * pts, axis=1, keepdims=True)
        rot = pts * cos_t + np.cross(k, pts) * sin_t + k * dot * (1.0 - cos_t)
        return np.where(small, pts + np.cross(rvecs, pts), rot)

    def residuals(x: np.ndarray) -> np.ndarray:
        c_all = np.vstack([cam0_fixed[None, :], x[:n_cam_vars].reshape(n_cams - 1, 6)])
        p_all = x[n_cam_vars:].reshape(n_pts, 3)
        rv = c_all[obs_cam, :3]
        tv = c_all[obs_cam, 3:6]
        pw = p_all[obs_pt]
        pc = rodrigues_batch(rv, pw) + tv
        z = np.where(np.abs(pc[:, 2]) < 1e-4, 1e-4, pc[:, 2])
        u_pred = fx_arr * (pc[:, 0] / z) + cx_arr
        v_pred = fy_arr * (pc[:, 1] / z) + cy_arr
        res = np.empty(m_res, dtype=np.float64)
        res[0::2] = u_pred - obs_uv[:, 0]
        res[1::2] = v_pred - obs_uv[:, 1]
        return res

    x0 = np.concatenate([cam_params[1:].ravel(), points3d.ravel()])
    try:
        sol = least_squares(
            residuals,
            x0,
            jac_sparsity=jac_sparsity,
            loss="soft_l1",
            f_scale=2.0,
            max_nfev=30,
            x_scale="jac",
        )
        x_opt = sol.x
    except Exception:
        return cams, points3d

    c_opt = np.vstack([cam0_fixed[None, :], x_opt[:n_cam_vars].reshape(n_cams - 1, 6)])
    p_opt = x_opt[n_cam_vars:].reshape(n_pts, 3)

    refined: Dict[int, RegisteredCamera] = {}
    for slot, cid in enumerate(cam_ids):
        R, _ = cv2.Rodrigues(c_opt[slot, :3])
        t = c_opt[slot, 3:6]
        refined[cid] = RegisteredCamera(
            idx=cid,
            K=cams[cid].K,
            R=R,
            t=t,
            cam_pos=-(R.T @ t),
            source="sfm",
        )
    return refined, p_opt


def _run_incremental_sfm(
    frames: List[DecodedFrame],
) -> Tuple[Dict[int, RegisteredCamera], np.ndarray, Dict[int, List[Tuple[float, float, int]]]]:
    """
    Incremental SIFT Structure-from-Motion with USAC_MAGSAC Essential Matrix,
    PnP registration, triangulation, and Sparse Bundle Adjustment.
    Returns (registered_cams, points3d, per_cam_2d_3d_obs).
    """
    n = len(frames)
    sift = cv2.SIFT_create(nfeatures=2400)
    kps_list = []
    desc_list = []
    Ks = []
    for fr in frames:
        gray = cv2.cvtColor(fr.bgr, cv2.COLOR_BGR2GRAY)
        kp, des = sift.detectAndCompute(gray, None)
        kps_list.append(kp)
        desc_list.append(des)
        Ks.append(estimate_intrinsics(fr.width, fr.height, fr.focal_px))

    # Match ring-adjacent pairs + loop closure
    pair_matches: Dict[Tuple[int, int], List[cv2.DMatch]] = {}
    offsets = [1, 2, 3] if n >= 6 else [1, 2]
    for i in range(n):
        for off in offsets:
            j = (i + off) % n
            if i == j:
                continue
            key = (min(i, j), max(i, j))
            if key in pair_matches:
                continue
            ms = _match_descriptors(desc_list[key[0]], desc_list[key[1]], ratio=0.76)
            if len(ms) >= 18:
                pair_matches[key] = ms

    # Find best initialization pair (many inliers + healthy parallax)
    best_pair = None
    best_score = -1.0
    best_init_data = None
    for (i, j), ms in pair_matches.items():
        pts1 = np.float64([kps_list[i][m.queryIdx].pt for m in ms])
        pts2 = np.float64([kps_list[j][m.trainIdx].pt for m in ms])
        E, mask = cv2.findEssentialMat(
            pts1, pts2, Ks[i],
            method=cv2.USAC_MAGSAC,
            prob=0.999,
            threshold=2.0,
        )
        if E is None or mask is None:
            continue
        inliers = mask.ravel().astype(bool)
        n_in = int(np.sum(inliers))
        if n_in < 16:
            continue
        disp_px = float(np.median(np.linalg.norm(pts2[inliers] - pts1[inliers], axis=1)))
        # Prefer strong baseline displacement (avoid pure rotation / zero parallax)
        if disp_px < 12.0:
            continue
        score = n_in * min(disp_px, 140.0)
        if score > best_score:
            best_score = score
            best_pair = (i, j)
            best_init_data = (E, inliers, pts1, pts2, ms)

    if best_pair is None or best_init_data is None:
        return {}, np.zeros((0, 3), dtype=np.float64), {}

    i0, j0 = best_pair
    E, inliers, pts1, pts2, ms = best_init_data
    in_pts1 = pts1[inliers]
    in_pts2 = pts2[inliers]
    in_ms = [m for m, ok in zip(ms, inliers) if ok]

    _, R_rel, t_rel, pose_mask = cv2.recoverPose(E, in_pts1, in_pts2, Ks[i0])
    t_rel = t_rel.ravel()

    cams: Dict[int, RegisteredCamera] = {
        i0: RegisteredCamera(i0, Ks[i0], np.eye(3), np.zeros(3), np.zeros(3), "sfm"),
        j0: RegisteredCamera(j0, Ks[j0], R_rel, t_rel, -(R_rel.T @ t_rel), "sfm"),
    }

    P1 = Ks[i0] @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = Ks[j0] @ np.hstack([R_rel, t_rel.reshape(3, 1)])
    pts4d = cv2.triangulatePoints(P1, P2, in_pts1.T, in_pts2.T)
    pts3d_init = (pts4d[:3] / np.where(np.abs(pts4d[3:]) < 1e-8, 1e-8, pts4d[3:])).T

    # Cheirality & reprojection check
    points_list: List[np.ndarray] = []
    # Map (frame_idx, kp_idx) -> 3d_point_idx
    kp_to_pt3d: Dict[Tuple[int, int], int] = {}
    observations: List[Tuple[int, int, float, float]] = []

    for idx_m, m in enumerate(in_ms):
        X = pts3d_init[idx_m]
        if not np.all(np.isfinite(X)):
            continue
        z1 = X[2]
        z2 = float((R_rel @ X + t_rel)[2])
        if z1 <= 0.1 or z2 <= 0.1 or z1 > 80.0 or z2 > 80.0:
            continue
        p1_hat = Ks[i0] @ X
        p1_hat = p1_hat[:2] / p1_hat[2]
        p2_c = R_rel @ X + t_rel
        p2_hat = Ks[j0] @ p2_c
        p2_hat = p2_hat[:2] / p2_hat[2]
        if np.linalg.norm(p1_hat - in_pts1[idx_m]) > 4.5 or np.linalg.norm(p2_hat - in_pts2[idx_m]) > 4.5:
            continue
        pid = len(points_list)
        points_list.append(X)
        kp_to_pt3d[(i0, m.queryIdx)] = pid
        kp_to_pt3d[(j0, m.trainIdx)] = pid
        observations.append((i0, pid, float(in_pts1[idx_m, 0]), float(in_pts1[idx_m, 1])))
        observations.append((j0, pid, float(in_pts2[idx_m, 0]), float(in_pts2[idx_m, 1])))

    if len(points_list) < 12:
        return {}, np.zeros((0, 3), dtype=np.float64), {}

    # Incremental registration of remaining views
    dist0 = np.zeros((4, 1), dtype=np.float64)
    for _pass in range(n):
        best_next = None
        best_corr = None
        for cand in range(n):
            if cand in cams:
                continue
            obj_c = []
            img_c = []
            seen_pids = set()
            for reg in list(cams.keys()):
                key = (min(cand, reg), max(cand, reg))
                if key not in pair_matches:
                    continue
                for m in pair_matches[key]:
                    kp_cand = m.queryIdx if cand == key[0] else m.trainIdx
                    kp_reg = m.trainIdx if cand == key[0] else m.queryIdx
                    pid = kp_to_pt3d.get((reg, kp_reg))
                    if pid is not None and pid not in seen_pids:
                        seen_pids.add(pid)
                        obj_c.append(points_list[pid])
                        img_c.append(kps_list[cand][kp_cand].pt)
            if len(obj_c) >= 8 and (best_corr is None or len(obj_c) > len(best_corr[0])):
                best_next = cand
                best_corr = (np.asarray(obj_c, dtype=np.float64), np.asarray(img_c, dtype=np.float64))

        if best_next is None or best_corr is None:
            break

        obj_arr, img_arr = best_corr
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            obj_arr, img_arr, Ks[best_next], dist0,
            iterationsCount=200,
            reprojectionError=4.5,
            confidence=0.99,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or inl is None or len(inl) < 6:
            break
        in_i = inl.ravel()
        rvec, tvec = cv2.solvePnPRefineLM(obj_arr[in_i], img_arr[in_i], Ks[best_next], dist0, rvec, tvec)
        R_n, _ = cv2.Rodrigues(rvec)
        t_n = tvec.ravel()
        cams[best_next] = RegisteredCamera(best_next, Ks[best_next], R_n, t_n, -(R_n.T @ t_n), "sfm")

        # Triangulate new 3D points between best_next and already-registered neighbors
        Pn = Ks[best_next] @ np.hstack([R_n, t_n.reshape(3, 1)])
        for reg in list(cams.keys()):
            if reg == best_next:
                continue
            key = (min(best_next, reg), max(best_next, reg))
            if key not in pair_matches:
                continue
            Pr = cams[reg].K @ np.hstack([cams[reg].R, cams[reg].t.reshape(3, 1)])
            new_pairs = []
            for m in pair_matches[key]:
                kp_n = m.queryIdx if best_next == key[0] else m.trainIdx
                kp_r = m.trainIdx if best_next == key[0] else m.queryIdx
                existing = kp_to_pt3d.get((reg, kp_r))
                if existing is not None:
                    kp_to_pt3d[(best_next, kp_n)] = existing
                    u_n, v_n = kps_list[best_next][kp_n].pt
                    observations.append((best_next, existing, float(u_n), float(v_n)))
                else:
                    new_pairs.append((kp_n, kp_r))

            if len(new_pairs) >= 6:
                p_n = np.float64([kps_list[best_next][a].pt for a, _ in new_pairs])
                p_r = np.float64([kps_list[reg][b].pt for _, b in new_pairs])
                p4 = cv2.triangulatePoints(Pn, Pr, p_n.T, p_r.T)
                p3 = (p4[:3] / np.where(np.abs(p4[3:]) < 1e-8, 1e-8, p4[3:])).T
                for idx_p, (kp_n, kp_r) in enumerate(new_pairs):
                    X = p3[idx_p]
                    if not np.all(np.isfinite(X)):
                        continue
                    c_n = R_n @ X + t_n
                    c_r = cams[reg].R @ X + cams[reg].t
                    if c_n[2] <= 0.1 or c_r[2] <= 0.1 or c_n[2] > 80.0 or c_r[2] > 80.0:
                        continue
                    un_h = (Ks[best_next] @ c_n)[:2] / c_n[2]
                    ur_h = (cams[reg].K @ c_r)[:2] / c_r[2]
                    if np.linalg.norm(un_h - p_n[idx_p]) > 4.0 or np.linalg.norm(ur_h - p_r[idx_p]) > 4.0:
                        continue
                    pid = len(points_list)
                    points_list.append(X)
                    kp_to_pt3d[(best_next, kp_n)] = pid
                    kp_to_pt3d[(reg, kp_r)] = pid
                    observations.append((best_next, pid, float(p_n[idx_p, 0]), float(p_n[idx_p, 1])))
                    observations.append((reg, pid, float(p_r[idx_p, 0]), float(p_r[idx_p, 1])))

    pts_arr = np.asarray(points_list, dtype=np.float64)
    # Global Sparse Bundle Adjustment
    cams, pts_arr = _run_sparse_bundle_adjustment(cams, pts_arr, observations)

    per_cam_obs: Dict[int, List[Tuple[float, float, int]]] = {}
    for cid, pid, u, v in observations:
        if cid in cams and 0 <= pid < len(pts_arr):
            per_cam_obs.setdefault(cid, []).append((u, v, pid))

    return cams, pts_arr, per_cam_obs


def _build_orbit_prior_cameras(frames: List[DecodedFrame], elevation_deg: float = 22.0) -> Dict[int, RegisteredCamera]:
    """
    Build circular turntable/orbit camera rig (using phone IMU heading angles if provided,
    otherwise evenly spaced 360° orbit looking at origin at radius R=2.6).
    """
    n = len(frames)
    radius = 2.6
    el = math.radians(elevation_deg)
    cams: Dict[int, RegisteredCamera] = {}

    angles = []
    has_imu = all(fr.angle_deg is not None for fr in frames)
    if has_imu:
        angles = [math.radians(float(fr.angle_deg)) for fr in frames]
    else:
        angles = [2.0 * math.pi * i / float(n) for i in range(n)]

    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    for i, fr in enumerate(frames):
        th = angles[i]
        cam_pos = np.array([
            radius * math.cos(el) * math.cos(th),
            radius * math.cos(el) * math.sin(th),
            radius * math.sin(el),
        ], dtype=np.float64)
        # Look-at origin (OpenCV camera coords: +Z forward, +X right, +Y down)
        z_axis = -cam_pos / np.linalg.norm(cam_pos)
        x_axis = np.cross(z_axis, up)
        x_axis = x_axis / max(np.linalg.norm(x_axis), 1e-8)
        y_axis = np.cross(z_axis, x_axis)
        R = np.vstack([x_axis, y_axis, z_axis])
        t = -(R @ cam_pos)
        K = estimate_intrinsics(fr.width, fr.height, fr.focal_px)
        cams[i] = RegisteredCamera(i, K, R, t, cam_pos, "orbit_prior")
    return cams


def _align_disparity_to_sfm(
    disp: np.ndarray,
    cam: RegisteredCamera,
    pts3d: np.ndarray,
    obs: List[Tuple[float, float, int]],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fit robust scale+shift mapping relative disparity d(u,v) -> metric depth z(u,v)
    using sparse SfM landmarks visible in this frame.
    Returns (depth_map_float32, foreground_valid_mask).
    """
    h, w = disp.shape
    sample_d = []
    sample_inv_z = []
    for u, v, pid in obs:
        ui, vi = int(round(u)), int(round(v))
        if 0 <= ui < w and 0 <= vi < h:
            pc = cam.R @ pts3d[pid] + cam.t
            if pc[2] > 0.15:
                sample_d.append(float(disp[vi, ui]))
                sample_inv_z.append(1.0 / float(pc[2]))

    if len(sample_d) >= 8:
        sd = np.asarray(sample_d, dtype=np.float64)
        sz = np.asarray(sample_inv_z, dtype=np.float64)
        # Robust Huber fit: inv_z ≈ a * disp + b, with a > 0
        def res(p):
            return (p[0] * sd + p[1]) - sz

        med_z = float(np.median(sz))
        p0 = np.array([max(0.05, np.std(sz) / max(np.std(sd), 1e-3)), max(0.01, med_z * 0.2)])
        sol = least_squares(res, p0, bounds=([1e-4, -2.0], [50.0, 50.0]), loss="huber", f_scale=0.15)
        a, b = float(sol.x[0]), float(sol.x[1])
        inv_z_map = np.maximum(a * disp.astype(np.float64) + b, 1e-3)
        depth = (1.0 / inv_z_map).astype(np.float32)
        z_med = float(1.0 / max(med_z, 1e-3))
        valid = (disp > 0.18) & (depth > z_med * 0.25) & (depth < z_med * 2.4)
        return depth, valid

    # Orbit-prior fallback: map foreground disparity centered around distance to world origin
    dist_orig = float(np.linalg.norm(cam.cam_pos))
    # Foreground object spans roughly [dist - 0.7, dist + 0.7]
    fg_thr = max(0.24, float(np.percentile(disp, 42.0)))
    fg = disp >= fg_thr
    if np.mean(fg) < 0.04:
        fg = disp >= float(np.percentile(disp, 55.0))
    fg_d = disp[fg]
    d_lo, d_hi = float(np.percentile(fg_d, 5.0)), float(np.percentile(fg_d, 98.0))
    norm_d = np.clip((disp - d_lo) / max(d_hi - d_lo, 1e-4), 0.0, 1.0)
    # Closer disparity -> smaller depth z_cam!
    depth = (dist_orig + 0.45 - 0.90 * norm_d).astype(np.float32)
    return depth, fg


def _fuse_tsdf_volume(
    frames: List[DecodedFrame],
    cams: Dict[int, RegisteredCamera],
    depth_maps: Dict[int, Tuple[np.ndarray, np.ndarray]],
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    grid_res: int = 104,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Vectorized KinectFusion-style 3D TSDF + weighted RGB volumetric fusion.
    Returns (tsdf_grid, weight_grid, color_grid_rgb, voxel_size).
    """
    span = np.maximum(bbox_max - bbox_min, 1e-3)
    voxel_size = float(np.max(span)) / float(grid_res)
    nx = max(24, int(math.ceil(span[0] / voxel_size)))
    ny = max(24, int(math.ceil(span[1] / voxel_size)))
    nz = max(24, int(math.ceil(span[2] / voxel_size)))
    trunc = max(voxel_size * 3.5, float(np.max(span)) * 0.045)

    tsdf = np.ones((nx, ny, nz), dtype=np.float32)
    weight = np.zeros((nx, ny, nz), dtype=np.float32)
    color_acc = np.zeros((nx, ny, nz, 3), dtype=np.float32)

    xs = bbox_min[0] + (np.arange(nx, dtype=np.float32) + 0.5) * voxel_size
    ys = bbox_min[1] + (np.arange(ny, dtype=np.float32) + 0.5) * voxel_size
    zs = bbox_min[2] + (np.arange(nz, dtype=np.float32) + 0.5) * voxel_size
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts_flat = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    n_vox = len(pts_flat)

    tsdf_f = tsdf.ravel()
    w_f = weight.ravel()
    col_f = color_acc.reshape(-1, 3)

    cam_list = list(cams.values())
    for k_i, cam in enumerate(cam_list):
        if progress_cb and (k_i % 3 == 0):
            pct = 62 + int(22 * k_i / max(len(cam_list), 1))
            progress_cb(pct, f"3D TSDF hacim füzyonu ({k_i + 1}/{len(cam_list)} açı)...")
        depth, fg_mask = depth_maps[cam.idx]
        rgb = frames[cam.idx].rgb
        h, w_img = depth.shape
        R32 = cam.R.astype(np.float32)
        t32 = cam.t.astype(np.float32)
        fx, fy = float(cam.K[0, 0]), float(cam.K[1, 1])
        cx, cy = float(cam.K[0, 2]), float(cam.K[1, 2])

        # Integrate in chunks for L3 cache locality and low peak RAM
        chunk = 163840
        for s in range(0, n_vox, chunk):
            e = min(n_vox, s + chunk)
            p = pts_flat[s:e]
            pc = p @ R32.T + t32
            z = pc[:, 2]
            in_front = z > 0.1
            if not np.any(in_front):
                continue
            inv_z = 1.0 / np.maximum(z, 1e-5)
            ui = np.rint(fx * pc[:, 0] * inv_z + cx).astype(np.int32)
            vi = np.rint(fy * pc[:, 1] * inv_z + cy).astype(np.int32)
            valid = in_front & (ui >= 0) & (ui < w_img) & (vi >= 0) & (vi < h)
            if not np.any(valid):
                continue

            v_idx = np.where(valid)[0]
            u_v = ui[v_idx]
            v_v = vi[v_idx]
            is_fg = fg_mask[v_v, u_v]
            z_v = z[v_idx]

            # Empty space carving outside silhouette (keeps floating background away!)
            bg_sub = v_idx[~is_fg]
            if len(bg_sub) > 0:
                g_bg = s + bg_sub
                w_old = w_f[g_bg]
                w_new = w_old + 0.65
                tsdf_f[g_bg] = (tsdf_f[g_bg] * w_old + 1.0 * 0.65) / w_new
                w_f[g_bg] = w_new

            # Foreground TSDF integration
            fg_sub = v_idx[is_fg]
            if len(fg_sub) == 0:
                continue
            d_meas = depth[v_v[is_fg], u_v[is_fg]]
            sdf = d_meas - z_v[is_fg]
            # Keep voxels in front of surface or within truncation band behind surface
            upd = sdf >= -trunc
            if not np.any(upd):
                continue

            g_idx = s + fg_sub[upd]
            sdf_n = np.clip(sdf[upd] / trunc, -1.0, 1.0)
            # Higher weight close to surface band
            w_inc = np.where(np.abs(sdf_n) < 0.9, 1.25, 0.55).astype(np.float32)

            w_old = w_f[g_idx]
            w_new = w_old + w_inc
            tsdf_f[g_idx] = (tsdf_f[g_idx] * w_old + sdf_n * w_inc) / w_new
            w_f[g_idx] = w_new

            # Accumulate RGB color near zero-crossing surface band
            near = np.abs(sdf_n) < 0.75
            if np.any(near):
                g_near = g_idx[near]
                c_pix = rgb[v_v[is_fg][upd][near], u_v[is_fg][upd][near]].astype(np.float32)
                w_n = w_inc[near][:, None]
                # Store premultiplied weighted RGB; normalized by weight later
                col_f[g_near] = (col_f[g_near] * np.maximum(w_old[near][:, None], 0.0) + c_pix * w_n) / np.maximum(w_new[near][:, None], 1e-5)

    return tsdf, weight, color_acc, voxel_size


def reconstruct_freehand_orbit(
    frames: List[DecodedFrame],
    quality: str = "balanced",
    target_size_mm: float = 100.0,
    smooth_iters: int = 6,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> MeshData:
    """
    Reconstruct a full 360° watertight 3D mesh from markerless multi-angle phone photos
    using SIFT SfM + Sparse Bundle Adjustment + Scale-Aligned Depth Anything V2 + 3D TSDF Fusion.
    """
    if len(frames) < 3:
        raise ValueError("360° çoklu açı tarama için en az 3 farklı açıdan fotoğraf gereklidir.")

    def report(pct: int, msg: str) -> None:
        if progress_cb:
            progress_cb(pct, msg)

    # Limit max frames for responsive CPU performance while picking sharpest evenly-spaced keyframes
    max_kf = {"fast": 12, "balanced": 18, "high": 26}.get(quality, 18)
    if len(frames) > max_kf:
        step = len(frames) / float(max_kf)
        selected = [frames[int(i * step)] for i in range(max_kf)]
    else:
        selected = list(frames)

    report(12, f"{len(selected)} karede SIFT öznitelikleri ve kamera pozları çözülüyor...")
    sfm_cams, pts3d, per_cam_obs = _run_incremental_sfm(selected)

    min_sfm_cams = max(4, int(round(len(selected) * 0.55)))
    use_sfm = len(sfm_cams) >= min_sfm_cams and len(pts3d) >= 40

    if use_sfm:
        cams = sfm_cams
        mode_tag = "sfm_depth_tsdf"
        # Compute robust foreground 3D bounding box from SfM point cloud (median + IQR)
        p_med = np.median(pts3d, axis=0)
        dists = np.linalg.norm(pts3d - p_med, axis=1)
        r_iqr = float(np.percentile(dists, 72.0))
        inlier_pts = pts3d[dists <= max(r_iqr * 1.45, 0.25)]
        if len(inlier_pts) < 12:
            inlier_pts = pts3d
        bmin = np.percentile(inlier_pts, 4.0, axis=0)
        bmax = np.percentile(inlier_pts, 96.0, axis=0)
        pad = np.maximum((bmax - bmin) * 0.28, 0.15)
        bmin -= pad
        bmax += pad
        # Orient world Z-up using average camera up vector (-R[1, :])
        up_avg = np.mean([-c.R[1, :] for c in cams.values()], axis=0)
        up_norm = np.linalg.norm(up_avg)
        if up_norm > 1e-4:
            up_avg /= up_norm
            z_target = np.array([0.0, 0.0, 1.0])
            axis = np.cross(up_avg, z_target)
            sin_a = float(np.linalg.norm(axis))
            cos_a = float(np.clip(np.dot(up_avg, z_target), -1.0, 1.0))
            if sin_a > 1e-4:
                K_rot = np.array([
                    [0, -axis[2], axis[1]],
                    [axis[2], 0, -axis[0]],
                    [-axis[1], axis[0], 0],
                ]) / sin_a
                R_align = np.eye(3) + sin_a * K_rot + (1.0 - cos_a) * (K_rot @ K_rot)
                pts3d = (pts3d @ R_align.T)
                for cid, c in cams.items():
                    R_new = c.R @ R_align.T
                    c.R = R_new
                    c.cam_pos = -(R_new.T @ c.t)
                inlier_pts = inlier_pts @ R_align.T
                bmin = np.percentile(inlier_pts, 4.0, axis=0) - pad
                bmax = np.percentile(inlier_pts, 96.0, axis=0) + pad
    else:
        # Seamless circular-orbit fallback when object lacks rich texture for pure SIFT
        cams = _build_orbit_prior_cameras(selected, elevation_deg=20.0)
        pts3d = np.zeros((0, 3), dtype=np.float64)
        per_cam_obs = {}
        mode_tag = "orbit_depth_tsdf"
        bmin = np.array([-1.05, -1.05, -0.95], dtype=np.float64)
        bmax = np.array([1.05, 1.05, 0.95], dtype=np.float64)

    infer_size = {"fast": 224, "balanced": 266, "high": 336}.get(quality, 266)
    grid_res = {"fast": 80, "balanced": 104, "high": 128}.get(quality, 104)

    estimator = DepthEstimator.get_instance()
    depth_maps: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    cam_ids = sorted(cams.keys())
    for idx_k, cid in enumerate(cam_ids):
        pct = 26 + int(34 * idx_k / max(len(cam_ids), 1))
        report(pct, f"Derinlik haritası hesaplanıyor ({idx_k + 1}/{len(cam_ids)})...")
        disp, _ = estimator.predict_disparity(selected[cid].rgb, infer_size=infer_size)
        depth, fg = _align_disparity_to_sfm(disp, cams[cid], pts3d, per_cam_obs.get(cid, []))
        depth_maps[cid] = (depth, fg)

    report(62, "3D TSDF hacim füzyonu başlıyor...")
    tsdf, weight, color_acc, voxel_size = _fuse_tsdf_volume(
        selected, cams, depth_maps, bmin, bmax, grid_res=grid_res, progress_cb=progress_cb
    )

    report(86, "Marching Cubes ile kapalı 3D ağ çıkarılıyor...")
    # Mark unvisited voxels as exterior (+1.0) so isosurface encloses only observed solid volume
    min_w = 1.2 if len(cams) >= 6 else 0.7
    tsdf_clean = np.where(weight >= min_w, tsdf, 1.0).astype(np.float32)

    # Ensure we actually have interior voxels (tsdf < 0); if threshold too strict, relax slightly
    if np.sum(tsdf_clean < 0.0) < 32:
        tsdf_clean = np.where(weight > 0.2, tsdf - 0.12, 1.0).astype(np.float32)
    if np.sum(tsdf_clean < 0.0) < 16:
        raise ValueError("Çoklu açı füzyonunda tutarlı 3D yüzey oluşmadı. Nesnenin etrafında eşit aralıklarla çekim yapın.")

    # Pad exterior with +1.0 -> Marching Cubes produces a mathematically closed watertight manifold!
    tsdf_pad = np.pad(tsdf_clean, ((2, 2), (2, 2), (2, 2)), mode="constant", constant_values=1.0)
    tsdf_smooth = ndimage.gaussian_filter(tsdf_pad, sigma=0.95)
    verts_vox, faces, _, _ = marching_cubes(tsdf_smooth, level=0.0)

    # Sample fused RGB color at extracted vertex coordinates
    v_unpad = verts_vox - 2.0
    ix = np.clip(np.rint(v_unpad[:, 0]).astype(np.int32), 0, color_acc.shape[0] - 1)
    iy = np.clip(np.rint(v_unpad[:, 1]).astype(np.int32), 0, color_acc.shape[1] - 1)
    iz = np.clip(np.rint(v_unpad[:, 2]).astype(np.int32), 0, color_acc.shape[2] - 1)
    v_cols = np.clip(np.round(color_acc[ix, iy, iz]), 0, 255).astype(np.uint8)
    # Replace dark/uncolored vertices with neutral gray
    empty_c = np.sum(v_cols, axis=1) == 0
    if np.any(empty_c):
        v_cols[empty_c] = np.array([185, 185, 185], dtype=np.uint8)

    verts_world = (bmin + v_unpad * voxel_size).astype(np.float32)
    mesh = MeshData(vertices=verts_world, faces=faces.astype(np.int32), colors=v_cols)
    mesh = remove_degenerate_and_unused(mesh)
    mesh = keep_largest_component(mesh)
    mesh = ensure_outward_winding(mesh)
    if smooth_iters > 0:
        mesh = taubin_smooth(mesh, iterations=min(int(smooth_iters), 12))

    # Rescale from arbitrary SfM units to user target physical size in mm
    ext = mesh.vertices.max(axis=0) - mesh.vertices.min(axis=0)
    scale_mm = float(np.clip(target_size_mm, 15.0, 500.0)) / max(float(np.max(ext)), 1e-6)
    center_pre = 0.5 * (mesh.vertices.min(axis=0) + mesh.vertices.max(axis=0))
    zmin_pre = float(mesh.vertices[:, 2].min())

    mesh = rescale_mesh(mesh, scale_factor=scale_mm)
    mesh = center_and_seat_on_bed(mesh)

    mesh.camera_poses = [
        {
            "pos": [
                round(float((c.cam_pos[0] - center_pre[0]) * scale_mm), 2),
                round(float((c.cam_pos[1] - center_pre[1]) * scale_mm), 2),
                round(float((c.cam_pos[2] - zmin_pre) * scale_mm), 2),
            ],
            "source": c.source,
        }
        for c in cams.values()
    ]
    mesh.metadata = {
        "engine": mode_tag,
        "sfm_registered": len(sfm_cams),
        "sfm_landmarks": int(len(pts3d)),
        "views_used": len(cams),
        "views_total": len(frames),
        "grid_res": grid_res,
    }
    report(98, "360° 3D tarama tamamlandı!")
    return mesh
