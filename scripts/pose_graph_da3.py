"""Global Sim(3) pose-graph optimization, SIFT 2D-3D bridging, and loop closure for long routes."""

import math
import time
from collections import defaultdict

import numpy as np


def sim3_compose(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compose two 4x4 Sim(3) transforms."""
    return np.asarray(a, dtype=np.float64) @ np.asarray(b, dtype=np.float64)


def sim3_inverse(transform: np.ndarray) -> np.ndarray:
    """Return the exact analytic inverse of a 4x4 Sim(3) transform."""
    t = np.asarray(transform, dtype=np.float64)
    linear = t[:3, :3]
    scale = float(np.cbrt(np.linalg.det(linear)))
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("invalid Sim(3) scale for inversion")
    rot = linear / scale
    inv = np.eye(4, dtype=np.float64)
    inv_linear = (1.0 / scale) * rot.T
    inv[:3, :3] = inv_linear
    inv[:3, 3] = -(inv_linear @ t[:3, 3])
    return inv


def sim3_log(transform: np.ndarray) -> np.ndarray:
    """Map a 4x4 Sim(3) transform to 7D [wx, wy, wz, tx, ty, tz, log_s]."""
    from scipy.spatial.transform import Rotation

    t = np.asarray(transform, dtype=np.float64)
    linear = t[:3, :3]
    scale = float(np.cbrt(np.linalg.det(linear)))
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("invalid Sim(3) scale for log")
    rot = linear / scale
    rotvec = Rotation.from_matrix(rot).as_rotvec()
    return np.concatenate([rotvec, t[:3, 3], [math.log(scale)]]).astype(np.float64)


def sim3_exp(xi: np.ndarray) -> np.ndarray:
    """Map 7D [wx, wy, wz, tx, ty, tz, log_s] back to a 4x4 Sim(3) transform."""
    from scipy.spatial.transform import Rotation

    vec = np.asarray(xi, dtype=np.float64)
    rot = Rotation.from_rotvec(vec[:3]).as_matrix()
    scale = math.exp(float(np.clip(vec[6], -5.0, 5.0)))
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = scale * rot
    out[:3, 3] = vec[3:6]
    return out


def sim3_edge_residual(t_a: np.ndarray, t_b: np.ndarray, t_ab_meas: np.ndarray) -> np.ndarray:
    """Compute 7D geodesic residual log(T_ab_meas^-1 * T_a^-1 * T_b)."""
    err = sim3_compose(sim3_inverse(t_ab_meas), sim3_compose(sim3_inverse(t_a), t_b))
    return sim3_log(err)


def estimate_window_ground_height(window: dict) -> dict | None:
    """Estimate local camera height above a horizontal ground plane in window coordinates."""
    depth_all = window["depth"]
    conf_all = window["conf"]
    k_all = window["intrinsics"]
    ext_all = window["extrinsics"]
    h, w = depth_all.shape[1:]
    y0 = int(0.58 * h)
    if h - y0 < 8 or w < 16:
        return None

    pts_list = []
    cams = []
    for f in range(len(depth_all)):
        ext = ext_all[f].astype(np.float64)
        rot, trans = ext[:, :3], ext[:, 3]
        cams.append(-rot.T @ trans)
        ys, xs = np.mgrid[y0:h:4, 0:w:4]
        z = depth_all[f, ys, xs].astype(np.float64)
        c = conf_all[f, ys, xs].astype(np.float64)
        ok = np.isfinite(z) & (z > 0.0) & np.isfinite(c) & (c > 0.0)
        if not ok.any():
            continue
        pix = np.stack([xs[ok], ys[ok], np.ones(int(ok.sum()), dtype=np.float64)], axis=-1)
        cam = (pix @ np.linalg.inv(k_all[f].astype(np.float64)).T) * z[ok, None]
        wpts = (cam - trans) @ rot
        pts_list.append(wpts)

    if not pts_list:
        return None
    pts = np.concatenate(pts_list, axis=0)
    if len(pts) < 200:
        return None
    cams_arr = np.asarray(cams, dtype=np.float64)

    spread = float(np.median(np.linalg.norm(pts - np.median(pts, axis=0), axis=1)))
    if not math.isfinite(spread) or spread <= 1e-8:
        return None
    tol = 0.03 * spread

    rng = np.random.default_rng(0)
    best_inliers = None
    n_pts = len(pts)
    for _ in range(120):
        idx = rng.choice(n_pts, 3, replace=False)
        p0, p1, p2 = pts[idx]
        n = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(n))
        if norm < 1e-8:
            continue
        n /= norm
        if n[1] > 0.0:
            n = -n
        if abs(n[1]) < 0.92:
            continue
        d_off = -float(n @ p0)
        inl = np.abs(pts @ n + d_off) <= tol
        if best_inliers is None or int(inl.sum()) > int(best_inliers.sum()):
            best_inliers = inl

    if best_inliers is None or int(best_inliers.sum()) < 150:
        return None
    inl_ratio = float(best_inliers.mean())
    if inl_ratio < 0.35:
        return None

    p_in = pts[best_inliers]
    center = p_in.mean(axis=0)
    _, _, vt = np.linalg.svd(p_in - center, full_matrices=False)
    normal = vt[-1]
    if normal[1] > 0.0:
        normal = -normal
    if abs(normal[1]) < 0.92:
        return None
    d_off = -float(normal @ center)
    heights = cams_arr @ normal + d_off
    h_local = float(np.median(heights))
    if not math.isfinite(h_local) or h_local <= 1e-4:
        return None

    return {
        "h_local": h_local,
        "inlier_ratio": round(inl_ratio, 4),
        "abs_ny": round(float(abs(normal[1])), 4),
        "inlier_count": int(best_inliers.sum()),
    }


def compute_window_descriptor(window: dict) -> np.ndarray:
    """Compute a compact L2-normalized grayscale + gradient descriptor from a window's middle frame."""
    import cv2

    imgs = window["image"]
    mid = imgs[len(imgs) // 2]
    gray = cv2.cvtColor(mid, cv2.COLOR_RGB2GRAY) if mid.ndim == 3 else mid
    small = cv2.resize(gray, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    small -= small.mean()
    norm_s = float(np.linalg.norm(small))
    if norm_s > 1e-6:
        small /= norm_s

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = cv2.resize(np.hypot(gx, gy), (16, 9), interpolation=cv2.INTER_AREA).ravel()
    norm_g = float(np.linalg.norm(gmag))
    if norm_g > 1e-6:
        gmag /= norm_g

    desc = np.concatenate([small, gmag]).astype(np.float32)
    norm_d = float(np.linalg.norm(desc))
    if norm_d > 1e-6:
        desc /= norm_d
    return desc


def find_loop_candidates(
    descriptors: dict[int, np.ndarray],
    min_window_gap: int = 5,
    min_cosine: float = 0.82,
    max_per_window: int = 3,
) -> list[tuple[int, int, float]]:
    """Find non-adjacent window pairs (i < j) with high descriptor cosine similarity."""
    ids = sorted(descriptors.keys())
    if len(ids) < 2:
        return []
    mat = np.stack([descriptors[k] for k in ids], axis=0)
    sim_mat = mat @ mat.T
    candidates: list[tuple[int, int, float]] = []
    for row_idx, j_id in enumerate(ids):
        per_j: list[tuple[int, int, float]] = []
        for col_idx in range(row_idx):
            i_id = ids[col_idx]
            if j_id - i_id < min_window_gap:
                continue
            sim = float(sim_mat[row_idx, col_idx])
            if sim >= min_cosine:
                per_j.append((i_id, j_id, sim))
        per_j.sort(key=lambda item: item[2], reverse=True)
        candidates.extend(per_j[:max_per_window])
    return candidates


def estimate_feature_sim3(
    win_a: dict,
    win_b: dict,
    frame_pairs: list[tuple[int, int]],
    min_inliers: int = 25,
    require_two_frame_reproj: bool = False,
) -> tuple[np.ndarray, dict] | None:
    """Estimate T_{a <- b} in Sim(3) from SIFT 2D-3D correspondences across non-shared frames."""
    import cv2

    try:
        from align_da3 import (
            MAX_RELATIVE_SCALE,
            MIN_RELATIVE_SCALE,
            fit_similarity_ransac,
            residuals,
            smooth_depth_mask,
        )
    except ImportError:
        from scripts.align_da3 import (
            MAX_RELATIVE_SCALE,
            MIN_RELATIVE_SCALE,
            fit_similarity_ransac,
            residuals,
            smooth_depth_mask,
        )

    sift = cv2.SIFT_create(nfeatures=800)
    bf = cv2.BFMatcher(cv2.NORM_L2)

    pts_a_all, pts_b_all = [], []
    per_pair_records = []
    na, nb = len(win_a["depth"]), len(win_b["depth"])

    for raw_fa, raw_fb in frame_pairs:
        fa = raw_fa if raw_fa >= 0 else na + raw_fa
        fb = raw_fb if raw_fb >= 0 else nb + raw_fb
        if not (0 <= fa < na and 0 <= fb < nb):
            continue

        img_a = win_a["image"][fa]
        img_b = win_b["image"][fb]
        gray_a = cv2.cvtColor(img_a, cv2.COLOR_RGB2GRAY) if img_a.ndim == 3 else img_a
        gray_b = cv2.cvtColor(img_b, cv2.COLOR_RGB2GRAY) if img_b.ndim == 3 else img_b
        kp_a, des_a = sift.detectAndCompute(gray_a, None)
        kp_b, des_b = sift.detectAndCompute(gray_b, None)
        if des_a is None or des_b is None or len(kp_a) < 8 or len(kp_b) < 8:
            continue

        knn_ab = bf.knnMatch(des_a, des_b, k=2)
        good_ab = {}
        for pair in knn_ab:
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                good_ab[pair[0].queryIdx] = pair[0].trainIdx
        knn_ba = bf.knnMatch(des_b, des_a, k=2)
        mutual = []
        for pair in knn_ba:
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                if good_ab.get(pair[0].trainIdx) == pair[0].queryIdx:
                    mutual.append((pair[0].trainIdx, pair[0].queryIdx))
        if not mutual:
            continue

        da, ca = win_a["depth"][fa], win_a["conf"][fa]
        db, cb = win_b["depth"][fb], win_b["conf"][fb]
        va = np.isfinite(da) & (da > 0.0) & np.isfinite(ca) & (ca > 0.0) & smooth_depth_mask(da)
        vb = np.isfinite(db) & (db > 0.0) & np.isfinite(cb) & (cb > 0.0) & smooth_depth_mask(db)
        ha, wa = da.shape
        hb, wb = db.shape
        ka_inv = np.linalg.inv(win_a["intrinsics"][fa].astype(np.float64))
        kb_inv = np.linalg.inv(win_b["intrinsics"][fb].astype(np.float64))
        ea = win_a["extrinsics"][fa].astype(np.float64)
        eb = win_b["extrinsics"][fb].astype(np.float64)

        pair_pa, pair_pb, pair_uva = [], [], []
        for idx_a, idx_b in mutual:
            ua, va_f = kp_a[idx_a].pt
            ub, vb_f = kp_b[idx_b].pt
            uia, via = int(round(ua)), int(round(va_f))
            uib, vib = int(round(ub)), int(round(vb_f))
            if not (0 <= uia < wa and 0 <= via < ha and 0 <= uib < wb and 0 <= vib < hb):
                continue
            if not (va[via, uia] and vb[vib, uib]):
                continue
            za = float(da[via, uia])
            zb = float(db[vib, uib])
            cam_a = (ka_inv @ np.array([ua, va_f, 1.0], dtype=np.float64)) * za
            cam_b = (kb_inv @ np.array([ub, vb_f, 1.0], dtype=np.float64)) * zb
            world_a = (cam_a - ea[:, 3]) @ ea[:, :3]
            world_b = (cam_b - eb[:, 3]) @ eb[:, :3]
            pair_pa.append(world_a)
            pair_pb.append(world_b)
            pair_uva.append([ua, va_f])

        if pair_pa:
            pa_arr = np.asarray(pair_pa, dtype=np.float64)
            pb_arr = np.asarray(pair_pb, dtype=np.float64)
            pts_a_all.append(pa_arr)
            pts_b_all.append(pb_arr)
            per_pair_records.append((fa, pa_arr, pb_arr, np.asarray(pair_uva, dtype=np.float64)))

    if not pts_a_all:
        return None
    pa = np.concatenate(pts_a_all, axis=0)
    pb = np.concatenate(pts_b_all, axis=0)
    if len(pa) < min_inliers:
        return None

    try:
        transform = fit_similarity_ransac(pb, pa, np.ones(len(pa), dtype=np.float64), inlier_threshold=0.12)
    except (ValueError, np.linalg.LinAlgError):
        return None

    rel_scale = float(np.cbrt(np.linalg.det(transform[:3, :3])))
    if not (MIN_RELATIVE_SCALE <= rel_scale <= MAX_RELATIVE_SCALE):
        return None

    try:
        err = residuals(pb, pa, transform)
    except ValueError:
        return None
    inliers = err <= 0.15
    inlier_count = int(inliers.sum())
    inlier_ratio = float(inliers.mean())
    if inlier_count < min_inliers or inlier_ratio < 0.45:
        return None
    med_err = float(np.median(err[inliers]))
    if med_err > 0.12:
        return None

    if require_two_frame_reproj:
        passed_frames = 0
        for fa, _, pb_arr, uva_arr in per_pair_records:
            if len(pb_arr) < 15:
                continue
            p_in_a = pb_arr @ transform[:3, :3].T + transform[:3, 3]
            ea = win_a["extrinsics"][fa].astype(np.float64)
            ka = win_a["intrinsics"][fa].astype(np.float64)
            cam_a = p_in_a @ ea[:, :3].T + ea[:, 3]
            z_a = cam_a[:, 2]
            ok_z = z_a > 1e-4
            if int(ok_z.sum()) < 15:
                continue
            u_proj = ka[0, 0] * (cam_a[ok_z, 0] / z_a[ok_z]) + ka[0, 2]
            v_proj = ka[1, 1] * (cam_a[ok_z, 1] / z_a[ok_z]) + ka[1, 2]
            px_err = np.hypot(u_proj - uva_arr[ok_z, 0], v_proj - uva_arr[ok_z, 1])
            if int((px_err <= 4.0).sum()) >= 15:
                passed_frames += 1
        if passed_frames < 2:
            return None

    return transform, {
        "matches": int(len(pa)),
        "inliers": inlier_count,
        "inlier_ratio": round(inlier_ratio, 4),
        "median_inlier_error": round(med_err, 4),
        "rel_scale": round(rel_scale, 4),
    }


def _cam_height_stats(node_ids: list[int], transforms: dict[int, np.ndarray], ground_heights: dict[int, dict]) -> tuple[float, float]:
    vals = []
    for nid in node_ids:
        if nid not in ground_heights:
            continue
        s = float(np.cbrt(np.linalg.det(transforms[nid][:3, :3])))
        vals.append(s * float(ground_heights[nid]["h_local"]))
    if len(vals) < 2:
        return 0.0, 1.0
    arr = np.asarray(vals, dtype=np.float64)
    cv = float(np.std(arr) / max(float(np.mean(arr)), 1e-8))
    ratio = float(np.max(arr) / max(float(np.min(arr)), 1e-8))
    return cv, ratio


def optimize_sim3_pose_graph(
    node_ids: list[int],
    root_id: int,
    init_transforms: dict[int, np.ndarray],
    edges: list[dict],
    ground_heights: dict[int, dict] | None = None,
) -> tuple[dict[int, np.ndarray], dict]:
    """Globally optimize Sim(3) window transforms over sequential, skip-2, loop, and ground-height priors."""
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix

    start = time.perf_counter()
    ordered = list(node_ids)
    free_ids = [nid for nid in ordered if nid != root_id]
    id_to_slot = {nid: idx for idx, nid in enumerate(free_ids)}
    ground_heights = ground_heights or {}
    reliable_ground = [nid for nid in ordered if nid in ground_heights]

    if not free_ids or not edges:
        cv0, r0 = _cam_height_stats(ordered, init_transforms, ground_heights)
        return dict(init_transforms), {
            "optimized": False,
            "nodes": len(ordered),
            "edges_total": len(edges),
            "ground_prior_nodes": len(reliable_ground),
            "cam_height_cv_before": round(cv0, 4),
            "cam_height_cv_after": round(cv0, 4),
            "cam_height_ratio_before": round(r0, 4),
            "cam_height_ratio_after": round(r0, 4),
            "elapsed_seconds": round(time.perf_counter() - start, 4),
        }

    x0 = np.concatenate([sim3_log(init_transforms[nid]) for nid in free_ids], axis=0)
    n_vars = len(x0)

    n_edge_rows = 7 * len(edges)
    n_gpair_rows = max(0, len(reliable_ground) - 1)
    n_ganchor_rows = max(0, len(reliable_ground) - 1)
    total_rows = n_edge_rows + n_gpair_rows + n_ganchor_rows

    sparsity = lil_matrix((total_rows, n_vars), dtype=int)
    row = 0
    for e in edges:
        for nid in (e["src"], e["dst"]):
            if nid in id_to_slot:
                c0 = 7 * id_to_slot[nid]
                sparsity[row:row + 7, c0:c0 + 7] = 1
        row += 7
    for k in range(len(reliable_ground) - 1):
        for nid in (reliable_ground[k], reliable_ground[k + 1]):
            if nid in id_to_slot:
                sparsity[row, 7 * id_to_slot[nid] + 6] = 1
        row += 1
    if len(reliable_ground) >= 2:
        g0 = reliable_ground[0]
        for gk in reliable_ground[1:]:
            for nid in (g0, gk):
                if nid in id_to_slot:
                    sparsity[row, 7 * id_to_slot[nid] + 6] = 1
            row += 1

    def unpack(x: np.ndarray) -> dict[int, np.ndarray]:
        t_map = {root_id: np.eye(4, dtype=np.float64)}
        for nid, slot in id_to_slot.items():
            t_map[nid] = sim3_exp(x[7 * slot:7 * slot + 7])
        return t_map

    def residual_fn(x: np.ndarray) -> np.ndarray:
        t_map = unpack(x)
        res_parts = []
        for e in edges:
            w_sqrt = math.sqrt(float(e["weight"]))
            res_parts.append(w_sqrt * sim3_edge_residual(t_map[e["src"]], t_map[e["dst"]], e["transform"]))

        if len(reliable_ground) >= 2:
            log_hs = {}
            for nid in reliable_ground:
                s_i = float(np.cbrt(np.linalg.det(t_map[nid][:3, :3])))
                log_hs[nid] = math.log(max(s_i * float(ground_heights[nid]["h_local"]), 1e-8))
            gpair_w = 0.35
            for k in range(len(reliable_ground) - 1):
                res_parts.append(np.array([gpair_w * (log_hs[reliable_ground[k + 1]] - log_hs[reliable_ground[k]])]))
            ganchor_w = 0.25
            g0 = reliable_ground[0]
            for gk in reliable_ground[1:]:
                res_parts.append(np.array([ganchor_w * (log_hs[gk] - log_hs[g0])]))

        return np.concatenate(res_parts, axis=0)

    r0_vec = residual_fn(x0)
    cost_before = float(0.5 * np.dot(r0_vec, r0_vec))
    cv_before, ratio_before = _cam_height_stats(ordered, init_transforms, ground_heights)

    sol = least_squares(
        residual_fn,
        x0,
        method="trf",
        loss="soft_l1",
        f_scale=0.1,
        jac_sparsity=sparsity,
        max_nfev=80,
    )
    opt_transforms = unpack(sol.x)
    r1_vec = residual_fn(sol.x)
    cost_after = float(0.5 * np.dot(r1_vec, r1_vec))
    cv_after, ratio_after = _cam_height_stats(ordered, opt_transforms, ground_heights)

    counts = defaultdict(int)
    for e in edges:
        counts[e.get("kind", "sequential")] += 1

    stats = {
        "optimized": bool(sol.success),
        "nodes": len(ordered),
        "edges_total": len(edges),
        "sequential_edges": counts["sequential"],
        "skip2_edges_accepted": counts["skip2"],
        "feature_bridges_used": counts["feature_bridge"],
        "loop_closures_accepted": counts["loop"],
        "ground_prior_nodes": len(reliable_ground),
        "cost_before": round(cost_before, 6),
        "cost_after": round(cost_after, 6),
        "cam_height_cv_before": round(cv_before, 4),
        "cam_height_cv_after": round(cv_after, 4),
        "cam_height_ratio_before": round(ratio_before, 4),
        "cam_height_ratio_after": round(ratio_after, 4),
        "elapsed_seconds": round(time.perf_counter() - start, 4),
    }
    return opt_transforms, stats
