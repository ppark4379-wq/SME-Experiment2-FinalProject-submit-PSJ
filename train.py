import time

import numpy as np
from scipy.io import loadmat
from scipy.optimize import least_squares


W_NEG = 1e-3
EPS = 1e-9
MAX_SUBSET_NFEV = 14
MAX_FULL_NFEV = 35
MAX_FINAL_NFEV = 35


def _as_float_array(x):
    return np.asarray(x, dtype=float)


def _load_base_stations(data):
    if "p_bs" in data:
        B = _as_float_array(data["p_bs"])
    elif "BS_positions" in data:
        B = _as_float_array(data["BS_positions"])
    else:
        raise KeyError("DH_FR1.mat must contain p_bs or BS_positions.")

    if B.shape == (18, 2):
        B = B.T
    if B.shape[0] != 2:
        raise ValueError("Base station coordinates must have shape (2, 18) or (18, 2).")
    return B


def load_input_data(path="DH_FR1.mat"):
    data = loadmat(path, variable_names=["d_hat", "p_bs", "BS_positions"])
    if "d_hat" not in data:
        raise KeyError("DH_FR1.mat must contain d_hat.")

    d_hat = _as_float_array(data["d_hat"])
    if d_hat.ndim != 2:
        raise ValueError("d_hat must be a 2D array.")
    if d_hat.shape[0] != 18 and d_hat.shape[1] == 18:
        d_hat = d_hat.T
    if d_hat.shape[0] != 18:
        raise ValueError("d_hat must have shape (18, num_user).")

    B = _load_base_stations(data)
    if B.shape[1] != d_hat.shape[0]:
        raise ValueError("The number of base stations in d_hat and coordinates must match.")
    return d_hat, B


def _valid_indices(d):
    idx = np.flatnonzero(np.isfinite(d) & (d > 0.0))
    return idx if idx.size >= 3 else np.arange(d.size)


def _initial_guess(d, B):
    valid = _valid_indices(d)
    dv = d[valid]
    order = valid[np.argsort(np.nan_to_num(dv, nan=np.inf))]
    k = min(max(4, len(order) // 3), len(order))
    chosen = order[:k]
    weights = 1.0 / np.maximum(d[chosen], 1.0)
    weights = weights / np.maximum(np.sum(weights), EPS)
    x0 = B[:, chosen] @ weights
    if not np.all(np.isfinite(x0)):
        x0 = np.mean(B[:, valid], axis=1)
    return x0


def _bounds_for_problem(d, B):
    finite_d = d[np.isfinite(d) & (d > 0.0)]
    span = np.maximum(np.ptp(B, axis=1), 1.0)
    radius = np.max(finite_d) if finite_d.size else float(np.max(span))
    margin = radius + 2.0 * float(np.max(span)) + 100.0
    lower = np.min(B, axis=1) - margin
    upper = np.max(B, axis=1) + margin
    return lower, upper


def _residual(x, d, B, indices, mode):
    idx = np.asarray(indices, dtype=int)
    diff = x[:, None] - B[:, idx]
    dist = np.sqrt(np.sum(diff * diff, axis=0) + EPS)
    r = dist - d[idx]
    if mode == "oub":
        return np.where(r >= 0.0, r, np.sqrt(W_NEG) * r)
    return r


def _jacobian(x, d, B, indices, mode):
    idx = np.asarray(indices, dtype=int)
    diff = x[:, None] - B[:, idx]
    dist = np.sqrt(np.sum(diff * diff, axis=0) + EPS)
    J = (diff / dist).T
    if mode == "oub":
        r = dist - d[idx]
        J = J * np.where(r >= 0.0, 1.0, np.sqrt(W_NEG))[:, None]
    return J


def _solve_branch(d, B, indices, start, mode, max_nfev=MAX_SUBSET_NFEV):
    valid = np.intersect1d(np.asarray(indices, dtype=int), _valid_indices(d), assume_unique=False)
    if valid.size < 3:
        valid = _valid_indices(d)
    if valid.size < 3:
        return np.asarray(start, dtype=float)

    lower, upper = _bounds_for_problem(d, B)
    x0 = np.clip(np.asarray(start, dtype=float), lower + 1e-6, upper - 1e-6)
    try:
        result = least_squares(
            _residual,
            x0,
            jac=_jacobian,
            args=(d, B, valid, mode),
            loss="soft_l1",
            f_scale=10.0,
            bounds=(lower, upper),
            max_nfev=max_nfev,
            xtol=1e-6,
            ftol=1e-6,
            gtol=1e-6,
        )
        if result.success or np.all(np.isfinite(result.x)):
            return result.x.astype(float)
    except Exception:
        pass
    return x0


def _circular_distance(a, b):
    return np.abs(np.angle(np.exp(1j * (a - b))))


def _spread_subset(B, center, size, offset):
    angles = np.arctan2(B[1] - center[1], B[0] - center[0])
    selected = []
    for j in range(size):
        target = offset + 2.0 * np.pi * j / size
        order = np.argsort(_circular_distance(angles, target))
        for idx in order:
            idx = int(idx)
            if idx not in selected:
                selected.append(idx)
                break
    return tuple(sorted(selected))


def _build_subset_library(d, B, warm_center):
    n_bs = B.shape[1]
    subsets = [tuple(range(n_bs))]

    valid = _valid_indices(d)
    raw_res = np.full(n_bs, -np.inf, dtype=float)
    diff = warm_center[:, None] - B[:, valid]
    dist = np.sqrt(np.sum(diff * diff, axis=0) + EPS)
    raw_res[valid] = np.abs(dist - d[valid])
    suspicious = np.argsort(raw_res)[::-1][:8]
    subsets.extend(tuple(j for j in range(n_bs) if j != i) for i in suspicious)

    spread_specs = [
        (6, 0.0),
        (6, np.pi / 8.0),
        (6, np.pi / 4.0),
        (6, 3.0 * np.pi / 8.0),
        (9, 0.0),
        (9, np.pi / 9.0),
        (9, 2.0 * np.pi / 9.0),
        (9, np.pi / 3.0),
    ]
    subsets.extend(_spread_subset(B, warm_center, size, offset) for size, offset in spread_specs)

    unique = []
    seen = set()
    for subset in subsets:
        if subset not in seen and len(subset) >= 3:
            seen.add(subset)
            unique.append(np.array(subset, dtype=int))
    return unique


def _geometric_median(points, max_iter=60, tol=1e-5):
    P = np.asarray(points, dtype=float)
    if P.ndim == 1:
        return P
    P = P[np.all(np.isfinite(P), axis=1)]
    if P.size == 0:
        return np.zeros(2, dtype=float)

    x = np.median(P, axis=0)
    for _ in range(max_iter):
        dist = np.linalg.norm(P - x, axis=1)
        close = dist < EPS
        if np.any(close):
            return P[np.argmax(close)].copy()
        weights = 1.0 / np.maximum(dist, EPS)
        x_new = np.sum(P * weights[:, None], axis=0) / np.sum(weights)
        if np.linalg.norm(x_new - x) < tol:
            return x_new
        x = x_new
    return x


def _robust_scale(values):
    v = np.asarray(values, dtype=float)
    med = np.median(v)
    mad = np.median(np.abs(v - med))
    scale = 1.4826 * mad
    if scale < EPS:
        scale = np.std(v) + EPS
    return med, scale


def _robust_z(values):
    med, scale = _robust_scale(values)
    if scale < 10.0 * EPS:
        return np.zeros_like(np.asarray(values, dtype=float))
    return (np.asarray(values, dtype=float) - med) / scale


def _agreement_score(x, d, B, mode):
    valid = _valid_indices(d)
    r = _residual(np.asarray(x, dtype=float), d, B, valid, mode)
    a = np.abs(r)
    med = np.median(a)
    mad = np.median(np.abs(a - med))
    return float(med + 1.4826 * mad)


def _geometry_score(x, d, B):
    valid = _valid_indices(d)
    diff = np.asarray(x, dtype=float)[:, None] - B[:, valid]
    dist = np.sqrt(np.sum(diff * diff, axis=0) + EPS)
    J = (diff / dist).T
    H = J.T @ J + 1e-6 * np.eye(2)
    try:
        return float(np.sqrt(np.trace(np.linalg.inv(H))))
    except np.linalg.LinAlgError:
        return float(np.sqrt(np.trace(np.linalg.pinv(H))))


def _score_hypotheses(hypotheses, d, B):
    points = np.array([h[0] for h in hypotheses], dtype=float)
    center = _geometric_median(points)
    R = np.array([_agreement_score(h[0], d, B, h[1]) for h in hypotheses])
    D = np.linalg.norm(points - center[None, :], axis=1)
    G = np.array([_geometry_score(h[0], d, B) for h in hypotheses])
    Q = _robust_z(R) + 0.6 * _robust_z(D) + 0.4 * _robust_z(G)
    stats = {
        "center": center,
        "R": R,
        "D": D,
        "G": G,
        "R_scale": _robust_scale(R),
        "D_scale": _robust_scale(D),
        "G_scale": _robust_scale(G),
    }
    return Q, stats


def _elite_consensus(hypotheses, scores):
    n = len(hypotheses)
    elite_count = max(3, int(np.ceil(0.2 * n)))
    elite_idx = np.argsort(scores)[:elite_count]
    elite_points = np.array([hypotheses[i][0] for i in elite_idx], dtype=float)
    return _geometric_median(elite_points)


def _z_from_stats(value, med_scale):
    med, scale = med_scale
    if scale < 10.0 * EPS:
        return 0.0
    return float((value - med) / scale)


def _candidate_score(x, mode, d, B, cloud_stats):
    center = cloud_stats["center"]
    R = _agreement_score(x, d, B, mode)
    D = float(np.linalg.norm(np.asarray(x, dtype=float) - center))
    G = _geometry_score(x, d, B)
    return (
        _z_from_stats(R, cloud_stats["R_scale"])
        + 0.6 * _z_from_stats(D, cloud_stats["D_scale"])
        + 0.4 * _z_from_stats(G, cloud_stats["G_scale"])
    )


def _final_refinement(d, B, p_cons, cloud_stats):
    all_idx = np.arange(B.shape[1])
    x_oub = _solve_branch(d, B, all_idx, p_cons, "oub", max_nfev=MAX_FINAL_NFEV)
    x_sym = _solve_branch(d, B, all_idx, p_cons, "sym", max_nfev=MAX_FINAL_NFEV)
    q_oub = _candidate_score(x_oub, "oub", d, B, cloud_stats)
    q_sym = _candidate_score(x_sym, "sym", d, B, cloud_stats)

    # The symmetric branch must win by a visible margin before replacing OUB.
    if q_sym + 0.15 < q_oub:
        return x_sym
    return x_oub


def localize_one_user(d, B):
    d = np.asarray(d, dtype=float).reshape(-1)
    B = np.asarray(B, dtype=float)
    x0 = _initial_guess(d, B)

    all_idx = np.arange(B.shape[1])
    x_full_oub = _solve_branch(d, B, all_idx, x0, "oub", max_nfev=MAX_FULL_NFEV)
    x_full_sym = _solve_branch(d, B, all_idx, x0, "sym", max_nfev=MAX_FULL_NFEV)
    warm_center = _geometric_median(np.vstack([x0, x_full_oub, x_full_sym]))
    subsets = _build_subset_library(d, B, warm_center)

    hypotheses = []
    for subset in subsets:
        if subset.size == B.shape[1]:
            x_oub = x_full_oub
        else:
            x_oub = _solve_branch(d, B, subset, x_full_oub, "oub")
        hypotheses.append((x_oub, "oub"))

    scores, cloud_stats = _score_hypotheses(hypotheses, d, B)
    p_cons = _elite_consensus(hypotheses, scores)
    return _final_refinement(d, B, p_cons, cloud_stats)


def run_inference(d_hat, B):
    num_user = d_hat.shape[1]
    p_hat = np.empty((2, num_user), dtype=float)
    for user_idx in range(num_user):
        p_hat[:, user_idx] = localize_one_user(d_hat[:, user_idx], B)
    return p_hat


def _load_ground_truth_if_present(path="DH_FR1.mat"):
    data = loadmat(path, variable_names=["p"])
    if "p" not in data:
        return None
    p = np.asarray(data["p"], dtype=float)
    if p.ndim != 2:
        return None
    if p.shape[0] != 2 and p.shape[1] == 2:
        p = p.T
    if p.shape[0] != 2:
        return None
    return p


def _print_metrics(errors):
    print(f"mean error: {np.mean(errors):.6f}")
    print(f"median error: {np.median(errors):.6f}")
    print(f"RMSE: {np.sqrt(np.mean(errors ** 2)):.6f}")
    print(f"90% error: {np.percentile(errors, 90):.6f}")
    print(f"95% error: {np.percentile(errors, 95):.6f}")
    print(f"max error: {np.max(errors):.6f}")


def main():
    start = time.perf_counter()
    d_hat, B = load_input_data("DH_FR1.mat")
    p_hat = run_inference(d_hat, B)
    runtime = time.perf_counter() - start

    p = _load_ground_truth_if_present("DH_FR1.mat")
    if p is not None:
        if p.shape[1] != p_hat.shape[1]:
            raise ValueError("Ground-truth p and p_hat have different user counts.")
        errors = np.linalg.norm(p_hat - p, axis=0)
        _print_metrics(errors)
        print(f"runtime: {runtime:.6f}")
        print(f"p_hat shape: {p_hat.shape}")
    else:
        print(f"p_hat shape: {p_hat.shape}")
    return p_hat


if __name__ == "__main__":
    main()
