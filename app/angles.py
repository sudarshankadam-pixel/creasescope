import numpy as np
from scipy.signal import savgol_filter


def angle_3pts(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Point `b` par banne wala internal 2D angle (degrees, 0..180)."""
    a = np.asarray(a[:2], dtype=np.float64)
    b = np.asarray(b[:2], dtype=np.float64)
    c = np.asarray(c[:2], dtype=np.float64)

    if np.any(np.isnan(a)) or np.any(np.isnan(b)) or np.any(np.isnan(c)):
        return np.nan

    ba = a - b
    bc = c - b
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)

    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return np.nan

    cos_theta = np.clip(np.dot(ba, bc) / (norm_ba * norm_bc), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def _interp_1d(arr: np.ndarray) -> np.ndarray:
    s = np.asarray(arr, dtype=np.float64).copy()
    n = len(s)
    if n == 0:
        return s
    valid = ~np.isnan(s)
    if np.all(valid):
        return s
    if not np.any(valid):
        return np.zeros(n, dtype=np.float64)
    idx = np.arange(n)
    return np.interp(idx, idx[valid], s[valid])


def _smooth_savgol(arr: np.ndarray, window: int = 9, poly: int = 2) -> np.ndarray:
    s = _interp_1d(arr)
    n = len(s)
    if n < 4:
        return s
    win = min(int(window), n if n % 2 == 1 else n - 1)
    if win < 3:
        return s
    if win % 2 == 0:
        win -= 1
    p = min(int(poly), win - 1)
    return savgol_filter(s, window_length=win, polyorder=p)


def _facing_sign(nose_x: np.ndarray, mid_hip_x: np.ndarray, f_knee_x: np.ndarray) -> float:
    """
    +1.0 agar batsman screen ke right side face kar raha hai,
    -1.0 agar batsman screen ke left side face kar raha hai.
    """
    diff_hip = nose_x - mid_hip_x
    v_hip = diff_hip[~np.isnan(diff_hip)]
    if v_hip.size > 0:
        med = float(np.nanmedian(v_hip))
        if abs(med) > 1e-3:
            return 1.0 if med >= 0 else -1.0

    diff_knee = f_knee_x - mid_hip_x
    v_knee = diff_knee[~np.isnan(diff_knee)]
    if v_knee.size > 0:
        med_k = float(np.nanmedian(v_knee))
        if abs(med_k) > 1e-3:
            return 1.0 if med_k >= 0 else -1.0

    return 1.0


def compute_batting_angles(landmarks: np.ndarray, handedness: str = "right") -> dict:
    """
    `landmarks` shape: (N, 33, 3) -> [x_px, y_px, visibility/conf]
    Returns smoothed angles and camera-side-aware torso-normalized alignment.
    """
    lm = np.asarray(landmarks, dtype=np.float32).copy()
    n_frames = lm.shape[0]

    sm_lm = lm.copy()
    for j in range(min(33, lm.shape[1])):
        sm_lm[:, j, 0] = _smooth_savgol(lm[:, j, 0], window=9, poly=2)
        sm_lm[:, j, 1] = _smooth_savgol(lm[:, j, 1], window=9, poly=2)

    is_right = handedness.lower().startswith("r")
    f_hip, b_hip = (23, 24) if is_right else (24, 23)
    f_knee, b_knee = (25, 26) if is_right else (26, 25)
    f_ankle, b_ankle = (27, 28) if is_right else (28, 27)

    f_sh, b_sh = (11, 12) if is_right else (12, 11)
    f_el, b_el = (13, 14) if is_right else (14, 13)
    f_wr, b_wr = (15, 16) if is_right else (16, 15)
    nose = 0

    mid_hip_x_raw = 0.5 * (sm_lm[:, 23, 0] + sm_lm[:, 24, 0])
    facing = _facing_sign(sm_lm[:, nose, 0], mid_hip_x_raw, sm_lm[:, f_knee, 0])

    front_knee = np.full(n_frames, np.nan, dtype=np.float64)
    back_knee = np.full(n_frames, np.nan, dtype=np.float64)
    front_elbow = np.full(n_frames, np.nan, dtype=np.float64)
    back_elbow = np.full(n_frames, np.nan, dtype=np.float64)
    torso_lean = np.full(n_frames, np.nan, dtype=np.float64)
    head_over_knee_norm = np.full(n_frames, np.nan, dtype=np.float64)
    head_knee_x_aligned = np.full(n_frames, np.nan, dtype=np.float64)
    front_wrist_hip_norm = np.full(n_frames, np.nan, dtype=np.float64)
    torso_len_arr = np.full(n_frames, np.nan, dtype=np.float64)

    for i in range(n_frames):
        fr = sm_lm[i]

        front_knee[i] = angle_3pts(fr[f_hip], fr[f_knee], fr[f_ankle])
        back_knee[i] = angle_3pts(fr[b_hip], fr[b_knee], fr[b_ankle])
        front_elbow[i] = angle_3pts(fr[f_sh], fr[f_el], fr[f_wr])
        back_elbow[i] = angle_3pts(fr[b_sh], fr[b_el], fr[b_wr])

        mid_sh = 0.5 * (fr[11, :2] + fr[12, :2])
        mid_hip = 0.5 * (fr[23, :2] + fr[24, :2])

        torso_len = np.nan
        if not (np.any(np.isnan(mid_sh)) or np.any(np.isnan(mid_hip))):
            vec = mid_sh - mid_hip
            norm_v = float(np.linalg.norm(vec))
            if norm_v > 1e-6:
                torso_len = norm_v
                torso_len_arr[i] = norm_v
                cos_v = np.clip(np.dot(vec, np.array([0.0, -1.0])) / norm_v, -1.0, 1.0)
                torso_lean[i] = float(np.degrees(np.arccos(cos_v)))

        if not (np.isnan(fr[nose, 0]) or np.isnan(fr[f_knee, 0])):
            # +ve => head ahead of front knee (towards bowler/facing side)
            # -ve => head falling back behind front knee
            aligned_dx = facing * float(fr[nose, 0] - fr[f_knee, 0])
            head_knee_x_aligned[i] = aligned_dx
            if torso_len is not None and not np.isnan(torso_len) and torso_len > 1e-6:
                head_over_knee_norm[i] = float(aligned_dx / torso_len)

        if torso_len is not None and not np.isnan(torso_len) and torso_len > 1e-6:
            if not np.any(np.isnan(fr[f_wr, :2])):
                front_wrist_hip_norm[i] = float(np.linalg.norm(fr[f_wr, :2] - mid_hip) / torso_len)

    return {
        "front_knee": _smooth_savgol(front_knee, window=9, poly=2),
        "back_knee": _smooth_savgol(back_knee, window=9, poly=2),
        "front_elbow": _smooth_savgol(front_elbow, window=9, poly=2),
        "back_elbow": _smooth_savgol(back_elbow, window=9, poly=2),
        "torso_lean": _smooth_savgol(torso_lean, window=9, poly=2),
        "head_over_knee": _smooth_savgol(head_over_knee_norm, window=9, poly=2),
        "head_knee_x": _smooth_savgol(head_knee_x_aligned, window=9, poly=2),
        "front_wrist_hip": _smooth_savgol(front_wrist_hip_norm, window=9, poly=2),
        "torso_length_px": _smooth_savgol(torso_len_arr, window=9, poly=2),
    }