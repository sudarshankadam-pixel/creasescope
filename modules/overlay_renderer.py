import cv2
import numpy as np
from modules.pose_extractor import StanceKeypoints


def build_standard_keypoints(
    actual_kp: StanceKeypoints, target_ankle_ratio: float = 1.35
) -> StanceKeypoints:
    """Build a level, centered GREEN standard reference scaled to the batter's shoulder width."""
    l_sh = actual_kp.left_shoulder
    r_sh = actual_kp.right_shoulder
    sh_mid_x = 0.5 * (float(l_sh[0]) + float(r_sh[0]))
    sh_mid_y = 0.5 * (float(l_sh[1]) + float(r_sh[1]))
    sh_w = max(float(np.hypot(r_sh[0] - l_sh[0], r_sh[1] - l_sh[1])), 1.0)

    ank_mid_y = 0.5 * (float(actual_kp.left_ankle[1]) + float(actual_kp.right_ankle[1]))
    half_ankle = 0.5 * target_ankle_ratio * sh_w

    return StanceKeypoints(
        neck=np.array([sh_mid_x, sh_mid_y, 1.0], dtype=np.float32),
        left_shoulder=np.array([sh_mid_x - 0.5 * sh_w, sh_mid_y, 1.0], dtype=np.float32),
        right_shoulder=np.array([sh_mid_x + 0.5 * sh_w, sh_mid_y, 1.0], dtype=np.float32),
        left_ankle=np.array([sh_mid_x - half_ankle, ank_mid_y, 1.0], dtype=np.float32),
        right_ankle=np.array([sh_mid_x + half_ankle, ank_mid_y, 1.0], dtype=np.float32),
    )


def draw_dual_stance_overlay(
    frame_bgr,
    actual_kp: StanceKeypoints,
    standard_kp: StanceKeypoints,
    deviations: list[str],
):
    """Render RED actual skeleton/markers and GREEN standard reference overlay."""
    out = frame_bgr.copy()

    RED = (0, 0, 220)
    GREEN = (0, 180, 0)
    WHITE = (255, 255, 255)

    def pt2(p):
        return (int(round(float(p[0]))), int(round(float(p[1]))))

    # 1. GREEN Standard Overlay
    g_neck = pt2(standard_kp.neck)
    g_lsh, g_rsh = pt2(standard_kp.left_shoulder), pt2(standard_kp.right_shoulder)
    g_lak, g_rak = pt2(standard_kp.left_ankle), pt2(standard_kp.right_ankle)
    g_ank_mid = ((g_lak[0] + g_rak[0]) // 2, (g_lak[1] + g_rak[1]) // 2)

    cv2.line(out, g_lsh, g_rsh, GREEN, 2)
    cv2.line(out, g_lak, g_rak, GREEN, 2)
    cv2.line(out, g_neck, g_ank_mid, GREEN, 2)
    for joint in (g_neck, g_lsh, g_rsh, g_lak, g_rak):
        cv2.circle(out, joint, 6, GREEN, -1)

    # 2. RED Actual Overlay
    a_neck = pt2(actual_kp.neck)
    a_lsh, a_rsh = pt2(actual_kp.left_shoulder), pt2(actual_kp.right_shoulder)
    a_lak, a_rak = pt2(actual_kp.left_ankle), pt2(actual_kp.right_ankle)
    a_ank_mid = ((a_lak[0] + a_rak[0]) // 2, (a_lak[1] + a_rak[1]) // 2)

    cv2.line(out, a_lsh, a_rsh, RED, 2)
    cv2.line(out, a_lak, a_rak, RED, 2)
    cv2.line(out, a_neck, a_ank_mid, RED, 2)
    for joint in (a_neck, a_lsh, a_rsh, a_lak, a_rak):
        cv2.circle(out, joint, 6, RED, -1)
        cv2.circle(out, joint, 7, WHITE, 1)

    # 3. Legend & Error Callouts
    cv2.rectangle(out, (12, 12), (430, 62), (20, 20, 20), -1)
    cv2.putText(out, "RED: Actual Stance", (22, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2)
    cv2.putText(out, "GREEN: Standard Stance", (205, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN, 2)

    y_cursor = 92
    for msg in deviations[:4]:
        cv2.putText(
            out,
            f"[FIX] {msg}",
            (16, y_cursor),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            RED,
            2,
        )
        y_cursor += 26

    return out