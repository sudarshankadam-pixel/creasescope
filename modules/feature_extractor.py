import math
import yaml


def load_standards(yaml_path: str) -> dict:
    with open(yaml_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def compute_stance_features(kp) -> dict:
    """Compute core angles, alignment tilt, and normalized ankle base width."""
    sh_dx = float(kp.right_shoulder[0] - kp.left_shoulder[0])
    sh_dy = float(kp.right_shoulder[1] - kp.left_shoulder[1])
    shoulder_width = max(math.hypot(sh_dx, sh_dy), 1e-6)
    shoulder_tilt_deg = math.degrees(math.atan2(sh_dy, sh_dx))

    ak_dx = float(kp.right_ankle[0] - kp.left_ankle[0])
    ak_dy = float(kp.right_ankle[1] - kp.left_ankle[1])
    ankle_spread_px = math.hypot(ak_dx, ak_dy)
    ankle_width_ratio = ankle_spread_px / shoulder_width

    ankle_mid_x = 0.5 * (float(kp.left_ankle[0]) + float(kp.right_ankle[0]))
    ankle_mid_y = 0.5 * (float(kp.left_ankle[1]) + float(kp.right_ankle[1]))
    neck_offset_ratio = (float(kp.neck[0]) - ankle_mid_x) / shoulder_width

    neck_mid_dx = float(kp.neck[0]) - ankle_mid_x
    neck_mid_dy = float(kp.neck[1]) - ankle_mid_y
    spine_lean_deg = math.degrees(
        math.atan2(abs(neck_mid_dx), max(abs(neck_mid_dy), 1e-6))
    )

    return {
        "shoulder_width_px": round(shoulder_width, 2),
        "shoulder_tilt_deg": round(shoulder_tilt_deg, 2),
        "ankle_spread_px": round(ankle_spread_px, 2),
        "ankle_width_ratio": round(ankle_width_ratio, 3),
        "neck_offset_ratio": round(neck_offset_ratio, 3),
        "spine_lean_deg": round(spine_lean_deg, 2),
    }


def evaluate_deviations(features: dict, standards: dict) -> list[str]:
    deviations = []

    aw = standards.get("ankle_width_ratio", {})
    if aw:
        target = float(aw.get("target", 1.35))
        tol = float(aw.get("tolerance", 0.25))
        val = float(features["ankle_width_ratio"])
        if val < target - tol:
            deviations.append("Ankle Base Too Narrow")
        elif val > target + tol:
            deviations.append("Ankle Base Too Wide")

    st = standards.get("shoulder_tilt_deg", {})
    if st:
        target = float(st.get("target", 0.0))
        tol = float(st.get("tolerance", 8.0))
        val = float(features["shoulder_tilt_deg"])
        if abs(val - target) > tol:
            deviations.append("Shoulder Tilt Uneven")

    no = standards.get("neck_offset_ratio", {})
    if no:
        target = float(no.get("target", 0.0))
        tol = float(no.get("tolerance", 0.20))
        val = float(features["neck_offset_ratio"])
        if abs(val - target) > tol:
            deviations.append("Neck Drifting Off-Base")

    sl = standards.get("spine_lean_deg", {})
    if sl:
        max_allowed = float(sl.get("max_allowed", 18.0))
        if float(features["spine_lean_deg"]) > max_allowed:
            deviations.append("Excessive Spine Lean")

    return deviations