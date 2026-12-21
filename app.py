from collections import Counter
from datetime import datetime
from pathlib import Path
import tempfile
import cv2
import streamlit as st

from modules.feature_extractor import (
    compute_stance_features,
    evaluate_deviations,
    load_standards,
)
from modules.overlay_renderer import (
    build_standard_keypoints,
    draw_dual_stance_overlay,
)
from modules.pdf_report_generator import generate_stance_summary_pdf
from modules.pose_extractor import PoseExtractor
from modules.video_extractor import extract_frames

st.set_page_config(
    page_title="CreaseScope Pro | AI Batting Stance Analyzer",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    h1, h2, h3, .hero-title, .kpi-val {
        font-family: 'Space Grotesk', 'Inter', sans-serif;
    }
    .stApp {
        background:
            radial-gradient(ellipse 80% 50% at 85% -10%, rgba(16, 185, 129, 0.22), transparent 60%),
            radial-gradient(ellipse 60% 45% at 10% 15%, rgba(14, 165, 233, 0.14), transparent 55%),
            #06090e;
        color: #f1f5f9;
    }
    .topbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 10px 18px;
        border-radius: 14px;
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.16);
        backdrop-filter: blur(10px);
        margin-bottom: 16px;
    }
    .brand {
        display: flex;
        align-items: center;
        gap: 10px;
        font-weight: 800;
        font-size: 17px;
        letter-spacing: 0.3px;
    }
    .brand-dot {
        width: 10px;
        height: 10px;
        border-radius: 50%;
        background: #10b981;
        box-shadow: 0 0 12px #10b981;
    }
    .hero-banner {
        position: relative;
        overflow: hidden;
        border-radius: 22px;
        padding: 32px 34px;
        background: linear-gradient(125deg, rgba(16, 185, 129, 0.20) 0%, rgba(15, 23, 42, 0.92) 55%, rgba(2, 132, 199, 0.16) 100%);
        border: 1px solid rgba(52, 211, 153, 0.32);
        box-shadow: 0 20px 50px rgba(0, 0, 0, 0.45);
        margin-bottom: 22px;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        margin-top: 16px;
    }
    .pill {
        padding: 6px 13px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.4px;
    }
    .pill-emerald {
        background: rgba(16, 185, 129, 0.18);
        color: #6ee7b7;
        border: 1px solid rgba(52, 211, 153, 0.4);
    }
    .pill-red {
        background: rgba(239, 68, 68, 0.18);
        color: #fca5a5;
        border: 1px solid rgba(248, 113, 113, 0.4);
    }
    .pill-sky {
        background: rgba(14, 165, 233, 0.16);
        color: #7dd3fc;
        border: 1px solid rgba(56, 189, 248, 0.35);
    }
    .kpi-card {
        background: linear-gradient(180deg, rgba(30, 41, 59, 0.68), rgba(15, 23, 42, 0.88));
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 16px;
        padding: 20px 22px;
        transition: transform 0.18s ease, border-color 0.18s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        border-color: rgba(52, 211, 153, 0.45);
    }
    .kpi-label {
        font-size: 11px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.9px;
        color: #94a3b8;
    }
    .kpi-val {
        font-size: 30px;
        font-weight: 800;
        margin-top: 6px;
        color: #f8fafc;
    }
    .kpi-sub {
        font-size: 12px;
        color: #64748b;
        margin-top: 4px;
    }
    .verdict-box {
        border-radius: 16px;
        padding: 18px 22px;
        margin: 14px 0 20px 0;
        border-left: 5px solid #10b981;
        background: rgba(16, 185, 129, 0.10);
    }
    .verdict-warn {
        border-left-color: #f59e0b;
        background: rgba(245, 158, 11, 0.11);
    }
    .glass-panel {
        background: rgba(15, 23, 42, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 18px;
        padding: 20px;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        color: #ffffff;
        border: none;
        border-radius: 12px;
        padding: 13px 22px;
        font-weight: 800;
        font-size: 15px;
        width: 100%;
        box-shadow: 0 10px 26px rgba(16, 185, 129, 0.32);
    }
    .stButton > button[kind="primary"]:hover {
        filter: brightness(1.08);
    }
    .stDownloadButton > button {
        background: rgba(15, 23, 42, 0.92);
        color: #f8fafc;
        border: 1px solid rgba(52, 211, 153, 0.45);
        border-radius: 12px;
        padding: 10px 18px;
        font-weight: 700;
        width: 100%;
    }
    section[data-testid="stSidebar"] {
        background: #080d14;
        border-right: 1px solid rgba(148, 163, 184, 0.14);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Session state for recent runs
if "history" not in st.session_state:
    st.session_state.history = []

# Top bar
st.markdown(
    """
    <div class="topbar">
        <div class="brand">
            <span class="brand-dot"></span>
            <span>CREASESCOPE STUDIO</span>
        </div>
        <div style="font-size:12px;color:#94a3b8;">
            MediaPipe PoseLandmarker • Biomechanics Telemetry
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Hero Banner
st.markdown(
    """
    <div class="hero-banner">
        <span class="pill pill-emerald">BROADCAST TELEMETRY</span>
        <h1 style="font-size:38px;font-weight:800;margin:12px 0 6px 0;line-height:1.15;">
            AI Cricket Batting Stance Analyzer
        </h1>
        <p style="color:#cbd5e1;font-size:15px;max-width:760px;margin:0;">
            Frame-by-frame pose tracking comparing your <strong style="color:#fca5a5;">actual batting stance (RED)</strong>
            against <strong style="color:#6ee7b7;">ideal biomechanical alignment (GREEN)</strong>, complete with
            deviation analytics and coach-ready PDF reports.
        </p>
        <div class="pill-row">
            <span class="pill pill-red">● RED: Actual Stance</span>
            <span class="pill pill-emerald">● GREEN: Standard Reference</span>
            <span class="pill pill-sky">⚡ Instant PDF Export</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar Presets & Controls
with st.sidebar:
    st.markdown("### 🎛️ Coaching Controls")
    preset = st.selectbox(
        "Batting Format Preset",
        ["Test Match (Balanced)", "T20 Powerplay (Slightly Wider)", "Custom"],
    )
    if preset == "Test Match (Balanced)":
        default_ratio, default_sample = 1.35, 2
    elif preset == "T20 Powerplay (Slightly Wider)":
        default_ratio, default_sample = 1.48, 2
    else:
        default_ratio, default_sample = 1.35, 2

    config_path = st.text_input("Standards YAML", value="config/stance_standards.yaml")
    sample_every = st.slider(
        "Frame Sampling (every Nth)",
        min_value=1,
        max_value=6,
        value=default_sample,
        disabled=(preset != "Custom"),
    )
    target_ratio = st.slider(
        "Target Ankle-Width Ratio",
        min_value=1.0,
        max_value=1.85,
        value=default_ratio,
        step=0.05,
        disabled=(preset != "Custom"),
    )
    coach_note = st.text_area(
        "Coach / Self Note (added to PDF)",
        placeholder="e.g., Focus on keeping front shoulder quieter against seamers.",
        height=85,
    )

    st.divider()
    st.markdown("### 📜 Recent Sessions")
    if st.session_state.history:
        for item in reversed(st.session_state.history[-5:]):
            st.caption(f"• **{item['name']}** — {item['acc']}% ({item['time']})")
    else:
        st.caption("No sessions analyzed yet.")


def create_video_writer(out_path: Path, fps: float, size: tuple[int, int]):
    for codec in ("avc1", "H264", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, size)
        if writer.isOpened():
            return writer
    return cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)


# Main Workspace
left_col, right_col = st.columns([1.45, 1], gap="large")

with left_col:
    st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
    st.markdown("### 1. Upload Batting Clip")
    uploaded_file = st.file_uploader(
        "Choose MP4, AVI, or MOV",
        type=["mp4", "avi", "mov"],
        label_visibility="collapsed",
    )
    if uploaded_file is not None:
        st.video(uploaded_file)
    else:
        st.info("Upload a clear side-on or front-on batting video where head-to-ankles are visible.")
    st.markdown("</div>", unsafe_allow_html=True)

with right_col:
    st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
    st.markdown("### 2. Run Telemetry")
    if uploaded_file is not None:
        size_mb = uploaded_file.size / (1024 * 1024)
        st.markdown(f"**Clip:** `{uploaded_file.name}`")
        st.markdown(f"**Size:** `{size_mb:.2f} MB`")
        st.markdown(f"**Preset:** `{preset}`")
        st.markdown(f"**Target Ratio:** `{target_ratio:.2f}`")
        st.markdown("")
        run_btn = st.button("🚀 Analyze Batting Stance", type="primary")
    else:
        st.markdown("Waiting for video upload to enable analysis.")
        run_btn = False
    st.markdown("</div>", unsafe_allow_html=True)

if uploaded_file is not None and run_btn:
    progress = st.progress(0, text="Preparing video pipeline...")
    status_txt = st.empty()

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        input_video = tmp_path / uploaded_file.name
        input_video.write_bytes(uploaded_file.getbuffer())

        out_dir = Path("outputs")
        keyframes_dir = out_dir / "keyframe_comparisons"
        keyframes_dir.mkdir(parents=True, exist_ok=True)
        for old_kf in keyframes_dir.glob("*.png"):
            old_kf.unlink(missing_ok=True)

        standards = load_standards(config_path)
        standards.setdefault("ankle_width_ratio", {})["target"] = target_ratio

        cap_tmp = cv2.VideoCapture(str(input_video))
        total_frames = int(cap_tmp.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        est_steps = max(total_frames // max(1, sample_every), 1)
        cap_tmp.release()

        pose = PoseExtractor()
        writer = None
        out_video_path = out_dir / "annotated_video.mp4"

        analyzed_frames = 0
        clean_frames = 0
        deviation_counts = Counter()
        keyframe_paths = []
        updates_log = [
            f"Preset: {preset} (target ankle ratio: {target_ratio})",
            f"Frame sampling: every {sample_every} frame(s)",
        ]
        if coach_note.strip():
            updates_log.append(f"Coach note: {coach_note.strip()}")

        try:
            for step_i, (frame_idx, ts, frame) in enumerate(
                extract_frames(str(input_video), sample_every_n=sample_every), start=1
            ):
                pct = min(int((step_i / est_steps) * 88), 88)
                progress.progress(pct, text=f"Tracking pose • Frame {frame_idx} ({ts:.1f}s)")

                h, w = frame.shape[:2]
                if writer is None:
                    writer = create_video_writer(out_video_path, 15.0, (w, h))

                actual_kp = pose.extract(frame)
                if actual_kp is None:
                    writer.write(frame)
                    continue

                analyzed_frames += 1
                features = compute_stance_features(actual_kp)
                deviations = evaluate_deviations(features, standards)
                if not deviations:
                    clean_frames += 1
                else:
                    deviation_counts.update(deviations)

                standard_kp = build_standard_keypoints(actual_kp, target_ankle_ratio=target_ratio)
                annotated = draw_dual_stance_overlay(frame, actual_kp, standard_kp, deviations)
                writer.write(annotated)

                if len(keyframe_paths) < 4 and (frame_idx == 0 or deviations):
                    kf_path = keyframes_dir / f"frame_{frame_idx:04d}_{ts:.2f}s.png"
                    cv2.imwrite(str(kf_path), annotated)
                    keyframe_paths.append(str(kf_path))
        finally:
            pose.close()
            if writer is not None:
                writer.release()

        progress.progress(95, text="Compiling PDF coaching report...")
        accuracy_pct = round((clean_frames / analyzed_frames) * 100, 1) if analyzed_frames else 0.0
        top_issue = deviation_counts.most_common(1)[0][0] if deviation_counts else "None"

        summary_stats = {
            "Video": uploaded_file.name,
            "Preset": preset,
            "Analyzed Frames": analyzed_frames,
            "Stance Accuracy (%)": accuracy_pct,
            "Top Deviations": dict(deviation_counts.most_common(5)) or "None",
        }

        pdf_path = generate_stance_summary_pdf(
            output_pdf_path=str(out_dir / "stance_summary_report.pdf"),
            session_title=Path(uploaded_file.name).stem,
            summary_stats=summary_stats,
            updates_log=updates_log,
            keyframe_images=keyframe_paths,
        )
        progress.progress(100, text="Done!")
        status_txt.empty()

    st.session_state.history.append(
        {
            "name": uploaded_file.name,
            "acc": accuracy_pct,
            "time": datetime.now().strftime("%H:%M"),
        }
    )

    # KPI Row
    st.markdown("### 📊 Telemetry Overview")
    k1, k2, k3, k4 = st.columns(4)
    for col, label, val, sub in [
        (k1, "Analyzed Frames", str(analyzed_frames), "Pose-detected frames"),
        (k2, "Stance Accuracy", f"{accuracy_pct}%", "Within tolerance band"),
        (k3, "Clean Frames", str(clean_frames), "Zero deviations"),
        (k4, "Primary Fix", top_issue, "Most frequent alert"),
    ]:
        col.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">{label}</div>
                <div class="kpi-val">{val}</div>
                <div class="kpi-sub">{sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Verdict banner
    if accuracy_pct >= 75:
        st.markdown(
            f"""
            <div class="verdict-box">
                <strong>Coach Verdict — Match-Ready Base:</strong> {accuracy_pct}% of analyzed frames stayed aligned with your target stance.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="verdict-box verdict-warn">
                <strong>Coach Verdict — Needs Drill Work:</strong> Accuracy is {accuracy_pct}%. Focus on <em>{top_issue}</em> in your next net session.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Tabs
    t_frames, t_analytics, t_exports = st.tabs(
        ["🎞️ Keyframe Inspector", "📈 Deviation Analytics", "📦 Exports & Video"]
    )

    with t_frames:
        if keyframe_paths:
            grid = st.columns(2, gap="medium")
            for idx, kf in enumerate(keyframe_paths):
                with grid[idx % 2]:
                    st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
                    st.image(kf, caption=Path(kf).name, use_container_width=True)
                    st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.info("No keyframes were saved.")

    with t_analytics:
        if deviation_counts:
            try:
                import pandas as pd

                df = pd.DataFrame(
                    [{"Deviation": k, "Frames": v} for k, v in deviation_counts.most_common()]
                ).set_index("Deviation")
                st.bar_chart(df, height=280)
            except Exception:
                for k, v in deviation_counts.most_common():
                    st.write(f"- **{k}**: {v} frames")
        else:
            st.success("Zero stance deviations detected across all analyzed frames.")

    with t_exports:
        e1, e2 = st.columns(2, gap="large")
        with e1:
            with open(pdf_path, "rb") as f:
                st.download_button(
                    label="📄 Download PDF Coaching Report",
                    data=f.read(),
                    file_name="stance_summary_report.pdf",
                    mime="application/pdf",
                )
        with e2:
            with open(out_video_path, "rb") as f:
                st.download_button(
                    label="🎬 Download Annotated Video (.mp4)",
                    data=f.read(),
                    file_name="annotated_video.mp4",
                    mime="video/mp4",
                )