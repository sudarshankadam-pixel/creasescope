import asyncio
import json
import queue
import shutil
import threading
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.angles import compute_batting_angles
from app.phases import detect_shot_phases
from app.pose import extract_pose
from app.render import render_annotated_video
from app.report import generate_shot_report

BASE_DIR = Path(__file__).resolve().parent
UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUTS_DIR = BASE_DIR / "outputs"
FRONTEND_DIR = BASE_DIR / "frontend"

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
FRONTEND_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Cricket Shot Analyzer API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")


def _sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _run_pipeline_stream(input_path: Path, hand: str, out_video_path: Path, out_report_path: Path, q: queue.Queue):
    try:
        q.put(_sse("progress", {"stage": "pose", "percent": 15, "message": "Extracting pose landmarks from video..."}))
        lm, fps, sz = extract_pose(str(input_path))
        total_frames = int(len(lm))

        q.put(
            _sse(
                "progress",
                {
                    "stage": "angles",
                    "percent": 45,
                    "message": f"Pose extracted ({total_frames} frames @ {round(float(fps), 1)} fps). Computing kinematics...",
                },
            )
        )
        ang = compute_batting_angles(lm, handedness=hand)

        q.put(_sse("progress", {"stage": "phases", "percent": 65, "message": "Detecting shot phases & impact windows..."}))
        ph = detect_shot_phases(lm, ang, fps=fps)

        partial_rep = generate_shot_report(ang, ph, fps=fps)
        for sh in partial_rep.get("shots", []):
            q.put(
                _sse(
                    "shot_detected",
                    {
                        "total_detected_so_far": len(partial_rep["shots"]),
                        "shot": sh,
                    },
                )
            )

        q.put(_sse("progress", {"stage": "render", "percent": 80, "message": "Rendering annotated video & coaching report..."}))
        vid = render_annotated_video(str(input_path), lm, ang, ph, out_path=str(out_video_path))
        rep = generate_shot_report(ang, ph, fps=fps)
        rep["video_info"] = {
            "input_video": str(input_path.relative_to(BASE_DIR)),
            "output_video": "/outputs/annotated_shot.mp4",
            "frames": total_frames,
            "fps": round(float(fps), 2),
            "resolution": {"width": int(sz[0]), "height": int(sz[1])},
            "handedness": hand,
        }
        out_report_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")

        q.put(
            _sse(
                "complete",
                {
                    "percent": 100,
                    "message": "Analysis complete!",
                    "video_url": f"/outputs/annotated_shot.mp4?t={total_frames}",
                    "report": rep,
                },
            )
        )
    except Exception as exc:
        q.put(_sse("error", {"message": f"Pipeline failed: {exc}"}))
    finally:
        q.put(None)


@app.get("/")
def serve_ui():
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="frontend/index.html not found")
    return FileResponse(str(index_file))


@app.post("/analyze-stream")
async def analyze_video_stream(
    file: UploadFile = File(...),
    handedness: str = Form("right"),
):
    hand = "left" if handedness.lower().startswith("l") else "right"
    suffix = Path(file.filename or "input.mp4").suffix or ".mp4"
    input_path = UPLOADS_DIR / f"web_upload{suffix}"
    out_video_path = OUTPUTS_DIR / "annotated_shot.mp4"
    out_report_path = OUTPUTS_DIR / "shot_report.json"

    with input_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    q: queue.Queue = queue.Queue()
    worker = threading.Thread(
        target=_run_pipeline_stream,
        args=(input_path, hand, out_video_path, out_report_path, q),
        daemon=True,
    )
    worker.start()

    async def event_generator():
        while True:
            item = await asyncio.to_thread(q.get)
            if item is None:
                break
            yield item

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/analyze")
async def analyze_video(
    file: UploadFile = File(...),
    handedness: str = Form("right"),
):
    hand = "left" if handedness.lower().startswith("l") else "right"
    suffix = Path(file.filename or "input.mp4").suffix or ".mp4"
    input_path = UPLOADS_DIR / f"web_upload{suffix}"
    out_video_path = OUTPUTS_DIR / "annotated_shot.mp4"
    out_report_path = OUTPUTS_DIR / "shot_report.json"

    with input_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        lm, fps, sz = extract_pose(str(input_path))
        ang = compute_batting_angles(lm, handedness=hand)
        ph = detect_shot_phases(lm, ang, fps=fps)
        render_annotated_video(str(input_path), lm, ang, ph, out_path=str(out_video_path))
        rep = generate_shot_report(ang, ph, fps=fps)
        rep["video_info"] = {
            "input_video": str(input_path.relative_to(BASE_DIR)),
            "output_video": "/outputs/annotated_shot.mp4",
            "frames": int(len(lm)),
            "fps": round(float(fps), 2),
            "resolution": {"width": int(sz[0]), "height": int(sz[1])},
            "handedness": hand,
        }
        out_report_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Pipeline failed: {exc}")

    return {
        "video_url": f"/outputs/annotated_shot.mp4?t={rep['video_info']['frames']}",
        "report": rep,
    }