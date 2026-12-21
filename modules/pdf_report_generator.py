from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


def generate_stance_summary_pdf(
    output_pdf_path: str,
    session_title: str,
    summary_stats: dict,
    updates_log: list[str],
    keyframe_images: list[str] | None = None,
) -> Path:
    """Generate a PDF summary report containing stance metrics, updates, and key frames."""
    pdf_path = Path(output_pdf_path)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    c = canvas.Canvas(str(pdf_path), pagesize=A4)
    _, height = A4
    y = height - 50

    c.setFont("Helvetica-Bold", 16)
    c.drawString(45, y, "AI Cricket Batting Stance Analyzer Summary Report")
    y -= 24

    c.setFont("Helvetica", 11)
    c.drawString(45, y, f"Session: {session_title}")
    y -= 24

    c.setFont("Helvetica-Bold", 12)
    c.drawString(45, y, "1. Stance Metrics & Error Summary")
    y -= 18

    c.setFont("Helvetica", 10)
    for key, val in summary_stats.items():
        if y < 80:
            c.showPage()
            y = height - 50
            c.setFont("Helvetica", 10)
        c.drawString(55, y, f"- {key}: {val}")
        y -= 16

    y -= 10
    if y < 100:
        c.showPage()
        y = height - 50

    c.setFont("Helvetica-Bold", 12)
    c.drawString(45, y, "2. Recorded Updates & Corrections")
    y -= 18

    c.setFont("Helvetica", 10)
    for entry in updates_log:
        if y < 80:
            c.showPage()
            y = height - 50
            c.setFont("Helvetica", 10)
        c.drawString(55, y, f"* {entry}")
        y -= 16

    for img_path in keyframe_images or []:
        p = Path(img_path)
        if p.exists():
            c.showPage()
            c.setFont("Helvetica-Bold", 12)
            c.drawString(45, height - 45, f"Annotated Frame Comparison: {p.name}")
            c.drawImage(
                str(p),
                45,
                height - 380,
                width=500,
                height=310,
                preserveAspectRatio=True,
            )

    c.save()
    return pdf_path