"""Generate fresh original artifacts. Requires LibreOffice and Tesseract language data."""

from pathlib import Path
import io, json, subprocess, tempfile
from PIL import Image, ImageDraw, ImageFont
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from docx import Document
from logicfoundry.packs import equipment, lending

ROOT = Path(__file__).resolve().parents[1] / "fixtures"


def main():
    ROOT.mkdir(exist_ok=True)
    m = equipment()
    (ROOT / "intake-policy.md").write_text(
        "\n".join(b["text"] for b in m["blocks"]) + "\n"
    )
    (ROOT / "intake-amended.md").write_text(
        (ROOT / "intake-policy.md").read_text().replace("45", "40")
    )
    (ROOT / "intake-evaluation.json").write_text(json.dumps(m["examples"], indent=2))
    (ROOT / "loan-model.json").write_text(json.dumps(lending(), indent=2))
    (ROOT / "service-desk.txt").write_text(
        "For dispatch, if priority is at most 3, return ordinary.\nFor dispatch, if priority is above 3, return expedited.\nService desk means the equipment support team.\n"
    )
    (ROOT / "unresolved.txt").write_text(
        "Except as described in Appendix B, apply the ordinary window.\n"
    )
    doc = Document()
    doc.add_heading("Desk procedure", 0)
    doc.add_paragraph("Dispatch requires an asset ID and a ticket number.")
    table = doc.add_table(rows=2, cols=2)
    for row, values in zip(
        table.rows, [["Category", "Deadline"], ["Standard", "30 days (1)"]]
    ):
        for cell, value in zip(row.cells, values):
            cell.text = value
    doc.add_paragraph("(1) An approved extension applies during a verified outage.")
    doc.save(ROOT / "desk-procedure.docx")
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [
                "soffice",
                "-env:UserInstallation=" + Path(tmp).as_uri(),
                "--headless",
                "--convert-to",
                "doc:MS Word 97",
                "--outdir",
                str(ROOT),
                str(ROOT / "desk-procedure.docx"),
            ],
            check=True,
            timeout=90,
            capture_output=True,
        )
    pdf = canvas.Canvas(str(ROOT / "handbook.pdf"))
    pdf.drawString(70, 750, "Normal queue means the standard intake queue.")
    pdf.save()
    img = Image.new("RGB", (1000, 260), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 32)
    except OSError:
        font = ImageFont.load_default(size=32)
    draw.text(
        (24, 65),
        "Maintenance window means scheduled downtime.",
        fill="black",
        font=font,
    )
    pdf = canvas.Canvas(str(ROOT / "scanned-glossary.pdf"), pagesize=(600, 156))
    pdf.drawImage(ImageReader(img), 0, 0, width=600, height=156)
    pdf.save()


if __name__ == "__main__":
    main()
