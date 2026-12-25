"""Render the report (``report/part*.md``, concatenated in order) to ``report.pdf``.

Markdown -> HTML -> PDF via headless Edge/Chrome.

Usage: ``python report/build_report.py``. Needs ``pip install markdown`` and Edge or Chrome.
"""
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CSS = """
@page { size: A4; margin: 18mm 17mm 18mm 17mm; }
body { font-family: 'Times New Roman', Georgia, serif; font-size: 10.5pt; line-height: 1.38; color: #111; }
h1 { font-size: 17pt; text-align: center; margin: 0 0 4px; }
.authors { text-align: center; font-size: 10.5pt; margin-bottom: 14px; }
h2 { font-size: 12.5pt; margin: 16px 0 6px; border-bottom: 1px solid #bbb; padding-bottom: 2px; }
h3 { font-size: 11pt; margin: 12px 0 4px; }
p { margin: 5px 0; text-align: justify; }
.abstract { margin: 0 28px 10px; font-size: 10pt; }
table { border-collapse: collapse; margin: 8px auto; font-size: 8.6pt; page-break-inside: avoid; }
th, td { border-top: 1px solid #999; border-bottom: 1px solid #999; padding: 2px 6px; text-align: center; }
th { background: #f2f2f2; }
td:first-child, th:first-child { text-align: left; }
img { display: block; margin: 8px auto; max-width: 100%; page-break-inside: avoid; }
figure { margin: 6px 0; page-break-inside: avoid; } figcaption { font-size: 9pt; text-align: center; color: #333; }
code { font-family: Consolas, monospace; font-size: 8.8pt; background: #f5f5f5; padding: 0 2px; }
.ex { font-family: Consolas, monospace; font-size: 8.5pt; }
blockquote { margin: 6px 20px; font-size: 9.5pt; color: #333; }
.refs p { font-size: 9pt; text-align: left; margin: 2px 0; padding-left: 18px; text-indent: -18px; }
.pb { page-break-before: always; }
"""


def find_browser() -> str:
    """Return the path of an installed Edge or Chrome executable for headless PDF printing."""
    for p in [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe"]:
        if Path(p).exists():
            return p
    for name in ("chromium", "google-chrome", "msedge", "chrome"):
        if shutil.which(name):
            return shutil.which(name)
    raise SystemExit("Edge/Chrome not found: open report/report.html in a browser and print to PDF.")


def main() -> None:
    """Concatenate part*.md, convert to HTML and print it to report.pdf with a headless browser."""
    md = "\n\n".join(p.read_text(encoding="utf-8") for p in sorted(HERE.glob("part*.md")))
    (HERE / "report.md").write_text(md, encoding="utf-8")
    body = markdown.markdown(md, extensions=["tables", "md_in_html", "attr_list"])
    html = f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>"
    out_html = HERE / "report.html"
    out_html.write_text(html, encoding="utf-8")
    pdf = ROOT / "report.pdf"
    # Use a short temp path and a separate browser profile: if the browser is already open,
    # the headless call is otherwise handed to that instance and returns before the PDF exists.
    tmp = Path(tempfile.gettempdir()) / "nlp_report.pdf"
    tmp.unlink(missing_ok=True)
    profile = Path(tempfile.gettempdir()) / "nlp_report_browser_profile"
    subprocess.run([find_browser(), "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--user-data-dir={profile}", f"--print-to-pdf={tmp}", out_html.as_uri()],
                   check=True, capture_output=True, timeout=180)
    for _ in range(60):  # wait for the file to be fully written
        if tmp.exists() and tmp.stat().st_size > 0:
            break
        time.sleep(1)
    if not tmp.exists():
        raise SystemExit("PDF rendering failed: open report/report.html in a browser and print to PDF.")
    shutil.copy(tmp, pdf)
    print(f"wrote {pdf}")


if __name__ == "__main__":
    main()
