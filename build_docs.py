"""提交文档 → PDF 构建器。

为什么走 HTML + Edge 无头打印，而不是 python-docx 再转 PDF：
  本机没有 Word 打印机驱动，docx→PDF 这一步走不通；Edge 是系统自带的，
  `--print-to-pdf` 直接产出带页边距、页码的 A4 PDF，排版由 CSS 完全控制。

用法：
  python build_docs.py            # 构建 01-提交材料 下全部
  python build_docs.py 3-AI技术方案  # 只构建某一份
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "05-内部文档" / "提交源稿"
OUT = ROOT / "01-提交材料"
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

# 目录名 → 源文件名（提交要求 3 的七项，顺序即评审阅读顺序）
DOCS = [
    ("1-项目名称与简介", "01-项目名称与简介.md"),
    ("2-团队介绍", "02-团队介绍.md"),
    ("3-AI技术方案", "03-AI技术方案.md"),
    ("4-OPC轻资产运营模式", "04-OPC轻资产运营模式.md"),
    ("5-市场前景", "05-市场前景.md"),
    ("6-落地计划", "06-落地计划.md"),
    ("7-知识产权及数据合规", "07-知识产权及数据合规.md"),
]

CSS = """
@page { size: A4; margin: 20mm 18mm 18mm 18mm; }
* { box-sizing: border-box; }
body {
  font-family: "Microsoft YaHei", "Segoe UI", sans-serif;
  font-size: 10.5pt; line-height: 1.68; color: #1a1a1a;
  margin: 0; -webkit-print-color-adjust: exact; print-color-adjust: exact;
}
h1 {
  font-size: 19pt; font-weight: 700; color: #0f2a4a;
  margin: 0 0 4pt; padding-bottom: 10pt;
  border-bottom: 2.5pt solid #1d4ed8; letter-spacing: .5pt;
}
h1 + p { color: #5b6b7f; font-size: 9.5pt; margin: 0 0 18pt; }
h2 {
  font-size: 13pt; font-weight: 700; color: #0f2a4a;
  margin: 22pt 0 9pt; padding-left: 9pt;
  border-left: 3pt solid #1d4ed8; line-height: 1.35;
  break-after: avoid;
}
h3 {
  font-size: 11pt; font-weight: 700; color: #1d4ed8;
  margin: 15pt 0 6pt; break-after: avoid;
}
h4 { font-size: 10.5pt; font-weight: 700; margin: 11pt 0 4pt; break-after: avoid; }
p { margin: 0 0 8pt; text-align: justify; }
strong { color: #0b2545; font-weight: 700; }
ul, ol { margin: 0 0 9pt; padding-left: 20pt; }
li { margin-bottom: 3.5pt; }
li > ul, li > ol { margin-top: 3.5pt; }
code {
  font-family: Consolas, "Courier New", monospace; font-size: 9pt;
  background: #eef2f7; color: #123; padding: 1pt 3.5pt; border-radius: 2pt;
}
pre {
  background: #f5f7fa; color: #16202e; padding: 9pt 12pt;
  border: .5pt solid #d7dee8; border-left: 2.5pt solid #1d4ed8; border-radius: 2pt;
  font-family: Consolas, monospace; font-size: 8.6pt; line-height: 1.55;
  overflow-wrap: break-word; white-space: pre-wrap; break-inside: avoid;
  margin: 8pt 0 11pt;
}
pre code { background: none; color: inherit; padding: 0; font-size: inherit; }
table {
  width: 100%; border-collapse: collapse; margin: 8pt 0 12pt;
  font-size: 9.3pt; break-inside: auto;
}
thead { display: table-header-group; }
tr { break-inside: avoid; }
th {
  background: #0f2a4a; color: #fff; font-weight: 700;
  padding: 6pt 8pt; text-align: left; border: .5pt solid #0f2a4a;
}
td { padding: 5pt 8pt; border: .5pt solid #cbd5e1; vertical-align: top; }
tbody tr:nth-child(even) { background: #f6f8fb; }
blockquote {
  margin: 9pt 0; padding: 8pt 12pt; background: #f0f5ff;
  border-left: 3.5pt solid #1d4ed8; color: #1e293b; break-inside: avoid;
}
blockquote p { margin: 0 0 4pt; }
blockquote p:last-child { margin: 0; }
hr { border: none; border-top: .75pt solid #d7dee8; margin: 16pt 0; }
.tag {
  display: inline-block; background: #1d4ed8; color: #fff;
  font-size: 8.5pt; padding: 1.5pt 7pt; border-radius: 9pt; margin-right: 5pt;
}
"""

HTML = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>{title}</title><style>{css}</style></head>
<body>{body}</body></html>
"""


def build(src: Path, dst: Path) -> bool:
    text = src.read_text(encoding="utf-8")
    # 第一个 H1 作标题
    m = re.search(r"^#\s+(.+)$", text, re.M)
    title = m.group(1).strip() if m else src.stem

    body = markdown.markdown(
        text, extensions=["tables", "fenced_code", "sane_lists"]
    )
    html = HTML.format(title=title, css=CSS, body=body)

    with tempfile.NamedTemporaryFile(
        "w", suffix=".html", delete=False, encoding="utf-8"
    ) as f:
        f.write(html)
        tmp = Path(f.name)

    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(
            [
                str(EDGE),
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--no-pdf-header-footer",
                f"--print-to-pdf={dst}",
                tmp.as_uri(),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            encoding="utf-8",
            errors="replace",
        )
        ok = dst.exists() and dst.stat().st_size > 3000
        if not ok:
            print(f"  × {src.name} 失败：{r.stderr[:160]}")
        return ok
    finally:
        tmp.unlink(missing_ok=True)


def main() -> int:
    only = sys.argv[1] if len(sys.argv) > 1 else None
    built = 0
    for folder, name in DOCS:
        if only and only not in folder:
            continue
        src = SRC / name
        if not src.exists():
            print(f"  - {name}：源稿还没有")
            continue
        dst = OUT / folder / f"{name[:-3]}.pdf"
        if build(src, dst):
            built += 1
            print(f"  ✓ {folder}/{dst.name}  {dst.stat().st_size / 1024:.0f} KB")
    print(f"\n  共生成 {built} 份 PDF → {OUT}")
    return 0 if built else 1


if __name__ == "__main__":
    raise SystemExit(main())
