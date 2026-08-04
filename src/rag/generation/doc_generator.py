"""文档生成服务 — Markdown / DOCX / PDF 多格式输出.

支持中文渲染（PDF 使用 fpdf2 + 中文字体自动检测）。
"""

from __future__ import annotations

import re
import os
from io import BytesIO
from pathlib import Path

from src.utils.logger import logger


def generate_markdown(content: str, title: str = "document") -> bytes:
    """返回 UTF-8 编码的 Markdown 文本."""
    return content.encode("utf-8")


def generate_docx(content: str, title: str = "document") -> bytes:
    """将 Markdown 内容转为 .docx 文件（python-docx）."""
    try:
        from docx import Document
        from docx.shared import Pt, Inches, RGBColor
        from docx.enum.text import WD_ALIGN_PARAGRAPH
    except ImportError:
        raise ImportError("python-docx is required for DOCX generation")

    doc = Document()

    # Set default font
    style = doc.styles["Normal"]
    font = style.font
    font.name = "Calibri"
    font.size = Pt(11)

    # Add title as document heading
    title_para = doc.add_heading(title, level=0)
    title_para.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Parse markdown lines
    lines = content.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]

        # Heading
        heading_match = re.match(r"^(#{1,6})\s+(.+)", line)
        if heading_match:
            level = min(len(heading_match.group(1)), 6)  # cap at 6
            text = heading_match.group(2)
            doc.add_heading(text, level=level)
            i += 1
            continue

        # Unordered list
        list_match = re.match(r"^(\s*)[-*+]\s+(.+)", line)
        if list_match:
            items = []
            indent = len(list_match.group(1))
            while i < len(lines):
                lm = re.match(r"^(\s*)[-*+]\s+(.+)", lines[i])
                if lm and len(lm.group(1)) == indent:
                    items.append(lm.group(2))
                    i += 1
                else:
                    break
            for item in items:
                p = doc.add_paragraph(item, style="List Bullet")
            continue

        # Ordered list
        ordered_match = re.match(r"^(\s*)\d+[.)]\s+(.+)", line)
        if ordered_match:
            items = []
            indent = len(ordered_match.group(1))
            while i < len(lines):
                om = re.match(r"^(\s*)\d+[.)]\s+(.+)", lines[i])
                if om and len(om.group(1)) == indent:
                    items.append(om.group(2))
                    i += 1
                else:
                    break
            for item in items:
                p = doc.add_paragraph(item, style="List Number")
            continue

        # Horizontal rule
        if line.strip() in ("---", "***", "___"):
            doc.add_paragraph("─" * 60)
            i += 1
            continue

        # Code block
        if line.strip().startswith("```"):
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1  # skip closing ```
            if code_lines:
                for cl in code_lines:
                    p = doc.add_paragraph()
                    run = p.add_run(cl)
                    run.font.name = "Consolas"
                    run.font.size = Pt(9)
                    run.font.color.rgb = RGBColor(0x33, 0x33, 0x33)
                doc.add_paragraph()  # spacing
            continue

        # Table row
        if line.strip().startswith("|") and "|" in line.strip()[1:]:
            table_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i].strip())
                i += 1

            # Filter separator lines
            data_lines = [tl for tl in table_lines if not re.match(r"^\|[\s\-:|]+\|$", tl)]

            if data_lines:
                rows = []
                for tl in data_lines:
                    cells = [c.strip() for c in tl.strip("|").split("|")]
                    rows.append(cells)

                if rows:
                    num_cols = max(len(r) for r in rows)
                    table = doc.add_table(rows=len(rows), cols=num_cols)
                    table.style = "Light Grid Accent 1"

                    for ri, row in enumerate(rows):
                        for ci, cell_text in enumerate(row):
                            if ci < num_cols:
                                cell = table.rows[ri].cells[ci]
                                cell.text = cell_text
                                # Bold header row
                                if ri == 0:
                                    for paragraph in cell.paragraphs:
                                        for run in paragraph.runs:
                                            run.bold = True

                    doc.add_paragraph()  # spacing after table
            continue

        # Empty line
        if not line.strip():
            i += 1
            continue

        # Regular paragraph — handle inline formatting
        text = line
        # Bold
        text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
        text = re.sub(r"__(.+?)__", r"\1", text)
        # Italic
        text = re.sub(r"\*(.+?)\*", r"\1", text)
        text = re.sub(r"_(.+?)_", r"\1", text)
        # Inline code
        text = re.sub(r"`(.+?)`", r"\1", text)
        # Links
        text = re.sub(r"\[(.+?)\]\(.+?\)", r"\1", text)

        if text.strip():
            doc.add_paragraph(text)

        i += 1

    buf = BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.getvalue()


# ═══════════════════════════════════════════════════
#  PDF 生成 — fpdf2 + 中文字体
# ═══════════════════════════════════════════════════

_FONT_CANDIDATES = [
    ("msyh", r"C:\Windows\Fonts\msyh.ttc"),
    ("PingFang", "/System/Library/Fonts/PingFang.ttc"),
    ("NotoSansCJK", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    ("NotoSansCJK", "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
    ("NotoSansCJK", "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc"),
    ("NotoSansCJK", "/usr/share/fonts/opentype/NotoSansCJK-Regular.ttc"),
]

_font_cache: tuple[str, str] | None = None


def _get_chinese_font() -> tuple[str, str] | None:
    """检测系统可用的中文字体，返回 (fpdf_family, font_path) 或 None."""
    global _font_cache
    if _font_cache is None:
        for family, path in _FONT_CANDIDATES:
            if os.path.exists(path):
                _font_cache = (family, path)
                break
    return _font_cache


def generate_pdf(content: str, title: str = "document") -> bytes:
    """将 Markdown 内容转为 PDF 文件（fpdf2）."""
    try:
        from fpdf import FPDF
    except ImportError:
        raise ImportError("fpdf2 is required for PDF generation")

    font = _get_chinese_font()
    if font is None:
        raise RuntimeError(
            "未检测到可用的中文字体。请安装以下任一字体：\n"
            "  - Windows: 微软雅黑 (C:\\Windows\\Fonts\\msyh.ttc)\n"
            "  - macOS: 苹方 (/System/Library/Fonts/PingFang.ttc)\n"
            "  - Linux: sudo apt-get install fonts-noto-cjk"
        )

    family, font_path = font

    pdf = FPDF()
    pdf.add_font(family, "", font_path, uni=True)
    pdf.set_auto_page_break(auto=True, margin=15)

    def write_styled_text(lines: list[str]):
        pdf.add_page()

        # Title page heading
        pdf.set_font(family, "", 20)
        pdf.multi_cell(0, 12, title, align="C")
        pdf.ln(8)

        for line in lines:
            stripped = line.strip()

            # Skip empty
            if not stripped:
                pdf.ln(3)
                continue

            # Heading
            heading_match = re.match(r"^(#{1,6})\s+(.+)", line)
            if heading_match:
                level = len(heading_match.group(1))
                sizes = {1: 18, 2: 15, 3: 13, 4: 12, 5: 11, 6: 10}
                pdf.set_font(family, "", sizes.get(level, 12))
                pdf.ln(4)
                pdf.multi_cell(0, sizes.get(level, 12) * 0.6, heading_match.group(2))
                pdf.ln(2)
                pdf.set_font(family, "", 11)
                continue

            # Code block — skip markers, render content in smaller font
            if stripped.startswith("```"):
                continue

            # Horizontal rule
            if stripped in ("---", "***", "___"):
                pdf.ln(2)
                pdf.cell(0, 0, "", border="T")
                pdf.ln(4)
                continue

            # Table
            if stripped.startswith("|"):
                if re.match(r"^\|[\s\-:|]+\|$", stripped):
                    continue  # separator row
                cells = [c.strip() for c in stripped.strip("|").split("|")]
                pdf.set_font(family, "", 9)
                row_text = "  │  ".join(cells)
                pdf.multi_cell(0, 5, row_text)
                pdf.set_font(family, "", 11)
                continue

            # Unordered list
            list_match = re.match(r"^(\s*)[-*+]\s+(.+)", line)
            if list_match:
                indent = len(list_match.group(1)) // 2
                prefix = "    " * indent + "  • "
                text = list_match.group(2)
                _safe_write(pdf, family, prefix + text, 11)
                continue

            # Ordered list
            ordered_match = re.match(r"^(\s*)\d+[.)]\s+(.+)", line)
            if ordered_match:
                indent = len(ordered_match.group(1)) // 2
                prefix = "    " * indent + "  1. "
                text = ordered_match.group(2)
                _safe_write(pdf, family, prefix + text, 11)
                continue

            # Regular text — clean inline markdown
            text = _clean_inline(line)
            _safe_write(pdf, family, text, 11)

    def _clean_inline(text: str) -> str:
        text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
        text = re.sub(r"__(.+?)__", r"\1", text)
        text = re.sub(r"\*(.+?)\*", r"\1", text)
        text = re.sub(r"_(.+?)_", r"\1", text)
        text = re.sub(r"`(.+?)`", r"\1", text)
        text = re.sub(r"\[(.+?)\]\(.+?\)", r"\1", text)
        return text

    def _safe_write(pdf, font_family, text, size):
        pdf.set_font(font_family, "", size)
        try:
            pdf.multi_cell(0, size * 0.55, text)
        except Exception:
            # Fallback: strip non-latin1 chars
            safe = text.encode("latin-1", errors="replace").decode("latin-1")
            pdf.multi_cell(0, size * 0.55, safe)

    write_styled_text(content.split("\n"))

    buf = BytesIO()
    # pdf.output() writes to a file path or buffer
    pdf.output(buf)
    buf.seek(0)
    return buf.getvalue() if hasattr(buf, "getvalue") else buf.read()


# ═══════════════════════════════════════════════════
#  统一入口
# ═══════════════════════════════════════════════════

MEDIA_TYPES = {
    "md": "text/markdown; charset=utf-8",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "pdf": "application/pdf",
}

EXTENSIONS = {
    "md": ".md",
    "docx": ".docx",
    "pdf": ".pdf",
}


def generate_document(format: str, content: str, title: str = "document") -> tuple[bytes, str, str]:
    """统一文档生成入口.

    Args:
        format: "md" | "docx" | "pdf"
        content: Markdown 格式的文档正文
        title: 文档标题（用作文件名）

    Returns:
        (file_bytes, media_type, filename)
    """
    if format not in MEDIA_TYPES:
        raise ValueError(f"Unsupported format '{format}'. Supported: {list(MEDIA_TYPES.keys())}")

    generators = {
        "md": generate_markdown,
        "docx": generate_docx,
        "pdf": generate_pdf,
    }

    file_bytes = generators[format](content, title)
    filename = f"{title}{EXTENSIONS[format]}"
    media_type = MEDIA_TYPES[format]

    logger.info(
        "document_generated",
        format=format,
        title=title,
        size=len(file_bytes),
    )

    return file_bytes, media_type, filename
