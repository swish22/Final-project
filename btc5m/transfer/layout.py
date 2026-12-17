"""Four-page US Letter layout. ReportLab standard fonts keep builds portable."""

from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph
from study import OUT

ink = "#132D42"
teal = "#006F69"
muted = "#425B6B"
pale = "#E6F4F1"
line = "#D8E2E6"
pdf = Canvas(str(OUT / "Strategy-transfer.pdf"), pagesize=(612, 792), invariant=1)
pdf.setTitle("Do Bitcoin market-making strategies travel?")
pdf.setAuthor("David Lee, Shane Williams, Kidus Giday")


def box(x, y, w, h, color):
    pdf.setFillColor(HexColor(color))
    pdf.rect(x, y, w, h, fill=1, stroke=0)


def label(x, y, txt, size=10, font="Helvetica", color=ink, right=False):
    pdf.setFillColor(HexColor(color))
    pdf.setFont(font, size)
    (pdf.drawRightString if right else pdf.drawString)(x, y, txt)


def page(n, section, title):
    global y
    label(48, 749, "COS 473   /   MARKET MICROSTRUCTURE", 9, "Helvetica-Bold", teal)
    label(564, 749, section.upper(), 9, "Helvetica-Bold", muted, True)
    box(48, 736, 516, 1, line)
    label(48, 697, title, 24, "Times-Bold")
    assert pdf.stringWidth(title, "Times-Bold", 24) < 518
    box(48, 47, 516, 1, line)
    label(
        48,
        30,
        "LEE   /   WILLIAMS   /   GIDAY                                      DECEMBER 2026",
        8,
        "Helvetica-Bold",
        muted,
    )
    label(564, 30, f"{n}    /    4", 9, "Helvetica-Bold", teal, True)
    y = 680


def text(body, style="body"):
    global y
    font, size, leading, color, space = {
        "body": ("Times-Roman", 11.7, 14.8, ink, 9),
        "lead": ("Times-Roman", 13.5, 17, ink, 12),
        "small": ("Helvetica", 9.4, 12.5, muted, 11),
        "head": ("Helvetica-Bold", 12, 15, teal, 5),
    }[style]
    para = Paragraph(
        body,
        ParagraphStyle(
            "p",
            fontName=font,
            fontSize=size,
            leading=leading,
            textColor=HexColor(color),
        ),
    )
    h = para.wrap(516, 650)[1]
    para.drawOn(pdf, 48, y - h)
    y -= h + space


def table(headers, rows, widths, highlight=(), height=24):
    global y
    assert sum(widths) == 516
    for j, row in enumerate([headers] + rows):
        box(
            48,
            y - height,
            516,
            height,
            ink if j == 0 else ("#F2F6F8" if j % 2 else "#FAFBFC"),
        )
        x = 48
        for k, (cell, w) in enumerate(zip(row, widths)):
            key = (j, k) in highlight
            if key:
                box(x, y - height, w, height, pale)
            font = "Helvetica-Bold" if key or j == 0 else "Helvetica"
            size = 9.3 if j == 0 else 10.3
            assert pdf.stringWidth(cell, font, size) < w - 11, (cell, w)
            label(
                x + 7 if k == 0 else x + w - 7,
                y - height / 2 - 3.5,
                cell,
                size,
                font,
                "#FFFFFF" if j == 0 else (teal if key else ink),
                k != 0,
            )
            x += w
        y -= height
    y -= 9


def end():
    print(pdf.getPageNumber(), round(y))
    assert y >= 45, "page overflow"
    pdf.showPage()


def link(title, url):
    global y
    label(48, y - 9, title, 10, "Helvetica-Bold", teal)
    pdf.linkURL(url, (48, y - 12, 560, y + 3), relative=0)
    y -= 19
