"""Render the derivation with ReportLab from the stored narrative and calculation results."""
import json
import sys
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

HERE = Path(__file__).resolve().parent


def styles(fonts):
    pdfmetrics.registerFont(TTFont("DejaVu", str(fonts / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVuBold", str(fonts / "DejaVuSans-Bold.ttf")))
    base = ParagraphStyle("body", fontName="DejaVu", fontSize=10, leading=14.4,
                          textColor=colors.HexColor("#243541"), spaceAfter=9)
    return {"paragraph": base,
            "title": ParagraphStyle("title", parent=base, fontName="DejaVuBold", fontSize=18, leading=24, spaceAfter=14),
            "subtitle": ParagraphStyle("subtitle", parent=base, fontSize=9, leading=13, textColor=colors.HexColor("#58717E")),
            "equation": ParagraphStyle("equation", parent=base, fontSize=10.5, leading=16, leftIndent=10,
                                       backColor=colors.HexColor("#EDF3F6"), borderPadding=7, spaceBefore=5, spaceAfter=14),
            "source": ParagraphStyle("source", parent=base, fontSize=8, leading=11, textColor=colors.HexColor("#58717E"))}


def paragraph(block, style_map):
    text = escape(block["text"]).replace("—", "-").replace("–", "-").replace("\n", "<br/>")
    if block.get("url"):
        text = f'<link href="{escape(block["url"])}" color="#176A82">{text}</link>'
    return Paragraph(text, style_map[block["kind"]])


def page_flowables(page, style_map):
    flow = [Paragraph(escape(page["title"]), style_map["title"])]
    if page.get("subtitle"):
        flow.append(Paragraph(escape(page["subtitle"]), style_map["subtitle"]))
    flow.append(Spacer(1, 5))
    flow.extend(paragraph(block, style_map) for block in page["blocks"])
    return flow


def footer(canvas, document):
    canvas.saveState()
    canvas.setFont("DejaVu", 8)
    canvas.setFillColor(colors.HexColor("#58717E"))
    canvas.drawString(48, 28, "TestQuantum | Проверка уравнения поля | 14.09.2026")
    canvas.drawRightString(A4[0] - 48, 28, str(document.page))
    canvas.restoreState()


def numeric_page(results):
    parameters, response = results["parameters"], results["external_response"]
    curl = results["curl_example"]["curl_boosted"][2]
    rows = results["circulation_convergence"]
    table = "\n".join(f"Сторона {row['square_width']:.3f}: циркуляция / площадь = {row['circulation_per_area']:.9f}" for row in rows)
    return {"title": "Численные и символьные проверки", "blocks": [
        {"kind": "paragraph", "text": "Вычисления воспроизводятся field_equation_check/run.py. Тождества и пределы проверены символьными вычислениями; циркуляция вычислена отдельным интегралом по четырём сторонам квадрата."},
        {"kind": "equation", "text": "2π dT/da - μ = 0\nF′(X) - μ(√X) = 0\nlim F(X)/X^(3/2) = 2/3 при X → 0; lim F(X)/X = 1 при X → ∞"},
        {"kind": "paragraph", "text": f"Текущая подгонка SPARC: a₀ = {parameters['a0_m_s2']:.7g} м/с². При gₑ = {parameters['g_external_m_s2']:.3g} м/с² получены следующие коэффициенты линеаризованного AQUAL:"},
        {"kind": "equation", "text": f"gₑ/a₀ = {response['eta_physical']:.6f}; μₑ = {response['mu_e']:.6f}; Lₑ = {response['L_e']:.6f}\nОтношение продольного и поперечного коэффициентов: {response['parallel_to_transverse_operator_ratio']:.6f}"},
        {"kind": "paragraph", "text": "Это режим слабого внутреннего поля относительно внешнего. Эти коэффициенты не являются солнечным Q₂ и неприменимы непосредственно к орбите Сатурна."},
        {"kind": "paragraph", "text": "Контрпример: ньютоновский потенциал ΦN = -1/r - y, единицы a₀ = GM = 1. Для алгебраического поля g = ν(|gN|)gN в точке (1, 0, 0) получаем ненулевой ротор. Квадрат лежит в плоскости xy, обход против часовой стрелки."},
        {"kind": "equation", "text": f"(∇ × g)z = {curl:.9f}\n{table}"},
        {"kind": "paragraph", "text": "Сходимость циркуляции на единицу площади к ротору подтверждает: такой алгебраический перенос сферической формулы не задаёт потенциальное поле в общей геометрии."}]}


def render(fonts):
    content = json.loads((HERE / "report_content.json").read_text(encoding="utf-8"))
    results = json.loads((HERE / "results/results.json").read_text(encoding="utf-8"))
    pages = content["pages"] + [numeric_page(results)]
    style_map, story = styles(fonts), []
    for index, page in enumerate(pages):
        if index:
            story.append(PageBreak())
        story.extend(page_flowables(page, style_map))
    output = HERE / "output/pdf"
    output.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(str(output / "field_equation_derivation.pdf"), pagesize=A4,
                                 leftMargin=48, rightMargin=48, topMargin=44, bottomMargin=50,
                                 title="От полной T-формы к уравнению поля", author="TestQuantum")
    document.build(story, onFirstPage=footer, onLaterPages=footer)
    print(output / "field_equation_derivation.pdf")


if __name__ == "__main__":
    render(Path(sys.argv[1]))
