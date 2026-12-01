import io
from textwrap import wrap
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


def _draw_wrapped_lines(pdf, text, x, y, max_chars=82, line_height=14, font="Helvetica", size=9.5, color=colors.HexColor("#1e293b")):
    pdf.setFont(font, size)
    pdf.setFillColor(color)
    for line in wrap(str(text), width=max_chars) or [""]:
        if y < 60:
            pdf.showPage()
            y = A4[1] - 55
            pdf.setFont(font, size)
            pdf.setFillColor(color)
        pdf.drawString(x, y, line)
        y -= line_height
    return y


def _score_color(score):
    if score >= 80:
        return colors.HexColor("#10b981")
    if score >= 65:
        return colors.HexColor("#0ea5e9")
    if score >= 50:
        return colors.HexColor("#f59e0b")
    return colors.HexColor("#ef4444")


def generate_report_buffer(report: dict) -> io.BytesIO:
    """Generates a styled executive PDF audit report in memory and returns a BytesIO buffer."""
    buffer = io.BytesIO()
    width, height = A4
    pdf = canvas.Canvas(buffer, pagesize=A4)
    pdf.setTitle(f"ATS Audit - {report.get('name', 'Resume')}")

    # --- Top Dark Header Banner ---
    pdf.setFillColor(colors.HexColor("#0f172a"))
    pdf.rect(0, height - 92, width, 92, fill=1, stroke=0)

    pdf.setFillColor(colors.HexColor("#38bdf8"))
    pdf.setFont("Helvetica-Bold", 9)
    pdf.drawString(42, height - 30, "HYBRID ML + NLP RESUME INTELLIGENCE REPORT")

    pdf.setFillColor(colors.white)
    pdf.setFont("Helvetica-Bold", 19)
    pdf.drawString(42, height - 54, "Executive ATS & Skill Gap Audit")

    pdf.setFillColor(colors.HexColor("#94a3b8"))
    pdf.setFont("Helvetica", 9.5)
    pdf.drawString(42, height - 74, f"Candidate File: {report.get('name', 'Resume.pdf')}")

    # --- Score Pill in Header ---
    score = int(report.get("score", 0))
    badge_color = _score_color(score)
    pdf.setFillColor(badge_color)
    pdf.roundRect(width - 135, height - 74, 93, 46, 8, fill=1, stroke=0)
    pdf.setFillColor(colors.white)
    pdf.setFont("Helvetica-Bold", 20)
    pdf.drawCentredString(width - 88.5, height - 50, f"{score}/100")
    pdf.setFont("Helvetica-Bold", 8)
    pdf.drawCentredString(width - 88.5, height - 65, str(report.get("ats", "")).upper())

    y = height - 122

    # --- Key Summary Cards Row ---
    cards = [
        ("ML PREDICTED ROLE", report.get("predicted_role", "N/A")),
        ("ML CONFIDENCE", f"{report.get('confidence', 0)}% ({report.get('confidence_status', '')})"),
        ("JD / STACK MATCH", f"{report.get('match_percentage', 0)}%"),
    ]
    card_w = (width - 84 - 20) / 3
    for idx, (label, val) in enumerate(cards):
        cx = 42 + idx * (card_w + 10)
        pdf.setFillColor(colors.HexColor("#f8fafc"))
        pdf.setStrokeColor(colors.HexColor("#e2e8f0"))
        pdf.roundRect(cx, y - 42, card_w, 46, 6, fill=1, stroke=1)
        pdf.setFillColor(colors.HexColor("#64748b"))
        pdf.setFont("Helvetica-Bold", 7.5)
        pdf.drawString(cx + 10, y - 12, label)
        pdf.setFillColor(colors.HexColor("#0f172a"))
        pdf.setFont("Helvetica-Bold", 10.5)
        pdf.drawString(cx + 10, y - 30, str(val)[:26])

    y -= 68

    # --- Score Breakdown Bars ---
    pdf.setFillColor(colors.HexColor("#0f172a"))
    pdf.setFont("Helvetica-Bold", 11.5)
    pdf.drawString(42, y, "Explainable Score Breakdown")
    y -= 18

    breakdown = report.get("score_breakdown", {})
    bar_max_w = width - 245
    for metric, val in breakdown.items():
        val_int = max(0, min(100, int(val)))
        pdf.setFont("Helvetica", 9.5)
        pdf.setFillColor(colors.HexColor("#334155"))
        pdf.drawString(42, y, str(metric))

        # Track
        pdf.setFillColor(colors.HexColor("#e2e8f0"))
        pdf.roundRect(175, y - 2, bar_max_w, 9, 4, fill=1, stroke=0)
        # Fill
        pdf.setFillColor(_score_color(val_int))
        pdf.roundRect(175, y - 2, max(6, bar_max_w * (val_int / 100.0)), 9, 4, fill=1, stroke=0)

        pdf.setFont("Helvetica-Bold", 9)
        pdf.setFillColor(colors.HexColor("#0f172a"))
        pdf.drawRightString(width - 42, y, f"{val_int}%")
        y -= 18

    y -= 10

    # --- XAI Top Driving Keywords ---
    xai_kw = report.get("xai_keywords", [])
    if xai_kw:
        pdf.setFont("Helvetica-Bold", 11.5)
        pdf.setFillColor(colors.HexColor("#0f172a"))
        pdf.drawString(42, y, "ML Feature Attribution (Top Keywords Driving Role Prediction)")
        y -= 16
        kw_str = "  |  ".join(f"{k['term']} ({k['weight']}%)" for k in xai_kw[:6])
        y = _draw_wrapped_lines(pdf, kw_str, 42, y, max_chars=88, color=colors.HexColor("#0369a1"), font="Helvetica-Bold", size=9)
        y -= 10

    # --- Detected Skills ---
    found_skills = report.get("found_skills", [])
    pdf.setFont("Helvetica-Bold", 11.5)
    pdf.setFillColor(colors.HexColor("#0f172a"))
    pdf.drawString(42, y, f"Detected Technical Skills ({len(found_skills)})")
    y -= 16
    skills_str = ", ".join(found_skills) if found_skills else "No recognized technical keywords detected."
    y = _draw_wrapped_lines(pdf, skills_str, 42, y, max_chars=88, color=colors.HexColor("#065f46"))
    y -= 10

    # --- Missing / Gap Skills ---
    missing_skills = report.get("missing_skills", [])
    pdf.setFont("Helvetica-Bold", 11.5)
    pdf.setFillColor(colors.HexColor("#0f172a"))
    pdf.drawString(42, y, f"Skill Gaps & Recommended Additions ({len(missing_skills)})")
    y -= 16
    missing_str = ", ".join(missing_skills) if missing_skills else "Strong coverage across target requirements."
    y = _draw_wrapped_lines(pdf, missing_str, 42, y, max_chars=88, color=colors.HexColor("#991b1b"))
    y -= 12

    # --- Actionable Recommendations ---
    pdf.setFont("Helvetica-Bold", 11.5)
    pdf.setFillColor(colors.HexColor("#0f172a"))
    pdf.drawString(42, y, "Priority Action Plan")
    y -= 16
    for idx, suggestion in enumerate(report.get("suggestions", []), start=1):
        y = _draw_wrapped_lines(pdf, f"{idx}. {suggestion}", 48, y, max_chars=84)
        y -= 4

    # --- Footer ---
    pdf.setFont("Helvetica", 8)
    pdf.setFillColor(colors.HexColor("#94a3b8"))
    pdf.drawString(42, 28, "Generated by AI Resume Analyzer (Hybrid ML + Deterministic ATS Forensics)")

    pdf.save()
    buffer.seek(0)
    return buffer