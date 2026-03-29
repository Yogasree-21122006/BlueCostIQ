"""
PDF Report Generator for construction estimates.
"""
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, HRFlowable
from reportlab.lib.units import cm
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from datetime import datetime
import io


def generate_pdf_report(report_data: dict) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4,
                            rightMargin=2*cm, leftMargin=2*cm,
                            topMargin=2*cm, bottomMargin=2*cm)

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle('Title', parent=styles['Title'],
                                  fontSize=20, textColor=colors.HexColor('#1a1a2e'),
                                  spaceAfter=6, alignment=TA_CENTER)
    sub_style   = ParagraphStyle('Sub', parent=styles['Normal'],
                                  fontSize=10, textColor=colors.HexColor('#666666'),
                                  alignment=TA_CENTER, spaceAfter=20)
    head_style  = ParagraphStyle('Head', parent=styles['Heading2'],
                                  fontSize=13, textColor=colors.HexColor('#16213e'),
                                  spaceBefore=16, spaceAfter=6,
                                  borderPad=4)
    body_style  = ParagraphStyle('Body', parent=styles['Normal'],
                                  fontSize=10, textColor=colors.HexColor('#333333'),
                                  spaceAfter=4)

    story = []

    # Header
    story.append(Paragraph("🏗️ Construction Project Report", title_style))
    story.append(Paragraph(f"Generated on {datetime.now().strftime('%d %B %Y, %I:%M %p')}", sub_style))
    story.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor('#e94560'), spaceAfter=12))

    # Project Info
    if report_data.get('address'):
        story.append(Paragraph("📍 Project Location", head_style))
        story.append(Paragraph(f"<b>Address:</b> {report_data['address']}", body_style))
        if report_data.get('geo'):
            g = report_data['geo']
            story.append(Paragraph(f"<b>GPS:</b> {g.get('lat','?')}, {g.get('lon','?')} — {g.get('display_name','')}", body_style))
        story.append(Spacer(1, 8))

    # Cost Summary
    story.append(Paragraph("💰 Cost Estimation", head_style))
    cost_data = [
        ['Parameter', 'Value'],
        ['Material Cost', f"₹ {report_data.get('material_cost', 0):,.0f}"],
        ['Labour Cost',   f"₹ {report_data.get('labor_cost', 0):,.0f}"],
        ['Profit Rate',   f"{report_data.get('profit_rate', 0)*100:.0f}%"],
        ['Discount/Markup', f"{report_data.get('discount', 0)*100:.0f}%"],
        ['ML Predicted Total', f"₹ {report_data.get('predicted_cost', 0):,.0f}"],
    ]
    t = Table(cost_data, colWidths=[8*cm, 8*cm])
    t.setStyle(TableStyle([
        ('BACKGROUND',  (0,0), (-1,0), colors.HexColor('#16213e')),
        ('TEXTCOLOR',   (0,0), (-1,0), colors.white),
        ('FONTNAME',    (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE',    (0,0), (-1,-1), 10),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor('#f8f9fa'), colors.white]),
        ('GRID',        (0,0), (-1,-1), 0.5, colors.HexColor('#dee2e6')),
        ('PADDING',     (0,0), (-1,-1), 8),
        ('FONTNAME',    (0,-1), (-1,-1), 'Helvetica-Bold'),
        ('TEXTCOLOR',   (1,-1), (1,-1), colors.HexColor('#e94560')),
    ]))
    story.append(t)
    story.append(Spacer(1, 12))

    # Risk & Duration
    story.append(Paragraph("📊 Risk & Duration Analysis", head_style))
    rd_data = [
        ['Metric', 'Predicted Value'],
        ['Project Duration',    f"{report_data.get('predicted_duration', '?')} days"],
        ['Risk Level',          str(report_data.get('risk_level', 'Medium'))],
        ['Weather Delay Est.',  f"{report_data.get('weather_delay', 0)} days"],
        ['Weather Extra Cost',  f"₹ {report_data.get('weather_extra_cost', 0):,.0f}"],
    ]
    t2 = Table(rd_data, colWidths=[8*cm, 8*cm])
    t2.setStyle(TableStyle([
        ('BACKGROUND',  (0,0), (-1,0), colors.HexColor('#0f3460')),
        ('TEXTCOLOR',   (0,0), (-1,0), colors.white),
        ('FONTNAME',    (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE',    (0,0), (-1,-1), 10),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor('#f8f9fa'), colors.white]),
        ('GRID',        (0,0), (-1,-1), 0.5, colors.HexColor('#dee2e6')),
        ('PADDING',     (0,0), (-1,-1), 8),
    ]))
    story.append(t2)
    story.append(Spacer(1, 12))

    # Stage Timeline
    if report_data.get('timeline'):
        story.append(Paragraph("🗓️ Construction Stage Timeline", head_style))
        tl_data = [['Stage', 'Start', 'End', 'Days', 'Est. Cost']]
        for s in report_data['timeline']:
            tl_data.append([
                s['stage'], s['start_date'], s['end_date'],
                str(s['duration_days']),
                f"₹ {s['estimated_cost']:,.0f}"
            ])
        t3 = Table(tl_data, colWidths=[5*cm, 3*cm, 3*cm, 2*cm, 4*cm])
        t3.setStyle(TableStyle([
            ('BACKGROUND',  (0,0), (-1,0), colors.HexColor('#533483')),
            ('TEXTCOLOR',   (0,0), (-1,0), colors.white),
            ('FONTNAME',    (0,0), (-1,0), 'Helvetica-Bold'),
            ('FONTSIZE',    (0,0), (-1,-1), 9),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor('#fafafa'), colors.white]),
            ('GRID',        (0,0), (-1,-1), 0.5, colors.HexColor('#dee2e6')),
            ('PADDING',     (0,0), (-1,-1), 6),
        ]))
        story.append(t3)
        story.append(Spacer(1, 12))

    # AI Analysis
    if report_data.get('ai_analysis'):
        story.append(Paragraph("🤖 AI Photo Analysis", head_style))
        story.append(Paragraph(report_data['ai_analysis'], body_style))
        story.append(Spacer(1, 8))

    # Weather
    if report_data.get('weather_warning'):
        story.append(Paragraph("🌦️ Weather Risk", head_style))
        story.append(Paragraph(report_data['weather_warning'], body_style))
        story.append(Spacer(1, 8))

    # Footer
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#dee2e6'), spaceBefore=16))
    story.append(Paragraph("Intelligent Construction Cost Estimation System — Powered by Machine Learning",
                            ParagraphStyle('Footer', parent=styles['Normal'],
                                           fontSize=8, textColor=colors.grey, alignment=TA_CENTER)))

    doc.build(story)
    return buffer.getvalue()
