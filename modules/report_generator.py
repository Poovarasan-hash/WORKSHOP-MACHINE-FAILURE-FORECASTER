"""Professional PDF report generation using ReportLab."""

from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from config.settings import APP_NAME, DOMAIN, PROJECT_CODE, UNCERTAINTY_DISCLAIMER


def _table_style(header_hex: str = "#0B192C") -> TableStyle:
    return TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_hex)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 8.5),
            ("FONTSIZE", (0, 1), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("PADDING", (0, 0), (-1, -1), 5),
        ]
    )


def generate_full_pdf_report(
    dataset_info: dict[str, Any] | None = None,
    eda_summary: dict[str, Any] | None = None,
    model_versions: list[dict[str, Any]] | None = None,
    predictions: list[dict[str, Any]] | None = None,
    schedule: dict[str, Any] | None = None,
    report_title: str = "Comprehensive Predictive Maintenance Report",
) -> bytes:
    """Build a polished multi-section PDF report and return raw bytes for download."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.6 * cm,
        title=f"{APP_NAME} - {report_title}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "WMFFTitle",
        parent=styles["Heading1"],
        fontSize=19,
        textColor=colors.HexColor("#0B192C"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "WMFFSub",
        parent=styles["Normal"],
        fontSize=10,
        textColor=colors.HexColor("#1E88E5"),
        spaceAfter=12,
    )
    h2_style = ParagraphStyle(
        "WMFFH2",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#0B192C"),
        spaceBefore=12,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "WMFFBody",
        parent=styles["Normal"],
        fontSize=9,
        leading=12.5,
        textColor=colors.HexColor("#1E293B"),
    )
    warn_style = ParagraphStyle(
        "WMFFWarn",
        parent=body_style,
        backColor=colors.HexColor("#FEF3C7"),
        borderColor=colors.HexColor("#F59E0B"),
        borderWidth=0.6,
        borderPadding=6,
    )

    story: list[Any] = []
    story.append(Paragraph(APP_NAME, title_style))
    story.append(
        Paragraph(
            f"{PROJECT_CODE} · {DOMAIN} · {report_title} · Generated "
            f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
            subtitle_style,
        )
    )

    # 1. Project Overview
    story.append(Paragraph("1. Project Overview", h2_style))
    story.append(
        Paragraph(
            "This report summarizes dataset quality, exploratory analysis, leakage-free machine learning "
            "model evaluation, failure risk predictions, and capacity-aware inspection scheduling produced "
            "by the Workshop Machine Failure Forecaster platform.",
            body_style,
        )
    )
    story.append(Spacer(1, 6))
    story.append(Paragraph(f"<b>Uncertainty & Safety Notice (NFR-02):</b> {UNCERTAINTY_DISCLAIMER}", warn_style))

    # 2 & 3. Dataset Information & Cleaning Summary
    story.append(Paragraph("2. Dataset Information & Cleaning Summary", h2_style))
    if dataset_info:
        qs = dataset_info.get("quality_summary", {})
        ds_rows = [
            ["Field", "Value"],
            ["Dataset Name", str(dataset_info.get("name", "N/A"))],
            ["Source Classification", str(dataset_info.get("source_type", "N/A"))],
            ["Initial Rows", str(qs.get("initial_rows", dataset_info.get("row_count", 0)))],
            ["Cleaned Rows", str(qs.get("cleaned_rows", dataset_info.get("row_count", 0)))],
            ["Unique Machines", str(dataset_info.get("machine_count", 0))],
            ["Failure Events", str(dataset_info.get("failure_count", 0))],
            ["Duplicates Removed", str(qs.get("duplicates_removed", 0))],
            ["Post-Fault Rows Excluded", str(qs.get("post_fault_rows_flagged", 0))],
            ["Date Range", str(qs.get("date_range", "N/A"))],
        ]
        t = Table(ds_rows, colWidths=[6.5 * cm, 11.0 * cm])
        t.setStyle(_table_style())
        story.append(t)
    else:
        story.append(Paragraph("No active dataset loaded when this report was generated.", body_style))

    # 4. EDA Summary
    story.append(Paragraph("3. Exploratory Data Analysis Summary", h2_style))
    if eda_summary:
        eda_rows = [["Metric", "Count"]] + [
            [k.replace("_", " ").title(), str(v)] for k, v in eda_summary.items()
        ]
        t = Table(eda_rows, colWidths=[9.0 * cm, 8.5 * cm])
        t.setStyle(_table_style("#1E3A5F"))
        story.append(t)
    else:
        story.append(Paragraph("EDA metrics unavailable.", body_style))

    # 5 & 6. Model Comparison & Evaluation
    story.append(Paragraph("4. Model Comparison & Evaluation (CP-3)", h2_style))
    if model_versions:
        m_rows = [["Model", "Split", "Acc", "Prec", "Rec", "F1", "ROC-AUC", "Event Rec", "FA/Day", "Lead (h)"]]
        for mv in model_versions[:10]:
            mt = mv.get("metrics", {})
            m_rows.append(
                [
                    mv.get("model_name", "") + (" *" if mv.get("is_active") else ""),
                    mv.get("split_strategy", ""),
                    f"{mt.get('accuracy', 0):.3f}",
                    f"{mt.get('precision', 0):.3f}",
                    f"{mt.get('recall', 0):.3f}",
                    f"{mt.get('f1', 0):.3f}",
                    f"{mt['roc_auc']:.3f}" if mt.get("roc_auc") is not None else "N/A",
                    f"{mt.get('event_level_recall', 0):.3f}",
                    f"{mt.get('false_alarms_per_day', 0):.2f}",
                    f"{mt['avg_lead_time_hours']:.1f}" if mt.get("avg_lead_time_hours") is not None else "N/A",
                ]
            )
        t = Table(m_rows, colWidths=[3.4 * cm, 2.2 * cm, 1.3 * cm, 1.3 * cm, 1.3 * cm, 1.3 * cm, 1.7 * cm, 1.8 * cm, 1.6 * cm, 1.6 * cm])
        t.setStyle(_table_style())
        story.append(t)
        story.append(Spacer(1, 3))
        story.append(Paragraph("<i>* Active model used for current predictions.</i>", body_style))
    else:
        story.append(Paragraph("No trained model versions recorded yet.", body_style))

    # 7 & 8. Failure Predictions & Important Features
    story.append(Paragraph("5. Failure Prediction Results & Key Factors", h2_style))
    if predictions:
        p_rows = [["Machine", "Prob.", "Risk Level", "Horizon (h)", "Top Factor", "History Status"]]
        for pr in predictions[:20]:
            factors = pr.get("top_factors", [])
            top_lbl = factors[0]["label"] if factors else "N/A"
            hist_lbl = "Limited" if pr.get("insufficient_history") else "Sufficient"
            p_rows.append(
                [
                    str(pr.get("machine_id", "")),
                    f"{float(pr.get('failure_probability', 0)) * 100:.1f}%",
                    str(pr.get("human_override_risk") or pr.get("risk_level", "")),
                    f"{float(pr.get('horizon_hours', 0)):.0f}",
                    top_lbl[:34],
                    hist_lbl,
                ]
            )
        t = Table(p_rows, colWidths=[2.3 * cm, 1.6 * cm, 2.8 * cm, 2.0 * cm, 6.4 * cm, 2.4 * cm])
        t.setStyle(_table_style())
        story.append(t)
    else:
        story.append(Paragraph("No predictions generated yet.", body_style))

    # 9. Inspection Scheduling
    story.append(Paragraph("6. Capacity-Aware Inspection Scheduling (CP-4)", h2_style))
    if schedule:
        story.append(
            Paragraph(
                f"Technicians: <b>{schedule.get('total_technicians', 0)}</b> · "
                f"Available Hours: <b>{schedule.get('available_hours', 0):.1f} h</b> · "
                f"Utilization: <b>{schedule.get('capacity_utilization_pct', 0):.1f}%</b> · "
                f"Unscheduled High/Critical: <b>{schedule.get('unscheduled_high_risk_count', 0)}</b>",
                body_style,
            )
        )
        story.append(Spacer(1, 4))
        story.append(Paragraph(schedule.get("tradeoff_summary", ""), body_style))
        story.append(Spacer(1, 5))
        rows = schedule.get("scheduled", []) + schedule.get("unscheduled", [])
        if rows:
            s_rows = [["Rank", "Machine", "Risk Level", "Technician", "Est. Hrs", "Status"]]
            for r in rows[:20]:
                s_rows.append(
                    [
                        str(r.get("priority_rank", "")),
                        str(r.get("machine_id", "")),
                        str(r.get("risk_level", "")),
                        str(r.get("assigned_technician", "")),
                        f"{float(r.get('estimated_hours', 0)):.1f}",
                        str(r.get("status", "")),
                    ]
                )
            t = Table(s_rows, colWidths=[1.3 * cm, 2.5 * cm, 3.0 * cm, 4.4 * cm, 1.9 * cm, 4.4 * cm])
            t.setStyle(_table_style("#1E3A5F"))
            story.append(t)
    else:
        story.append(Paragraph("No inspection schedule generated yet.", body_style))

    # 10 & 11. Limitations & Conclusion
    story.append(Paragraph("7. Limitations & Conclusion", h2_style))
    story.append(
        Paragraph(
            "Model reliability depends on representative sensor coverage, accurate maintenance reset "
            "tagging, and sufficient failure events. New machines without failure history (AT-02) "
            "yield extrapolated probabilities with elevated uncertainty. Human oversight, physical "
            "inspection, and transparent capacity trade-offs remain essential for safe workshop operations.",
            body_style,
        )
    )

    doc.build(story)
    return buf.getvalue()
