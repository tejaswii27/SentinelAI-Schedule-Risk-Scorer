"""
Sentinel AI — Executive Schedule Risk & Root Cause PDF Report Generator
-----------------------------------------------------------------------
Generates a downloadable, publication-grade PDF report summarizing:
  1. Executive Summary & Key Risk Metrics
  2. Severity Level Breakdown
  3. Classification Root Cause Analysis for Critical & High-Risk Tasks
  4. Compounding Activity Interaction Risks
  5. Novel Actions & Unseen Context Tasks
  6. Recommended Precaution Checklist
"""

import io
import datetime
import pandas as pd
from fpdf import FPDF
from scenario_engine import analyze_root_causes, extract_risk_flags


class SafetyReportPDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(30, 41, 59)  # Dark slate
        self.cell(0, 8, "SENTINEL AI - EXECUTIVE SCHEDULE RISK & ROOT CAUSE REPORT", ln=True, align="C")
        self.set_font("Helvetica", "", 9)
        self.set_text_color(100, 116, 139)
        date_str = datetime.datetime.now().strftime("%B %d, %Y - %H:%M")
        self.cell(0, 4, f"Generated: {date_str} | Pre-Work Construction Safety Assessment", ln=True, align="C")
        self.set_draw_color(226, 232, 240)
        self.line(10, 22, 200, 22)
        self.ln(8)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(148, 163, 184)
        self.cell(0, 10, f"Page {self.page_no()} - Confidential Construction Risk Report", align="C")


def clean_text(text: str) -> str:
    """Replaces Unicode characters with standard ASCII equivalents for PDF rendering."""
    if not isinstance(text, str):
        return str(text)
    replacements = {
        "\u2192": "->",
        "\u2014": "-",
        "\u2013": "-",
        "\u201c": '"',
        "\u201d": '"',
        "\u2018": "'",
        "\u2019": "'",
        "\u2022": "*",
    }
    for orig, repl in replacements.items():
        text = text.replace(orig, repl)
    return text.encode("ascii", "ignore").decode("ascii")


def generate_pdf_report(
    scored_df: pd.DataFrame,
    scenario_df: pd.DataFrame,
    interaction_df: pd.DataFrame,
    known_categories: dict = None,
) -> bytes:
    pdf = SafetyReportPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # ---------------------------------------------------------
    # 1. EXECUTIVE SUMMARY & METRICS
    # ---------------------------------------------------------
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 6, "1. Executive Summary & Key Metrics", ln=True)
    pdf.ln(2)

    total_tasks = len(scored_df)
    crit_count = int((scored_df["predicted_severity"] == "Critical").sum())
    high_count = int((scored_df["predicted_severity"] == "High").sum())
    med_count = int((scored_df["predicted_severity"] == "Medium").sum())
    low_count = int((scored_df["predicted_severity"] == "Low").sum())
    avg_conf = scored_df["confidence"].mean() if "confidence" in scored_df.columns else 0.0
    interactions_count = len(interaction_df) if interaction_df is not None else 0
    novel_count = int(scenario_df["is_novel"].sum()) if scenario_df is not None and "is_novel" in scenario_df.columns else 0

    # Draw Summary Metric Cards
    pdf.set_fill_color(248, 250, 252)
    pdf.set_draw_color(226, 232, 240)
    pdf.rect(10, pdf.get_y(), 190, 22, style="FD")
    
    current_y = pdf.get_y() + 3
    pdf.set_xy(12, current_y)
    
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_text_color(100, 116, 139)
    pdf.cell(31, 4, "Total Tasks", align="C")
    pdf.cell(31, 4, "Critical Risk", align="C")
    pdf.cell(31, 4, "High Risk", align="C")
    pdf.cell(31, 4, "Avg Confidence", align="C")
    pdf.cell(31, 4, "Interactions", align="C")
    pdf.cell(31, 4, "Novel Tasks", align="C", ln=True)

    pdf.set_xy(12, current_y + 6)
    pdf.set_font("Helvetica", "B", 13)
    
    pdf.set_text_color(15, 23, 42)
    pdf.cell(31, 8, str(total_tasks), align="C")
    
    pdf.set_text_color(185, 28, 28)  # Red
    pdf.cell(31, 8, str(crit_count), align="C")
    
    pdf.set_text_color(194, 65, 12)  # Orange
    pdf.cell(31, 8, str(high_count), align="C")
    
    pdf.set_text_color(30, 41, 59)
    pdf.cell(31, 8, f"{avg_conf:.1f}%", align="C")
    
    pdf.set_text_color(109, 40, 217) # Purple
    pdf.cell(31, 8, str(interactions_count), align="C")
    
    pdf.set_text_color(3, 105, 161)  # Blue
    pdf.cell(31, 8, str(novel_count), align="C", ln=True)

    pdf.set_y(current_y + 18)
    pdf.ln(4)

    # ---------------------------------------------------------
    # 2. SEVERITY DISTRIBUTION TABLE
    # ---------------------------------------------------------
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 6, "2. Schedule Severity Breakdown", ln=True)
    pdf.ln(1)

    pdf.set_font("Helvetica", "B", 9)
    pdf.set_fill_color(241, 245, 249)
    pdf.set_text_color(71, 85, 105)
    pdf.cell(45, 6, "Severity Level", border=1, fill=True, align="C")
    pdf.cell(45, 6, "Task Count", border=1, fill=True, align="C")
    pdf.cell(45, 6, "Percentage", border=1, fill=True, align="C")
    pdf.cell(55, 6, "Action Required", border=1, fill=True, align="C", ln=True)

    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(15, 23, 42)
    
    severities = [
        ("Critical", crit_count, "Immediate supervisor review & permit mandatory"),
        ("High", high_count, "Pre-shift safety briefing & mitigation check"),
        ("Medium", med_count, "Standard PPE & daily checklist monitoring"),
        ("Low", low_count, "Routine standard operating procedure"),
    ]

    for sev, cnt, action in severities:
        pct = (cnt / total_tasks * 100) if total_tasks > 0 else 0
        pdf.cell(45, 6, sev, border=1, align="C")
        pdf.cell(45, 6, str(cnt), border=1, align="C")
        pdf.cell(45, 6, f"{pct:.1f}%", border=1, align="C")
        pdf.cell(55, 6, clean_text(action), border=1, align="L", ln=True)

    pdf.ln(6)

    # ---------------------------------------------------------
    # 3. ROOT CAUSE ANALYSIS FOR CRITICAL & HIGH RISK TASKS
    # ---------------------------------------------------------
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 6, "3. Root Cause Analysis - High & Critical Priority Tasks", ln=True)
    pdf.ln(1)

    priority_df = scored_df[scored_df["predicted_severity"].isin(["Critical", "High"])].copy()

    if priority_df.empty:
        pdf.set_font("Helvetica", "I", 9)
        pdf.set_text_color(100, 116, 139)
        pdf.cell(0, 6, "No Critical or High risk tasks detected in this schedule.", ln=True)
    else:
        for _, row in priority_df.iterrows():
            if pdf.get_y() > 240:
                pdf.add_page()

            rc = analyze_root_causes(row, known_categories=known_categories)
            t_id = clean_text(str(row.get("task_id", "N/A")))
            act = clean_text(str(row.get("activity", "N/A")))
            loc = clean_text(str(row.get("location_type", "N/A")))
            shift = clean_text(str(row.get("shift_time", "N/A")))
            sev = str(row.get("predicted_severity", "N/A"))
            conf = row.get("confidence", 0.0)
            notes = clean_text(str(row.get("planned_notes", "")))
            prec = clean_text(str(row.get("precautions", "")))

            # Task Box Header
            pdf.set_font("Helvetica", "B", 9)
            if sev == "Critical":
                pdf.set_fill_color(254, 226, 226) # Light Red
                pdf.set_text_color(153, 27, 27)
            else:
                pdf.set_fill_color(255, 237, 213) # Light Orange
                pdf.set_text_color(194, 65, 12)

            pdf.cell(190, 6, f" {t_id} | {act} - {loc} ({shift}) [{sev} - {conf:.0f}% Confidence]", border=1, fill=True, ln=True)

            pdf.set_font("Helvetica", "", 8.5)
            pdf.set_text_color(30, 41, 59)
            
            # Notes
            pdf.set_font("Helvetica", "B", 8.5)
            pdf.cell(30, 5, "Planned Notes: ", border="L")
            pdf.set_font("Helvetica", "", 8.5)
            pdf.multi_cell(160, 5, notes, border="R")

            # Primary Root Cause
            pdf.set_font("Helvetica", "B", 8.5)
            pdf.cell(30, 5, "Primary Causes: ", border="L")
            pdf.set_font("Helvetica", "", 8.5)
            causes_str = " ".join(rc["primary_causes"])
            pdf.multi_cell(160, 5, clean_text(causes_str), border="R")

            # Contributing Factors
            if rc["contributing_factors"]:
                pdf.set_font("Helvetica", "B", 8.5)
                pdf.cell(30, 5, "Contributing: ", border="L")
                pdf.set_font("Helvetica", "", 8.5)
                contrib_str = " ".join(rc["contributing_factors"])
                pdf.multi_cell(160, 5, clean_text(contrib_str), border="R")

            # Precautions
            pdf.set_font("Helvetica", "B", 8.5)
            pdf.cell(30, 5, "Precautions: ", border="LB")
            pdf.set_font("Helvetica", "", 8.5)
            pdf.multi_cell(160, 5, prec if prec else "Standard safety checklist", border="RB")

            pdf.ln(4)

    # ---------------------------------------------------------
    # 4. COMPOUNDING INTERACTION RISKS
    # ---------------------------------------------------------
    if pdf.get_y() > 220:
        pdf.add_page()

    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 6, "4. Compounding Activity Interaction Risks", ln=True)
    pdf.ln(1)

    if interaction_df is None or interaction_df.empty:
        pdf.set_font("Helvetica", "I", 9)
        pdf.set_text_color(100, 116, 139)
        pdf.cell(0, 6, "No compounding activity interaction risks detected.", ln=True)
    else:
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.set_fill_color(241, 245, 249)
        pdf.cell(45, 5, "Co-Scheduled Activities", border=1, fill=True)
        pdf.cell(35, 5, "Location", border=1, fill=True)
        pdf.cell(30, 5, "Shift", border=1, fill=True)
        pdf.cell(80, 5, "Compounding Hazard Note", border=1, fill=True, ln=True)

        pdf.set_font("Helvetica", "", 8)
        for _, irow in interaction_df.iterrows():
            acts = clean_text(str(irow.get("activities", "")))
            loc = clean_text(str(irow.get("location_type", "")))
            shift = clean_text(str(irow.get("shift_time", "")))
            note = clean_text(str(irow.get("interaction_note", "")))

            pdf.cell(45, 5, acts[:25], border=1)
            pdf.cell(35, 5, loc[:20], border=1)
            pdf.cell(30, 5, shift[:15], border=1)
            pdf.cell(80, 5, note[:50], border=1, ln=True)

    pdf.ln(6)

    # ---------------------------------------------------------
    # 5. NOVEL ACTIONS & UNSEEN CONTEXTS
    # ---------------------------------------------------------
    if pdf.get_y() > 220:
        pdf.add_page()

    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 6, "5. Novel Actions & Unseen Context Flagged Tasks", ln=True)
    pdf.ln(1)

    novel_df = scenario_df[scenario_df["is_novel"] == True] if scenario_df is not None and "is_novel" in scenario_df.columns else pd.DataFrame()

    if novel_df.empty:
        pdf.set_font("Helvetica", "I", 9)
        pdf.set_text_color(100, 116, 139)
        pdf.cell(0, 6, "No novel actions or unseen activity contexts flagged in this schedule.", ln=True)
    else:
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.set_fill_color(241, 245, 249)
        pdf.cell(25, 5, "Task ID", border=1, fill=True)
        pdf.cell(30, 5, "Severity", border=1, fill=True)
        pdf.cell(30, 5, "Novelty Dist", border=1, fill=True)
        pdf.cell(105, 5, "Reason for Flagging", border=1, fill=True, ln=True)

        pdf.set_font("Helvetica", "", 8)
        for _, nrow in novel_df.iterrows():
            tid = clean_text(str(nrow.get("task_id", "N/A")))
            sev = str(nrow.get("predicted_severity", "N/A"))
            dist = f"{float(nrow.get('novelty_distance', 0.0)):.2f}"
            reason = clean_text(str(nrow.get("novelty_reason", "Unusual context")))

            pdf.cell(25, 5, tid, border=1)
            pdf.cell(30, 5, sev, border=1)
            pdf.cell(30, 5, dist, border=1)
            pdf.cell(105, 5, reason[:65], border=1, ln=True)

    # Return PDF bytes
    return bytes(pdf.output())
