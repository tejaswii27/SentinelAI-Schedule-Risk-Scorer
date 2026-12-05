import io
import os
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from dotenv import load_dotenv

from recommendations import get_recommendations
from scenario_engine import (
    NoveltyDetector, assess_schedule, find_interaction_risks,
    extract_risk_flags, get_combined_mitigations, analyze_root_causes,
)
from precautions_llm import get_contextual_precautions
from sentinel_copilot import build_grounding_context, ask_copilot
from openrouter_client import is_configured as openrouter_configured
from report_generator import generate_pdf_report

# Force Python to find the .env file in your exact folder path
load_dotenv()


st.set_page_config(
    page_title="SentinelAI — Schedule Risk Scorer",
    page_icon="📅",
    layout="wide",
)

REQUIRED_COLUMNS = ["activity", "location_type", "shift_time", "planned_notes"]

SEVERITY_COLORS = {
    "Low": "#d4edda",       # light green
    "Medium": "#fff3cd",    # light yellow
    "High": "#ffe0b2",      # light orange
    "Critical": "#f8d7da",  # light red
}
SEVERITY_HEX_COLORS = {
    "Low": "#22c55e",
    "Medium": "#eab308",
    "High": "#f97316",
    "Critical": "#ef4444",
}
SEVERITY_TEXT_COLORS = {
    "Low": "#155724",
    "Medium": "#856404",
    "High": "#a15c00",
    "Critical": "#721c24",
}
SEVERITY_ICONS = {"Low": "🟢", "Medium": "🟡", "High": "🟠", "Critical": "🔴"}
SEVERITY_ORDER_DISPLAY = ["Critical", "High", "Medium", "Low"]


# ---------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------
@st.cache_resource
def load_model():
    bundle = joblib.load("risk_classifier.joblib")
    return (
        bundle["pipeline"],
        bundle["label_encoder"],
        bundle.get("known_categories"),
        bundle.get("historical_incidents"),
        bundle.get("temporal_window_days", 30),
        bundle.get("numeric_context_features", []),
    )


try:
    (pipeline, label_encoder, known_categories,
     historical_incidents, temporal_window_days, numeric_context_features) = load_model()
except FileNotFoundError:
    st.error("`risk_classifier.joblib` not found. Run train_risk_classifier.py first, or place it in this folder.")
    st.stop()


@st.cache_resource
def get_novelty_detector():
    """Reuses the trained TF-IDF vectorizer against historical incident text."""
    try:
        hist = pd.read_csv("logical_incident_reports.csv")
        return NoveltyDetector(pipeline, hist["hazard_context"], known_categories=known_categories)
    except FileNotFoundError:
        return None


novelty_detector = get_novelty_detector()


def build_hazard_context(row) -> str:
    return (
        f"Activity: {row['activity']}. Location Context: {row['location_type']}. "
        f"Hazard Details: {row['planned_notes']} during {row['shift_time']}."
    )


def check_unknown(row) -> list:
    if not known_categories:
        return []
    warnings_found = []
    for field in ["activity", "location_type", "shift_time"]:
        val = row.get(field)
        if val is not None and val not in known_categories.get(field, []):
            warnings_found.append(field)
    return warnings_found


def compute_schedule_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if historical_incidents is None or historical_incidents.empty:
        df["recent_incident_rate_30d"] = 0.0
        df["days_since_last_incident"] = float(temporal_window_days)
        return df

    hist = historical_incidents.copy()
    hist["date"] = pd.to_datetime(hist["date"])

    if "schedule_date" in df.columns:
        as_of_dates = pd.to_datetime(df["schedule_date"])
    else:
        as_of_dates = pd.Series([pd.Timestamp.today()] * len(df), index=df.index)

    rates, days_since = [], []
    for (act, loc), as_of in zip(zip(df["activity"], df["location_type"]), as_of_dates):
        past = hist[(hist["activity"] == act) & (hist["location_type"] == loc) & (hist["date"] < as_of)]
        rates.append(int((past["date"] >= as_of - pd.Timedelta(days=temporal_window_days)).sum()))
        days_since.append(float((as_of - past["date"].max()).days) if len(past) else float(temporal_window_days))

    df["recent_incident_rate_30d"] = rates
    df["days_since_last_incident"] = days_since
    return df


def score_schedule(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hazard_context"] = df.apply(build_hazard_context, axis=1)
    df["near_miss"] = "False"  # unknown at planning time; neutral default
    df["n_risk_flags"] = df["hazard_context"].apply(lambda t: len(extract_risk_flags(t)))
    df = compute_schedule_temporal_features(df)

    model_cols = ["hazard_context", "activity", "location_type", "shift_time", "near_miss"]
    model_cols += [c for c in numeric_context_features if c in df.columns]
    model_input = df[model_cols]

    pred_encoded = pipeline.predict(model_input)
    pred_proba = pipeline.predict_proba(model_input)
    pred_labels = label_encoder.inverse_transform(pred_encoded)
    confidences = pred_proba.max(axis=1)

    df["predicted_severity"] = pred_labels
    df["confidence"] = (confidences * 100).round(1)

    df["risk_flags_list"] = df["hazard_context"].apply(extract_risk_flags)
    df["precautions"] = df.apply(
        lambda r: " | ".join(get_combined_mitigations(r["activity"], r["risk_flags_list"], n_base=3)), axis=1
    )
    df["unknown_fields"] = df.apply(
        lambda r: ", ".join(check_unknown(r)) if check_unknown(r) else "", axis=1
    )
    return df


def style_by_severity(row):
    color = SEVERITY_COLORS.get(row["predicted_severity"], "#ffffff")
    text_color = SEVERITY_TEXT_COLORS.get(row["predicted_severity"], "#000000")
    return [f"background-color: {color}; color: {text_color}"] * len(row)


# ---------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------
st.title("SentinelAI")
st.caption(
    "Upload a planned daily activity schedule. Every task is scored with the trained "
    "severity classifier BEFORE work happens, color-coded, paired with root causes, precautions, and interactive analytics."
)

with st.sidebar:
    st.header("Upload schedule")
    uploaded = st.file_uploader("CSV file", type="csv")
    use_demo = st.checkbox("Use demo schedule (planned_schedule.csv)", value=uploaded is None)

    if known_categories:
        with st.expander("Known categories (model was trained on these)"):
            st.write("**Activities:**", ", ".join(known_categories.get("activity", [])))
            st.write("**Locations:**", ", ".join(known_categories.get("location_type", [])))
            st.write("**Shifts:**", ", ".join(known_categories.get("shift_time", [])))

    st.markdown("---")
    st.caption(
        "Required columns: `activity`, `location_type`, `shift_time`, `planned_notes`. "
        "Optional: `schedule_date`, `task_id`, `crew_size`."
    )

# ---------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------
raw_df = None
if uploaded is not None:
    try:
        raw_df = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Could not read the uploaded CSV: {e}")
        st.stop()
elif use_demo:
    try:
        raw_df = pd.read_csv("planned_schedule.csv")
        st.info("Showing the demo schedule. Upload your own CSV in the sidebar to replace it.")
    except FileNotFoundError:
        st.warning("No file uploaded and `planned_schedule.csv` demo file not found in this folder.")
        st.stop()
else:
    st.info("Upload a schedule CSV in the sidebar, or check 'Use demo schedule' to try the app.")
    st.stop()

missing_cols = [c for c in REQUIRED_COLUMNS if c not in raw_df.columns]
if missing_cols:
    st.error(f"Uploaded CSV is missing required column(s): {', '.join(missing_cols)}")
    st.stop()

# ---------------------------------------------------------------------
# Score + Scenario Intelligence layer
# ---------------------------------------------------------------------
scored_df = score_schedule(raw_df)
scenario_df = assess_schedule(scored_df, novelty_detector=novelty_detector, known_categories=known_categories)
interaction_df = find_interaction_risks(scored_df)

n_unknown = (scored_df["unknown_fields"] != "").sum()
if n_unknown > 0:
    st.warning(
        f"{n_unknown} task(s) use an activity/location/shift the model wasn't trained on. "
        "Their prediction relies on planned_notes text only — treat with extra caution "
        "(see the 'unknown_fields' column)."
    )

if not openrouter_configured():
    st.caption(
        "ℹ️ OpenRouter is not configured (`OPENROUTER_API_KEY`) — AI-ranked precautions "
        "and the free-form Copilot chat are running in fallback mode. Rule-based scoring, "
        "risk flags, pathways, novelty detection, and interaction analysis are unaffected."
    )

# ---------------------------------------------------------------------
# Summary metrics
# ---------------------------------------------------------------------
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Total tasks", len(scored_df))
m2.metric("Critical", int((scored_df["predicted_severity"] == "Critical").sum()))
m3.metric("High", int((scored_df["predicted_severity"] == "High").sum()))
m4.metric("Avg. confidence", f"{scored_df['confidence'].mean():.0f}%")
#m5.metric("Interaction risks", len(interaction_df))
m5.metric("Novel tasks", int(scenario_df["is_novel"].sum()) if "is_novel" in scenario_df.columns else 0)

st.divider()

tab_schedule, tab_scenario, tab_analytics, tab_root_cause, tab_copilot = st.tabs(
    [
        "Schedule",
        "Scenario & Novel Tasks",
        "Schedule Analytics",
        "Root Cause & PDF Report",
        "Sentinel Copilot(future)",
    ]
)



# =======================================================================
# TAB 1 — Color-coded schedule
# =======================================================================
with tab_schedule:
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        severity_filter = st.multiselect(
            "Filter by predicted severity", SEVERITY_ORDER_DISPLAY, default=SEVERITY_ORDER_DISPLAY
        )
    with col_f2:
        if "schedule_date" in scored_df.columns:
            dates = sorted(scored_df["schedule_date"].unique())
            date_filter = st.multiselect("Filter by date", dates, default=dates)
        else:
            date_filter = None

    display_df = scored_df[scored_df["predicted_severity"].isin(severity_filter)]
    if date_filter is not None:
        display_df = display_df[display_df["schedule_date"].isin(date_filter)]

    st.subheader("Color-Coded Schedule")

    display_cols = [c for c in [
        "task_id", "schedule_date", "activity", "location_type", "shift_time",
        "crew_size", "planned_notes", "predicted_severity", "confidence", "precautions",
    ] if c in display_df.columns]

    display_df_show = display_df[display_cols].copy()
    display_df_show["predicted_severity"] = (
        display_df_show["predicted_severity"].apply(lambda s: f"{SEVERITY_ICONS.get(s,'')} {s}")
    )

    severity_lookup = display_df["predicted_severity"]
    styled = display_df_show.style.apply(
        lambda row: style_by_severity({**row, "predicted_severity": severity_lookup.loc[row.name]}),
        axis=1,
    )
    st.dataframe(styled, use_container_width=True, height=min(600, 45 * len(display_df_show) + 40))

    csv_buffer = io.StringIO()
    export_cols = [c for c in [
        "task_id", "schedule_date", "activity", "location_type", "shift_time",
        "crew_size", "planned_notes", "predicted_severity", "confidence",
        "precautions", "unknown_fields",
    ] if c in display_df.columns]
    display_df[export_cols].to_csv(csv_buffer, index=False)
    st.download_button(
        "Download scored schedule (.csv)", csv_buffer.getvalue(),
        file_name="scored_schedule.csv", mime="text/csv",
    )

    st.caption(
        "Predictions are generated before work occurs, based on planned_notes text — "
        "treat as a planning aid, not a substitute for on-site inspection."
    )

# =======================================================================
# TAB 2 — Scenario Intelligence & Novel Tasks
# =======================================================================
with tab_scenario:
    #st.subheader("Compounding Activity Interactions")
    #if interaction_df.empty:
     #   st.caption("No known compounding activity combinations detected in this schedule.")
    #else:
     #   st.dataframe(interaction_df, use_container_width=True)

    st.divider()
    st.subheader("Per-Task Risk Flags, Consequence Pathways & Novelty")

    merged = scored_df.merge(scenario_df, on="task_id", suffixes=("", "_scn")) \
        if "task_id" in scored_df.columns and "task_id" in scenario_df.columns else scenario_df

    novel_count = int(scenario_df["is_novel"].sum()) if "is_novel" in scenario_df.columns else 0
    flagged_count = int((scenario_df["risk_flags"] != "").sum()) if "risk_flags" in scenario_df.columns else 0
    c1, c2, c3 = st.columns(3)
    c1.metric("Tasks with risk flags", flagged_count)
    c2.metric("Novel tasks (unlike training history)", novel_count)
    
    only_novel = c3.checkbox("Show only novel / unusual tasks", value=False)

    for _, row in merged.iterrows():
        flags = row.get("risk_flags", "")
        pathways = row.get("consequence_pathways", "")
        is_novel = row.get("is_novel", False)
        novel_reason = row.get("novelty_reason", "")
        
        if only_novel and not is_novel:
            continue
        if not flags and not pathways and not is_novel and not only_novel:
            continue

        novel_tag = " 🌟 [NOVEL TASK]" if is_novel else ""
        header = f"{row.get('task_id', '')} — {row.get('activity', '')} ({row.get('predicted_severity', '')}){novel_tag}"
        with st.expander(header):
            if is_novel:
                st.warning(
                    f"**Novel Action / Unseen Context Flag:** {novel_reason} "
                    f"(Novelty distance: {row.get('novelty_distance', 0):.2f}) — treat with extra review!"
                )
            if flags:
                st.markdown(f"**Risk flags:** {flags}")
            if pathways:
                st.markdown(f"**Consequence pathway(s):** {pathways}")
            #st.markdown(f"**Safety precautions:** {row.get('mitigations', row.get('precautions', ''))}")

            if st.button("Get AI-ranked precautions for this task", key=f"llm_prec_{row.get('task_id')}"):
                flag_list = row.get("risk_flags", "").split(", ") if row.get("risk_flags") else []
                result = get_contextual_precautions(
                    activity=row.get("activity", ""),
                    risk_flags=[f for f in flag_list if f],
                    location_type=row.get("location_type", ""),
                    shift_time=row.get("shift_time", ""),
                    predicted_severity=row.get("predicted_severity", ""),
                    notes=row.get("planned_notes", ""),
                )
                if result["source"] != "fallback":
                    #st.info("AI-ranked precautions are temporarily unavailable.")
                
                    st.success("AI-ranked (selected only from pre-approved precaution list):")
                    for p in result["precautions"]:
                        reason = result["reasons"].get(p)
                        st.markdown(f"- {p}" + (f" _— {reason}_" if reason else ""))
                else:
                    fallback_precautions =row.get("precautions", "")
                    if fallback_precautions:
                        for p in fallback_precautions.split(" | "):
                            st.markdown(f"- {p}")
                    else:
                        st.info("No pre-approved precautions available for this task.") 
# =======================================================================
# TAB 3 — Schedule Analytics & Charts
# =======================================================================
with tab_analytics:
    st.subheader("📊 Uploaded Schedule Risk Statistics & Charts")
    st.caption("Interactive visual breakdown of predicted risks, temporal trends, hazard flag distribution, and crew exposure.")

    chart_layout = dict(
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#0F172A"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )

    c_chart1, c_chart2 = st.columns(2)

    with c_chart1:
        st.markdown("#### Severity Level Distribution")
        sev_counts = scored_df["predicted_severity"].value_counts().reset_index()
        sev_counts.columns = ["Severity", "Count"]
        
        fig_pie = px.pie(
            sev_counts,
            names="Severity",
            values="Count",
            color="Severity",
            color_discrete_map=SEVERITY_HEX_COLORS,
            hole=0.45,
            title="Task Severity Proportions",
        )
        fig_pie.update_traces(textposition='inside', textinfo='percent+label+value')
        fig_pie.update_layout(**chart_layout, margin=dict(t=40, b=20, l=20, r=20))
        st.plotly_chart(fig_pie, use_container_width=True)

    with c_chart2:
        st.markdown("#### Risk Flag Frequency")
        all_flags = []
        for text in scored_df["hazard_context"]:
            all_flags.extend(extract_risk_flags(text))
        
        if all_flags:
            flag_df = pd.Series(all_flags).value_counts().reset_index()
            flag_df.columns = ["Flag Category", "Count"]
            flag_df["Flag Category"] = flag_df["Flag Category"].str.replace("_", " ").str.title()
            
            fig_flags = px.bar(
                flag_df,
                x="Count",
                y="Flag Category",
                orientation="h",
                color="Count",
                color_continuous_scale="Reds",
                title="Extracted Hazard Flag Frequency",
            )
            fig_flags.update_layout(**chart_layout, yaxis=dict(autorange="reversed"), margin=dict(t=40, b=20, l=20, r=20))
            st.plotly_chart(fig_flags, use_container_width=True)
        else:
            st.info("No specific hazard risk flags extracted from planned notes.")

    st.divider()
    c_chart3, c_chart4 = st.columns(2)

    with c_chart3:
        st.markdown("#### Daily Risk Timeline")
        if "schedule_date" in scored_df.columns:
            date_sev = scored_df.groupby(["schedule_date", "predicted_severity"]).size().reset_index(name="Count")
            fig_bar = px.bar(
                date_sev,
                x="schedule_date",
                y="Count",
                color="predicted_severity",
                color_discrete_map=SEVERITY_HEX_COLORS,
                category_orders={"predicted_severity": SEVERITY_ORDER_DISPLAY},
                title="Tasks per Day by Severity Level",
                barmode="stack",
            )
            fig_bar.update_layout(**chart_layout, xaxis_title="Schedule Date", yaxis_title="Number of Tasks")
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            shift_sev = scored_df.groupby(["shift_time", "predicted_severity"]).size().reset_index(name="Count")
            fig_bar = px.bar(
                shift_sev,
                x="shift_time",
                y="Count",
                color="predicted_severity",
                color_discrete_map=SEVERITY_HEX_COLORS,
                category_orders={"predicted_severity": SEVERITY_ORDER_DISPLAY},
                title="Tasks per Shift by Severity Level",
                barmode="stack",
            )
            fig_bar.update_layout(**chart_layout)
            st.plotly_chart(fig_bar, use_container_width=True)

    with c_chart4:
        st.markdown("#### Crew Size Risk Exposure")
        if "crew_size" in scored_df.columns and scored_df["crew_size"].notnull().any():
            crew_sev = scored_df.groupby("predicted_severity")["crew_size"].sum().reset_index()
            fig_crew = px.bar(
                crew_sev,
                x="predicted_severity",
                y="crew_size",
                color="predicted_severity",
                color_discrete_map=SEVERITY_HEX_COLORS,
                category_orders={"predicted_severity": SEVERITY_ORDER_DISPLAY},
                title="Total Personnel / Crew Exposed per Severity Level",
            )
            fig_crew.update_layout(**chart_layout, xaxis_title="Severity Level", yaxis_title="Total Crew Count")
            st.plotly_chart(fig_crew, use_container_width=True)
        else:
            st.info("Crew size data not provided in upload CSV.")

    st.divider()
    st.markdown("#### Activity vs Location Risk Matrix")
    matrix_df = scored_df.groupby(["activity", "location_type"]).size().reset_index(name="Task Count")
    fig_heat = px.density_heatmap(
        matrix_df,
        x="location_type",
        y="activity",
        z="Task Count",
        color_continuous_scale="Viridis",
        title="Schedule Concentration across Location & Activity Types",
    )
    fig_heat.update_layout(**chart_layout)
    st.plotly_chart(fig_heat, use_container_width=True)

# =======================================================================
# TAB 4 — Root Cause Analysis & PDF Report Exporter
# =======================================================================
with tab_root_cause:
    st.subheader("📄 Classification Root Cause Analysis & PDF Report")
    st.caption(
        "Inspect explicit root cause factors for task risk classifications and export a complete safety evaluation PDF."
    )

    # PDF Download Section
    col_pdf1, col_pdf2 = st.columns([2, 1])
    with col_pdf1:
        st.markdown("### 📥 Executive PDF Safety & Root Cause Report")
        st.write(
            "Download a publication-grade PDF report containing executive summary metrics, "
            "severity breakdowns, explicit root cause evaluations for High/Critical tasks, "
            "compounding interaction risks, and novel task highlights."
        )
    with col_pdf2:
        pdf_bytes = generate_pdf_report(
            scored_df, scenario_df, interaction_df, known_categories=known_categories
        )
        st.download_button(
            label="📄 Download Safety Report (PDF)",
            data=pdf_bytes,
            file_name=f"Sentinel_Safety_Report_{pd.Timestamp.today().strftime('%Y%m%d')}.pdf",
            mime="application/pdf",
            type="primary",
        )

    st.divider()
    st.markdown("### 🔍 Interactive Per-Task Root Cause Inspector")

    task_options = [
        f"{row.get('task_id', f'Row {i}')} — {row.get('activity')} @ {row.get('location_type')} [{SEVERITY_ICONS.get(row['predicted_severity'], '')} {row['predicted_severity']}]"
        for i, row in scored_df.iterrows()
    ]
    selected_idx = st.selectbox("Select a task to inspect classification root causes:", range(len(task_options)), format_func=lambda i: task_options[i])

    selected_row = scored_df.iloc[selected_idx]
    rc_result = analyze_root_causes(selected_row, known_categories=known_categories)

    rc1, rc2 = st.columns([1, 2])
    with rc1:
        sev = selected_row['predicted_severity']
        color = SEVERITY_COLORS.get(sev, "#ffffff")
        text_color = SEVERITY_TEXT_COLORS.get(sev, "#000000")
        
        st.markdown(
            f"""
            <div style="background-color:{color}; color:{text_color}; padding:15px; border-radius:8px; border:1px solid #cbd5e1;">
                <h3 style="margin:0;">{SEVERITY_ICONS.get(sev, '')} {sev} Risk</h3>
                <p style="margin-top:5px; font-weight:bold;">Model Confidence: {selected_row['confidence']}%</p>
                <p><b>Activity:</b> {selected_row['activity']}</p>
                <p><b>Location:</b> {selected_row['location_type']}</p>
                <p><b>Shift:</b> {selected_row['shift_time']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with rc2:
        st.markdown(f"#### **Root Cause Summary:**")
        st.info(rc_result["summary_explanation"])

        st.markdown("#### **Primary Classification Drivers:**")
        for cause in rc_result["primary_causes"]:
            st.markdown(f"• **{cause}**")

        if rc_result["contributing_factors"]:
            st.markdown("#### **Secondary / Contributing Factors:**")
            for factor in rc_result["contributing_factors"]:
                st.markdown(f"• {factor}")

        st.markdown("#### **Planned Notes:**")
        st.caption(f"_{selected_row['planned_notes']}_")

        st.markdown("#### **Required Safety Precautions:**")
        st.success(selected_row["precautions"])

# =======================================================================
# TAB 5 — Sentinel Copilot
# =======================================================================
with tab_copilot:
    st.caption(
        "Ask about this schedule — Critical tasks, why something was flagged, interaction "
        "risks, novel tasks. Answers are grounded in the scored results above, not general "
        "knowledge."
    )

    if "copilot_history" not in st.session_state:
        st.session_state.copilot_history = []

    grounding_context = build_grounding_context(scored_df, scenario_df, interaction_df)

    for turn in st.session_state.copilot_history:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])

    question = st.chat_input("Ask Sentinel Copilot about this schedule...")
    if question:
        st.session_state.copilot_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        answer, source, err = ask_copilot(question, grounding_context, st.session_state.copilot_history)
        with st.chat_message("assistant"):
            st.markdown(answer)
            if source == "fallback" and openrouter_configured():
                st.caption(f"⚠️ Fell back to rule-based answer: {err}")
        st.session_state.copilot_history.append({"role": "assistant", "content": answer})
