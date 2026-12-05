# SentinelAI — Predictive Construction Schedule Risk Scorer

SentinelAI is a pre-work construction safety risk intelligence system built with **XGBoost**, **Scikit-Learn**, **Streamlit**, and **OpenRouter**. Instead of reacting after workplace incidents occur, SentinelAI evaluates planned daily construction schedules *before* work begins—combining leakage-free supervised risk classification, deterministic hazard-flag & consequence pathway analysis, TF-IDF novelty detection, root-cause diagnostics, executive PDF reporting, and a grounded AI copilot.

---

## Key Capabilities

- **Leakage-Free Severity Classification (`train_risk_classifier.py`)**:
  - Combines TF-IDF n-grams on `hazard_context`, one-hot categorical features (`activity`, `location_type`, `shift_time`), 30-day rolling incident rates, and extracted risk-flag counts.
  - Evaluated via 5-fold `StratifiedGroupKFold` grouped by `hazard_group` to eliminate near-duplicate leakage, using cost-sensitive sample weights ($2\times$ weight on `Critical` severity).
- **Scenario Intelligence Engine (`scenario_engine.py`)**:
  - Extracts 7 auditable hazard flags (e.g., `missing_or_pending_control`, `weather_exposure`, `confined_or_restricted_space`, `ignition_or_hotwork_risk`) and maps multi-flag combinations to deterministic consequence pathways.
  - Flags unseen categories and out-of-distribution task descriptions via cosine nearest-neighbor novelty detection.
- **Guardrail-Enforced AI Layer (`precautions_llm.py`, `sentinel_copilot.py`)**:
  - Ranks and explains precautions selected *strictly verbatim* from the vetted standard-practices library (`recommendations.py`).
  - Answers schedule queries strictly grounded in the session's scored JSON snapshot, with automatic rule-based fallbacks when offline.
- **Interactive Analytics & Executive PDF Reports (`schedule_app.py`, `report_generator.py`)**:
  - Visualizes severity distributions, hazard frequencies, crew exposure, and activity-by-location risk heatmaps with Plotly, and exports publication-grade A4 root-cause PDF reports.

---

## Project Structure

```text
├── schedule_app.py            # Main Streamlit web application
├── train_risk_classifier.py   # Leakage-free CV & XGBoost training pipeline
├── scenario_engine.py         # Risk flags, consequence pathways, novelty & root causes
├── recommendations.py         # Fixed standard-practices safety library
├── precautions_llm.py         # Guardrail-validated LLM precaution prioritizer
├── sentinel_copilot.py        # Grounded Q&A assistant with deterministic fallback
├── openrouter_client.py       # Timeout-safe OpenRouter API wrapper
├── report_generator.py        # Executive A4 PDF report generator (FPDF2)
├── risk_classifier.joblib     # Pre-trained classification pipeline & metadata
├── planned_schedule.csv       # Sample daily schedule for instant testing
└── requirements.txt           # Python dependencies