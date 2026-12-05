"""
Scenario Intelligence Engine
-----------------------------------------------------------------------
The "historical data PLUS context" layer that sits on top of the trained
XGBoost severity classifier (train_risk_classifier.py). The classifier
answers "what severity does this text resemble historically?" This module
answers the questions a pure text classifier structurally cannot:

  1. Risk-flag extraction   -- what specific hazard *categories* are present,
                                independent of exact historical phrasing
  2. Consequence pathways    -- what could this combination of flags lead to
  3. Interaction analysis    -- do co-scheduled tasks compound each other's risk
  4. Novelty detection       -- is this task unlike anything seen in training
  5. Combination-aware       -- precautions that respond to the flags present,
     mitigations               not just the base activity

Design principle carried over from recommendations.py: consequence claims
and mitigations are rule-based and traceable to a fixed, reviewable table,
never freely generated. Only the *selection/weighting* is dynamic.
-----------------------------------------------------------------------
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from recommendations import get_recommendations

# =========================================================================
# 1. RISK FLAGS
# Regex/keyword patterns, auditable and easy for a safety officer to
# extend -- no model weights, no training required to add a new pattern.
# =========================================================================
RISK_FLAG_PATTERNS: Dict[str, List[str]] = {
    "missing_or_pending_control": [
        r"\bnot yet\b", r"\bpending\b", r"\bexpired\b", r"\bno shoring\b",
        r"\bno spotter\b", r"\bwithout\b", r"\bunconfirmed\b", r"\boverdue\b",
        r"\bmissing\b", r"\bunsecured\b", r"\bunanchored\b", r"\bunshored\b",
    ],
    "weather_exposure": [
        r"\brain\b", r"\bwind\b", r"\bstorm\b", r"\bwet\b", r"\bhumid\b",
        r"\bgust", r"\bforecast\b",
    ],
    "reduced_crew_or_pressure": [
        r"\breduced\b.*\bcrew\b", r"\btight deadline\b", r"\brushed\b",
        r"\bschedule pressure\b", r"\bshort-staffed\b", r"\b2-person crew\b",
    ],
    "confined_or_restricted_space": [
        r"\bconfined\b", r"\bcrawlspace\b", r"\bpoor ventilation\b",
        r"\benclosed\b", r"\brestricted egress\b",
    ],
    "fall_or_height_exposure": [
        r"\bunprotected edge", r"\bfall\b", r"\bheight\b", r"\bharness\b",
        r"\bladder\b", r"\bscaffold\b", r"\bsuspended\b",
    ],
    "ignition_or_hotwork_risk": [
        r"\bhot work\b", r"\bweld", r"\btorch\b", r"\bspark", r"\bfire\b",
        r"\bcombustible\b", r"\bignit",
    ],
    "electrical_exposure": [
        r"\benergized\b", r"\blive\b", r"\bloto\b", r"\bpanel\b",
        r"\bshock\b", r"\bconductor\b",
    ],
}


def extract_risk_flags(text: str) -> List[str]:
    """Return risk-flag categories present in a free-text field."""
    if not isinstance(text, str) or not text:
        return []
    text_lower = text.lower()
    return [
        flag for flag, patterns in RISK_FLAG_PATTERNS.items()
        if any(re.search(p, text_lower) for p in patterns)
    ]


# =========================================================================
# 2. CONSEQUENCE PATHWAYS
# Fixed table: flag combination -> plain-language failure pathway.
# =========================================================================
CONSEQUENCE_PATHWAYS: List[Dict] = [
    {
        "flags": {"missing_or_pending_control", "confined_or_restricted_space"},
        "pathway": "Unverified control in a confined space \u2192 delayed evacuation "
                   "if conditions change (gas buildup, water ingress).",
    },
    {
        "flags": {"missing_or_pending_control", "weather_exposure"},
        "pathway": "Incomplete control combined with weather exposure \u2192 "
                   "conditions can degrade faster than planned (soil "
                   "saturation, wind loading) before the control is verified.",
    },
    {
        "flags": {"ignition_or_hotwork_risk", "missing_or_pending_control"},
        "pathway": "Hot work with an unverified control (permit/fire watch) \u2192 "
                   "ignition source active without the safeguard meant to catch it.",
    },
    {
        "flags": {"fall_or_height_exposure", "reduced_crew_or_pressure"},
        "pathway": "Height exposure under a reduced crew or time pressure \u2192 "
                   "fewer people available to catch a near-miss before it "
                   "becomes a fall.",
    },
    {
        "flags": {"electrical_exposure", "weather_exposure"},
        "pathway": "Electrical exposure with weather-related moisture \u2192 "
                   "elevated shock risk even on circuits believed de-energized.",
    },
    {
        "flags": {"missing_or_pending_control", "ignition_or_hotwork_risk", "confined_or_restricted_space"},
        "pathway": "Hot work in a confined space with an unverified control \u2192 "
                   "smoke/heat buildup compounds the evacuation delay above.",
    },
]


def get_consequence_pathways(flags: List[str]) -> List[str]:
    flag_set = set(flags)
    return [row["pathway"] for row in CONSEQUENCE_PATHWAYS if row["flags"].issubset(flag_set)]


# =========================================================================
# 3. INTERACTION ANALYSIS
# Co-scheduled activity pairs that compound risk beyond either alone.
# =========================================================================
KNOWN_INTERACTION_RISKS: Dict[frozenset, str] = {
    frozenset({"Tower Crane Operations", "Trench Excavation"}):
        "Crane lift path may cross an open trench's exclusion zone \u2014 verify swing radius clears excavation.",
    frozenset({"Tower Crane Operations", "Material Staging"}):
        "Lift path over staged materials risks a load swing striking stacked stock.",
    frozenset({"Steel Beam Welding", "Roof Waterproofing"}):
        "Hot work near membrane/torch-applied waterproofing materials raises ignition risk beyond either activity alone.",
    frozenset({"Scaffolding Assembly", "Facade Cladding"}):
        "Simultaneous scaffold modification and cladding work risks an unverified platform being loaded mid-assembly.",
    frozenset({"Steel Beam Welding", "Facade Cladding"}):
        "Hot work above/near suspended cladding platforms risks spark exposure to rigging or workers below.",
}


def find_interaction_risks(schedule_df: pd.DataFrame) -> pd.DataFrame:
    """Group tasks by (date, location, shift) and flag known compounding
    activity pairs scheduled together. One output row per detection."""
    group_cols = [c for c in ["schedule_date", "location_type", "shift_time"] if c in schedule_df.columns]
    if not group_cols or "activity" not in schedule_df.columns:
        return pd.DataFrame(columns=group_cols + ["activities", "interaction_note", "task_ids"])

    rows = []
    for key, group in schedule_df.groupby(group_cols):
        activities = set(group["activity"].unique())
        if len(activities) < 2:
            continue
        for pair, note in KNOWN_INTERACTION_RISKS.items():
            if pair.issubset(activities):
                key_vals = key if isinstance(key, tuple) else (key,)
                row = dict(zip(group_cols, key_vals))
                row["activities"] = ", ".join(sorted(pair))
                row["interaction_note"] = note
                if "task_id" in group.columns:
                    row["task_ids"] = ", ".join(group.loc[group["activity"].isin(pair), "task_id"].astype(str))
                rows.append(row)

    return pd.DataFrame(rows)


# =========================================================================
# 4. NOVELTY DETECTION
# Reuses the already-fitted TF-IDF vectorizer from the trained pipeline --
# no retraining, just nearest-neighbor cosine distance against history.
# Also checks for unseen activity/location/shift categories.
# =========================================================================
class NoveltyDetector:
    def __init__(
        self,
        pipeline,
        historical_texts: pd.Series,
        known_categories: Optional[dict] = None,
        k: int = 3,
        distance_threshold: float = 0.42,
    ):
        self.tfidf = pipeline.named_steps["preprocess"].named_transformers_["text"]
        self.distance_threshold = distance_threshold
        self.known_categories = known_categories or {}
        historical_matrix = self.tfidf.transform(historical_texts)
        n_neighbors = min(k, historical_matrix.shape[0])
        self.nn = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine")
        self.nn.fit(historical_matrix)

    def score(self, df_or_texts, known_categories: Optional[dict] = None) -> pd.DataFrame:
        if isinstance(df_or_texts, pd.DataFrame):
            texts = (
                df_or_texts["hazard_context"]
                if "hazard_context" in df_or_texts.columns
                else df_or_texts["planned_notes"]
            )
            df_input = df_or_texts
        else:
            texts = df_or_texts
            df_input = None

        matrix = self.tfidf.transform(texts)
        distances, _ = self.nn.kneighbors(matrix)
        mean_dist = distances.mean(axis=1)

        known_cats = known_categories or self.known_categories

        is_novel_list = []
        reasons_list = []

        for idx, dist in enumerate(mean_dist):
            reasons = []
            if dist > self.distance_threshold:
                reasons.append(
                    f"Unusual hazard description (novelty distance {dist:.2f} > threshold {self.distance_threshold:.2f})"
                )

            if df_input is not None:
                row = df_input.iloc[idx]
                unknowns = []
                if known_cats:
                    for field in ["activity", "location_type", "shift_time"]:
                        val = row.get(field)
                        if val and val not in known_cats.get(field, []):
                            unknowns.append(f"{field}: '{val}'")

                if unknowns:
                    reasons.append(f"Unseen category in historical training data ({', '.join(unknowns)})")
                elif "unknown_fields" in row and row["unknown_fields"]:
                    reasons.append(f"Unseen category ({row['unknown_fields']})")

            is_novel = len(reasons) > 0
            is_novel_list.append(is_novel)
            reasons_list.append(" | ".join(reasons) if reasons else "Standard training context")

        return pd.DataFrame({
            "novelty_distance": np.round(mean_dist, 3),
            "is_novel": is_novel_list,
            "novelty_reason": reasons_list,
        })


# =========================================================================
# 5. COMBINATION-AWARE MITIGATIONS
# Extends recommendations.py with flag-specific precautions layered on
# top of the base per-activity list. Still a fixed, reviewable table.
# =========================================================================
FLAG_MITIGATIONS: Dict[str, List[str]] = {
    "missing_or_pending_control": [
        "Do not proceed until the pending control (permit, LOTO, shoring, tag) is verified in writing",
    ],
    "weather_exposure": [
        "Re-check forecast immediately before task start; delay if conditions have worsened since planning",
    ],
    "reduced_crew_or_pressure": [
        "Flag reduced staffing to supervisor before start; do not compress required inspection steps to meet schedule",
    ],
    "confined_or_restricted_space": [
        "Confirm atmospheric monitoring and a clear evacuation path before entry",
    ],
    "fall_or_height_exposure": [
        "Verify fall-arrest anchor points independently of the pre-shift checklist",
    ],
    "ignition_or_hotwork_risk": [
        "Confirm fire watch is assigned for the full task duration, not just setup",
    ],
    "electrical_exposure": [
        "Re-test circuit with a meter immediately before contact, even if LOTO was applied earlier",
    ],
}


def get_combined_mitigations(activity: str, flags: List[str], n_base: int = 3) -> List[str]:
    base = get_recommendations(activity, n=n_base)
    extra = [m for f in flags for m in FLAG_MITIGATIONS.get(f, [])]
    seen, combined = set(), []
    for item in base + extra:
        if item not in seen:
            seen.add(item)
            combined.append(item)
    return combined


# =========================================================================
# 6. ROOT CAUSE ANALYSIS FOR CLASSIFICATIONS
# Explains WHY a task was assigned its predicted severity.
# =========================================================================
def analyze_root_causes(row: pd.Series, known_categories: Optional[dict] = None) -> dict:
    """Computes transparent root cause factors explaining why a task received
    its predicted severity score (Critical, High, Medium, Low)."""
    severity = row.get("predicted_severity", "Low")
    confidence = row.get("confidence", 0.0)
    activity = row.get("activity", "Unknown Activity")
    location = row.get("location_type", "Unknown Location")
    notes = str(row.get("planned_notes", ""))
    flags = extract_risk_flags(row.get("hazard_context", notes))
    pathways = get_consequence_pathways(flags)

    primary_causes = []
    contributing_factors = []

    # Factor 1: Extracted Hazard Risk Flags
    if flags:
        flag_names = [f.replace("_", " ").title() for f in flags]
        primary_causes.append(f"Identified hazard flag(s): {', '.join(flag_names)}.")

    # Factor 2: Temporal / Incident Pressure
    rate_30d = row.get("recent_incident_rate_30d", 0)
    days_since = row.get("days_since_last_incident", 30)
    if rate_30d > 0:
        primary_causes.append(f"High historical incident rate ({int(rate_30d)} incident(s) in past 30 days for this activity/location).")
    if days_since < 14:
        contributing_factors.append(f"Recent incident recency ({int(days_since)} day(s) since last incident).")

    # Factor 3: Consequence Escalation Pathways
    if pathways:
        primary_causes.append(f"Compounding risk pathway: {pathways[0]}")

    # Factor 4: Category Context & Unknown Status
    if known_categories:
        unknowns = [f for f in ["activity", "location_type", "shift_time"] if row.get(f) and row.get(f) not in known_categories.get(f, [])]
        if unknowns:
            contributing_factors.append(f"Unseen category in historical training data ({', '.join(unknowns)}).")

    # Factor 5: Specific text keywords
    text_lower = notes.lower()
    keywords = ["wet", "pending", "unprotected", "harness", "wind", "confined", "no spotter", "rushed", "expired", "energized", "live"]
    keyword_matches = [kw for kw in keywords if kw in text_lower]
    if keyword_matches:
        contributing_factors.append(f"High-risk text phrase(s) in planned notes: '{', '.join(keyword_matches)}'.")

    if not primary_causes:
        primary_causes.append(f"Standard baseline risk profile for {activity} at {location}.")

    summary = f"Classified as {severity} ({confidence}% confidence). "
    if severity in ["Critical", "High"]:
        summary += f"Driven primarily by: {primary_causes[0]}"
    else:
        summary += "No major high-severity escalation flags triggered."

    return {
        "task_id": row.get("task_id", ""),
        "activity": activity,
        "location_type": location,
        "predicted_severity": severity,
        "confidence": confidence,
        "primary_causes": primary_causes,
        "contributing_factors": contributing_factors,
        "summary_explanation": summary,
        "risk_flags": flags,
        "consequence_pathways": pathways,
    }


# =========================================================================
# 7. SCENARIO ASSESSMENT -- ties everything together, one per task
# =========================================================================
@dataclass
class ScenarioAssessment:
    task_id: Optional[str]
    predicted_severity: str
    confidence: float
    risk_flags: List[str] = field(default_factory=list)
    consequence_pathways: List[str] = field(default_factory=list)
    is_novel: bool = False
    novelty_distance: float = 0.0
    novelty_reason: str = ""
    mitigations: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "predicted_severity": self.predicted_severity,
            "confidence": self.confidence,
            "risk_flags": ", ".join(self.risk_flags),
            "consequence_pathways": " | ".join(self.consequence_pathways),
            "is_novel": self.is_novel,
            "novelty_distance": self.novelty_distance,
            "novelty_reason": self.novelty_reason,
            "mitigations": " | ".join(self.mitigations),
        }


def assess_schedule(
    schedule_df: pd.DataFrame,
    novelty_detector: Optional[NoveltyDetector] = None,
    known_categories: Optional[dict] = None,
    text_col: str = "planned_notes",
) -> pd.DataFrame:
    """Run the full Scenario Intelligence layer over an already-scored
    schedule (expects 'predicted_severity', 'confidence', 'hazard_context'
    columns, as produced by schedule_app.py's score_schedule())."""
    novelty_scores = None
    if novelty_detector is not None:
        novelty_scores = novelty_detector.score(schedule_df, known_categories=known_categories).reset_index(drop=True)

    schedule_df = schedule_df.reset_index(drop=True)
    assessments = []
    for i, row in schedule_df.iterrows():
        flags = extract_risk_flags(row.get(text_col, ""))
        for f in extract_risk_flags(row.get("hazard_context", "")):
            if f not in flags:
                flags.append(f)

        pathways = get_consequence_pathways(flags)
        mitigations = get_combined_mitigations(row["activity"], flags)

        is_novel = bool(novelty_scores["is_novel"].iloc[i]) if novelty_scores is not None else False
        novelty_dist = float(novelty_scores["novelty_distance"].iloc[i]) if novelty_scores is not None else 0.0
        novelty_reason = str(novelty_scores["novelty_reason"].iloc[i]) if novelty_scores is not None else ""

        assessments.append(ScenarioAssessment(
            task_id=row.get("task_id"),
            predicted_severity=row.get("predicted_severity", ""),
            confidence=row.get("confidence", 0.0),
            risk_flags=flags,
            consequence_pathways=pathways,
            is_novel=is_novel,
            novelty_distance=novelty_dist,
            novelty_reason=novelty_reason,
            mitigations=mitigations,
        ))

    return pd.DataFrame([a.to_dict() for a in assessments])

