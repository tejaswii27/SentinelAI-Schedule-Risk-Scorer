"""
Construction Safety Risk Predictor — NLP + Classification Pipeline (v2)
----------------------------------------------------------------------------
Fixes applied vs v1:

  1. LEAKAGE-FREE SPLITTING: near-duplicate rows (same base hazard phrase,
     different shift/weather/crew noise) are grouped by `hazard_group` and
     kept entirely on one side of every split. v1 used a plain random split,
     which let near-twin texts leak across train/test and inflated accuracy.

  2. CROSS-VALIDATION: StratifiedGroupKFold (5 folds) reports mean +/- std
     accuracy and macro-F1 instead of a single lucky/unlucky split.

  3. COST-SENSITIVE WEIGHTING: a missed Critical incident (false negative)
     is far worse than a false alarm. Sample weights upweight the Critical
     class so the model is penalized more for under-calling it.

  4. UNKNOWN-CATEGORY LOGGING: at inference time, categories not seen during
     training (new activity/location/shift values) are now flagged instead
     of silently zeroing out, since that failure mode is invisible otherwise.

  5. HONEST FINAL HOLDOUT: after CV, a final grouped 80/20 holdout is used
     to report the headline numbers, matching how the model would actually
     be evaluated before deployment.

Output: risk_classifier.joblib (trained on ALL data for deployment,
        but every reported metric comes from proper held-out folds).
"""

import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score, f1_score, recall_score
)
from xgboost import XGBClassifier

from scenario_engine import extract_risk_flags

RANDOM_STATE = 42
TEMPORAL_WINDOW_DAYS = 30

# ---------------------------------------------------------------------
# 1. Load data + build leakage-safe grouping key
# ---------------------------------------------------------------------
df = pd.read_csv("logical_incident_reports.csv")
df["near_miss"] = df["near_miss"].astype(str)
df["date"] = pd.to_datetime(df["date"])

# hazard_group = the stable part of the text before the shift/weather/crew
# noise was appended in the generator. Rows sharing this are near-duplicates
# of the same underlying hazard and must never be split across train/test.
df["hazard_group"] = df["hazard_context"].str.split(" during ").str[0]


def add_temporal_features(frame: pd.DataFrame, window_days: int = TEMPORAL_WINDOW_DAYS) -> pd.DataFrame:
    """Add 'recent_incident_rate_30d' and 'days_since_last_incident' per
    (activity, location_type). Both are computed using ONLY incidents that
    occurred strictly BEFORE the row's own date -- this is real historical
    information a deployed system would have at prediction time, not a
    label leak. This is the "historical data" half of the context layer;
    risk flags (below) are the "current context" half.
    """
    frame = frame.copy()
    rate_vals = np.zeros(len(frame))
    days_since_vals = np.full(len(frame), float(window_days))  # default: "nothing recent" baseline

    for (act, loc), group in frame.groupby(["activity", "location_type"]):
        group_sorted = group.sort_values("date")
        dates = group_sorted["date"].tolist()
        idxs = group_sorted.index.tolist()
        for i, (idx, d) in enumerate(zip(idxs, dates)):
            prior_dates = dates[:i]  # strictly earlier occurrences only
            window_start = d - pd.Timedelta(days=window_days)
            rate_vals[frame.index.get_loc(idx)] = sum(1 for pd_ in prior_dates if pd_ >= window_start)
            if prior_dates:
                days_since_vals[frame.index.get_loc(idx)] = (d - max(prior_dates)).days

    frame["recent_incident_rate_30d"] = rate_vals
    frame["days_since_last_incident"] = days_since_vals
    return frame


def add_risk_flag_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Count of Scenario Intelligence risk-flag categories present in the
    hazard text. This lets the model weight the PRESENCE of hazard
    categories (missing control, weather exposure, hot work, ...) as an
    explicit numeric signal, on top of whatever it separately learns from
    raw TF-IDF term weights."""
    frame = frame.copy()
    frame["n_risk_flags"] = frame["hazard_context"].apply(lambda t: len(extract_risk_flags(t)))
    return frame


df = add_temporal_features(df)
df = add_risk_flag_features(df)

print(f"Loaded {len(df)} incident records ({df['hazard_group'].nunique()} unique hazard groups).")
print(df["severity"].value_counts(), "\n")
print("Temporal + context feature summary:")
print(df[["recent_incident_rate_30d", "days_since_last_incident", "n_risk_flags"]].describe().loc[["mean", "min", "max"]], "\n")

NUMERIC_CONTEXT_FEATURES = ["recent_incident_rate_30d", "days_since_last_incident", "n_risk_flags"]

X = df[["hazard_context", "activity", "location_type", "shift_time", "near_miss"] + NUMERIC_CONTEXT_FEATURES]
y = df["severity"]
groups = df["hazard_group"]

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
severity_order = label_encoder.classes_
critical_idx = list(severity_order).index("Critical")
print("Severity classes:", list(severity_order), "\n")

# ---------------------------------------------------------------------
# 2. Feature pipeline (unchanged from v1, still the right choice at this
#    data size: TF-IDF for text + one-hot for structured fields)
# ---------------------------------------------------------------------
template_stopwords = {
    "activity", "location", "context", "hazard", "details", "shift",
    "morning", "afternoon", "night", "during",
    "crew", "person", "reduced", "person crew", "hot", "full",
}
custom_stop_words = list(ENGLISH_STOP_WORDS.union(template_stopwords))


def build_pipeline():
    preprocessor = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(max_features=300, ngram_range=(1, 2), stop_words=custom_stop_words),
             "hazard_context"),
            ("cat", OneHotEncoder(handle_unknown="ignore"),
             ["activity", "location_type", "shift_time", "near_miss"]),
            ("num", StandardScaler(), NUMERIC_CONTEXT_FEATURES),
        ]
    )
    model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softprob",
        num_class=len(severity_order),
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


def make_sample_weights(y_enc):
    """Upweight Critical so the model is penalized harder for missing it.
    This is a deliberate cost-sensitive choice: in a safety application, a
    false negative on Critical (calling a critical hazard 'Low') is much
    worse than a false positive (over-flagging something minor)."""
    weights = np.ones(len(y_enc), dtype=float)
    weights[y_enc == critical_idx] = 2.0
    return weights

# ---------------------------------------------------------------------
# 3. Cross-validation with StratifiedGroupKFold
#    - "Stratified" keeps severity class balance similar across folds
#    - "Group" ensures hazard_group never splits across train/test
# ---------------------------------------------------------------------
N_FOLDS = 5
sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

fold_acc, fold_f1, fold_critical_recall = [], [], []
fold_train_acc, fold_train_f1 = [], []

print(f"Running {N_FOLDS}-fold grouped cross-validation...\n")
for fold_i, (train_idx, test_idx) in enumerate(sgkf.split(X, y_encoded, groups), start=1):
    X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
    y_tr, y_te = y_encoded[train_idx], y_encoded[test_idx]

    # sanity check: confirm no group leakage across this fold's split
    overlap = set(groups.iloc[train_idx]) & set(groups.iloc[test_idx])
    assert not overlap, f"Leakage detected in fold {fold_i}: {len(overlap)} shared groups"

    pipe = build_pipeline()
    weights = make_sample_weights(y_tr)
    pipe.fit(X_tr, y_tr, model__sample_weight=weights)

    # TEST metrics (what the model has never seen)
    y_pred = pipe.predict(X_te)
    acc = accuracy_score(y_te, y_pred)
    f1_macro = f1_score(y_te, y_pred, average="macro")
    crit_recall = recall_score(y_te, y_pred, labels=[critical_idx], average="micro")

    # TRAIN metrics (what the model was fit on) — the gap vs test tells you
    # whether the model is memorizing (large gap) or genuinely generalizing
    # (small gap). Both numbers are needed together; neither alone is enough.
    y_train_pred = pipe.predict(X_tr)
    train_acc = accuracy_score(y_tr, y_train_pred)
    train_f1 = f1_score(y_tr, y_train_pred, average="macro")

    fold_acc.append(acc)
    fold_f1.append(f1_macro)
    fold_critical_recall.append(crit_recall)
    fold_train_acc.append(train_acc)
    fold_train_f1.append(train_f1)

    print(f"  Fold {fold_i}: TRAIN acc={train_acc:.3f} f1={train_f1:.3f}  |  "
          f"TEST acc={acc:.3f} f1={f1_macro:.3f}  |  gap={train_acc-acc:+.3f}  |  "
          f"Critical recall={crit_recall:.3f}")

print(f"\n{N_FOLDS}-fold CV results (leakage-free, grouped):")
print(f"  TRAIN accuracy:  {np.mean(fold_train_acc):.3f} +/- {np.std(fold_train_acc):.3f}")
print(f"  TEST  accuracy:  {np.mean(fold_acc):.3f} +/- {np.std(fold_acc):.3f}")
print(f"  Accuracy GAP:    {np.mean(fold_train_acc) - np.mean(fold_acc):+.3f}  "
      f"(>0.10-0.15 typically signals real overfitting; this dataset's small "
      f"unique-phrase count means some gap is expected even for a healthy model)")
print(f"  TRAIN macro F1:  {np.mean(fold_train_f1):.3f} +/- {np.std(fold_train_f1):.3f}")
print(f"  TEST  macro F1:  {np.mean(fold_f1):.3f} +/- {np.std(fold_f1):.3f}")
print(f"  Critical recall: {np.mean(fold_critical_recall):.3f} +/- {np.std(fold_critical_recall):.3f}")
print("\n  ^ This is the honest, leakage-free estimate of real performance on")
print("    data structurally similar to training data. Expect materially lower")
print("    numbers on genuinely new/real-world incident text (see caveats below).\n")

# Save the fold-by-fold train/test comparison as a CSV for reporting
cv_report = pd.DataFrame({
    "fold": range(1, N_FOLDS + 1),
    "train_accuracy": fold_train_acc,
    "test_accuracy": fold_acc,
    "accuracy_gap": [t - v for t, v in zip(fold_train_acc, fold_acc)],
    "train_macro_f1": fold_train_f1,
    "test_macro_f1": fold_f1,
    "f1_gap": [t - v for t, v in zip(fold_train_f1, fold_f1)],
    "test_critical_recall": fold_critical_recall,
})
cv_report.loc["mean"] = ["mean"] + cv_report.iloc[:, 1:].mean().tolist()
cv_report.to_csv("train_test_comparison.csv", index=False)
print("Saved train_test_comparison.csv\n")

# Bar chart: train vs test accuracy per fold, so the gap is visible at a glance
plt.figure(figsize=(8, 5))
fold_labels = [f"Fold {i}" for i in range(1, N_FOLDS + 1)]
x_pos = np.arange(N_FOLDS)
width = 0.35
plt.bar(x_pos - width/2, fold_train_acc, width, label="Train accuracy", color="#2c4a7c")
plt.bar(x_pos + width/2, fold_acc, width, label="Test accuracy", color="#E07B39")
plt.xticks(x_pos, fold_labels)
plt.ylim(0, 1.05)
plt.ylabel("Accuracy")
plt.title("Train vs Test Accuracy per Fold (grouped CV)")
plt.legend()
plt.tight_layout()
plt.savefig("train_vs_test_accuracy.png", dpi=150)
plt.close()
print("Saved train_vs_test_accuracy.png")

# ---------------------------------------------------------------------
# 4. Final holdout split for headline report + saved artifacts
#    (single grouped 80/20 split, same rigor as the CV folds)
# ---------------------------------------------------------------------
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
train_idx, test_idx = next(gss.split(X, y_encoded, groups))
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y_encoded[train_idx], y_encoded[test_idx]

assert not (set(groups.iloc[train_idx]) & set(groups.iloc[test_idx])), "Leakage in final holdout split"

holdout_pipeline = build_pipeline()
holdout_weights = make_sample_weights(y_train)
holdout_pipeline.fit(X_train, y_train, model__sample_weight=holdout_weights)
y_pred = holdout_pipeline.predict(X_test)
y_train_pred_final = holdout_pipeline.predict(X_train)

acc = accuracy_score(y_test, y_pred)
f1_macro = f1_score(y_test, y_pred, average="macro")
train_acc_final = accuracy_score(y_train, y_train_pred_final)
train_f1_final = f1_score(y_train, y_train_pred_final, average="macro")

print(f"Final grouped holdout — TRAIN accuracy: {train_acc_final:.3f} | TEST accuracy: {acc:.3f} "
      f"| gap: {train_acc_final - acc:+.3f}")
print(f"Final grouped holdout — TRAIN macro F1: {train_f1_final:.3f} | TEST macro F1: {f1_macro:.3f}\n")

print("Classification report — TRAIN (final holdout model, in-sample):")
print(classification_report(y_train, y_train_pred_final, target_names=severity_order))
print("Classification report — TEST (final holdout model, out-of-sample):")
print(classification_report(y_test, y_pred, target_names=severity_order))

# Per-class train vs test comparison table
train_report = classification_report(y_train, y_train_pred_final, target_names=severity_order,
                                       output_dict=True)
test_report = classification_report(y_test, y_pred, target_names=severity_order, output_dict=True)
per_class_rows = []
for cls in severity_order:
    per_class_rows.append({
        "severity": cls,
        "train_precision": round(train_report[cls]["precision"], 3),
        "test_precision": round(test_report[cls]["precision"], 3),
        "train_recall": round(train_report[cls]["recall"], 3),
        "test_recall": round(test_report[cls]["recall"], 3),
        "train_f1": round(train_report[cls]["f1-score"], 3),
        "test_f1": round(test_report[cls]["f1-score"], 3),
    })
per_class_df = pd.DataFrame(per_class_rows)
per_class_df.to_csv("per_class_train_test_comparison.csv", index=False)
print("Saved per_class_train_test_comparison.csv")
print(per_class_df.to_string(index=False))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=severity_order, yticklabels=severity_order)
plt.xlabel("Predicted severity")
plt.ylabel("Actual severity")
plt.title("Confusion Matrix — Grouped Holdout (leakage-free)")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.close()
print("Saved confusion_matrix.png")

# ---------------------------------------------------------------------
# 5. Feature importance ("top contributing factors") from holdout model
# ---------------------------------------------------------------------
feature_names = holdout_pipeline.named_steps["preprocess"].get_feature_names_out()
importances = holdout_pipeline.named_steps["model"].feature_importances_

fi_df = pd.DataFrame({"feature": feature_names, "importance": importances})
fi_df = fi_df.sort_values("importance", ascending=False).head(20)

plt.figure(figsize=(8, 8))
sns.barplot(data=fi_df, y="feature", x="importance", color="#2c4a7c")
plt.title("Top 20 Contributing Factors — Risk Severity")
plt.xlabel("Feature Importance")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.close()
print("Saved feature_importance.png")

# ---------------------------------------------------------------------
# 6. Top hazard TERMS per severity class
# ---------------------------------------------------------------------
tfidf = holdout_pipeline.named_steps["preprocess"].named_transformers_["text"]
text_feature_names = np.array(tfidf.get_feature_names_out())

rows = []
for cls_idx, cls_name in enumerate(severity_order):
    class_mask = y_train == cls_idx
    class_texts = X_train.loc[X_train.index[class_mask], "hazard_context"]
    if len(class_texts) == 0:
        continue
    class_tfidf = tfidf.transform(class_texts)
    mean_scores = np.asarray(class_tfidf.mean(axis=0)).ravel()
    top_idx = mean_scores.argsort()[::-1][:10]
    for rank, idx in enumerate(top_idx, start=1):
        rows.append({
            "severity": cls_name, "rank": rank,
            "term": text_feature_names[idx],
            "avg_tfidf_score": round(float(mean_scores[idx]), 4),
        })

top_terms_df = pd.DataFrame(rows)
top_terms_df.to_csv("top_hazard_terms.csv", index=False)
print("Saved top_hazard_terms.csv")

# ---------------------------------------------------------------------
# 7. Recurring high-risk activity x location patterns
# ---------------------------------------------------------------------
df["is_high_risk"] = df["severity"].isin(["High", "Critical"]).astype(int)
pattern = (
    df.groupby(["activity", "location_type"])["is_high_risk"]
    .agg(["mean", "count"]).rename(columns={"mean": "high_risk_rate", "count": "n_incidents"})
    .query("n_incidents >= 5").sort_values("high_risk_rate", ascending=False).head(10)
)
pattern.to_csv("recurring_high_risk_patterns.csv")
print("Saved recurring_high_risk_patterns.csv")

# ---------------------------------------------------------------------
# 8. Unknown-category detection helper — saved alongside the model so
#    the Streamlit app (or any inference caller) can warn instead of
#    silently zeroing out unseen activity/location/shift values.
# ---------------------------------------------------------------------
known_categories = {
    "activity": sorted(df["activity"].unique().tolist()),
    "location_type": sorted(df["location_type"].unique().tolist()),
    "shift_time": sorted(df["shift_time"].unique().tolist()),
}


def check_unknown_categories(input_row: dict, known: dict) -> list:
    """Returns a list of warning strings for any category not seen in training."""
    warnings_found = []
    for field in ["activity", "location_type", "shift_time"]:
        val = input_row.get(field)
        if val is not None and val not in known[field]:
            warnings_found.append(
                f"'{val}' was not seen during training for '{field}' — "
                f"prediction relies on text signal only for this field."
            )
    return warnings_found

# ---------------------------------------------------------------------
# 9. Train FINAL deployment model on all data (best use of available
#    signal for production), but weights/metrics above are what you cite.
# ---------------------------------------------------------------------
final_pipeline = build_pipeline()
final_weights = make_sample_weights(y_encoded)
final_pipeline.fit(X, y_encoded, model__sample_weight=final_weights)

joblib.dump({
    "pipeline": final_pipeline,
    "label_encoder": label_encoder,
    "known_categories": known_categories,
    # Needed so schedule_app.py can compute the SAME temporal features
    # (recent_incident_rate_30d, days_since_last_incident) for planned
    # tasks, relative to the historical incident log rather than retraining.
    "historical_incidents": df[["date", "activity", "location_type"]].copy(),
    "temporal_window_days": TEMPORAL_WINDOW_DAYS,
    "numeric_context_features": NUMERIC_CONTEXT_FEATURES,
    "cv_metrics": {
        "n_folds": N_FOLDS,
        "accuracy_mean": float(np.mean(fold_acc)),
        "accuracy_std": float(np.std(fold_acc)),
        "macro_f1_mean": float(np.mean(fold_f1)),
        "macro_f1_std": float(np.std(fold_f1)),
        "critical_recall_mean": float(np.mean(fold_critical_recall)),
        "critical_recall_std": float(np.std(fold_critical_recall)),
    },
}, "risk_classifier.joblib")

print("\nSaved risk_classifier.joblib (trained on all data, ships with CV metrics + known-category list)")
print("\nDone.")
print("\n--- HEADLINE NUMBERS TO CITE (use these, not a single lucky split) ---")
print(f"5-fold grouped CV accuracy: {np.mean(fold_acc)*100:.1f}% (+/- {np.std(fold_acc)*100:.1f} pts)")
print(f"5-fold grouped CV macro F1: {np.mean(fold_f1):.3f} (+/- {np.std(fold_f1):.3f})")
print(f"5-fold grouped CV Critical recall: {np.mean(fold_critical_recall)*100:.1f}%")
