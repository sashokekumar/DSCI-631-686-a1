"""
================================================================================
EDA REPORT  --  Semantic Feature Analysis for any tabular CSV dataset
Usage:
    python eda_report.py --file data/realtor-data.csv --target price
Output:
    Saved to output/eda_<dataset_name>_<timestamp>.md
================================================================================
"""

import argparse
import re
import warnings
import sys
import os
from datetime import datetime
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# -- Semantic classification thresholds ----------------------------------------
QUASI_ID_RATIO       = 0.85   # nuniq/n_rows above this -> quasi-ID (any dtype)
DISCRETE_NUM_THRESH  = 200    # numeric: nuniq <= this + integer/half values -> discrete
NOMINAL_CAT_THRESH   = 30     # string: nuniq <= this -> nominal (OHE ok), else high-card

ID_NAME_RE = re.compile(
    r'(?:_id$|^id_|^id$|\bid\b|_key$|^key$|_code$|code_|^code$'
    r'|zip|postal|fips|_no$|_nr$|_num$|_by$)',
    re.IGNORECASE
)
DATE_NAME_RE = re.compile(
    r'date|time|year|month|\bday\b|_dt$|^dt_|timestamp',
    re.IGNORECASE
)

# -- CLI ------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Automated EDA Report (Markdown output)")
parser.add_argument("--file",   required=True,  help="Path to CSV file")
parser.add_argument("--target", required=False, default=None, help="Target column name")
args = parser.parse_args()

# -- Output folder setup -------------------------------------------------------
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR  = os.path.join(SCRIPT_DIR, "output")
OUTPUT_DIR  = os.path.normpath(OUTPUT_DIR)
os.makedirs(OUTPUT_DIR, exist_ok=True)

dataset_name = os.path.splitext(os.path.basename(args.file))[0]
timestamp    = datetime.now().strftime("%Y%m%d_%H%M%S")
output_file  = os.path.join(OUTPUT_DIR, f"eda_{dataset_name}_{timestamp}.md")

# -- Tee: write to both stdout and file ----------------------------------------
class Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, data):
        for s in self.streams:
            s.write(data)
    def flush(self):
        for s in self.streams:
            s.flush()

_file_stream = open(output_file, "w", encoding="utf-8")
sys.stdout   = Tee(sys.__stdout__, _file_stream)

# -- Load -----------------------------------------------------------------------
try:
    df = pd.read_csv(args.file)
except Exception as e:
    sys.stdout = sys.__stdout__
    _file_stream.close()
    print(f"[ERROR] Could not load file: {e}")
    sys.exit(1)

n_rows, n_cols = df.shape
target = args.target if args.target in df.columns else None
if args.target and target is None:
    print(f"> **WARNING** Target column `{args.target}` not found. Skipping target analysis.\n")

# ==============================================================================
# SEMANTIC FEATURE CLASSIFIER
# ==============================================================================
def classify_features(df, target, n_rows):
    """
    Assign every non-target column to one of seven semantic buckets
    (in priority order so that first match wins):

      1. temporal           -- date / time columns stored as any dtype
                               (checked BEFORE quasi_id so high-cardinality
                                timestamp columns are not misclassified as IDs)
      2. quasi_id           -- nearly unique per row; no reusable signal
      3. numeric_coded_cat  -- numeric dtype but semantically a code / identifier
      4. discrete_numeric   -- integer or half-step counts (bed, bath, ...)
      5. continuous_numeric -- truly continuous measurements
      6. high_card_cat      -- string, nuniq > NOMINAL_CAT_THRESH
      7. nominal_cat        -- string, low cardinality (OHE ok)
    """
    buckets = {
        "quasi_id":           [],
        "temporal":           [],
        "numeric_coded_cat":  [],
        "discrete_numeric":   [],
        "continuous_numeric": [],
        "high_card_cat":      [],
        "nominal_cat":        [],
    }

    for col in df.columns:
        if col == target:
            continue

        nuniq  = df[col].nunique()
        ratio  = nuniq / n_rows
        dtype  = df[col].dtype
        is_num = pd.api.types.is_numeric_dtype(dtype)

        # -- 1. Temporal -------------------------------------------------------
        # Check temporal BEFORE quasi-ID so high-cardinality timestamp columns
        # (which are often nearly-unique) are not misclassified as quasi-IDs.
        is_temporal = bool(DATE_NAME_RE.search(col))
        if not is_temporal and not is_num:
            sample     = df[col].dropna().head(200)
            parse_rate = pd.to_datetime(sample, errors="coerce").notna().mean()
            is_temporal = parse_rate > 0.80
        if is_temporal:
            buckets["temporal"].append(col)
            continue

        # -- 2. Quasi-ID -------------------------------------------------------
        # Any column where almost every row has a distinct value is useless as
        # a predictive feature and should be flagged for dropping.
        # (Runs after temporal so high-cardinality timestamp columns are not
        #  incorrectly caught here first.)
        if ratio > QUASI_ID_RATIO:
            buckets["quasi_id"].append(col)
            continue
        # Numeric column with ID-like name and ratio > 0.5 is also quasi-ID
        if is_num and ratio > 0.5 and bool(ID_NAME_RE.search(col)):
            buckets["quasi_id"].append(col)
            continue

        # -- 3. Numeric-coded categorical --------------------------------------
        # Numeric storage but no arithmetic meaning (zip codes, broker IDs, ...).
        # Detected purely by column-name patterns to avoid misclassifying
        # legitimate integer-valued measurements like house_size or price.
        if is_num and bool(ID_NAME_RE.search(col)):
            buckets["numeric_coded_cat"].append(col)
            continue

        # -- 4. Discrete numeric -----------------------------------------------
        # Integer or half-step counts (bed=3, bath=2.5) with bounded range.
        if is_num:
            vals          = df[col].dropna()
            whole_or_half = ((vals * 2) % 1 == 0).all() if len(vals) > 0 else False
            if whole_or_half and nuniq <= DISCRETE_NUM_THRESH:
                buckets["discrete_numeric"].append(col)
                continue
            # Remaining numeric -> continuous
            buckets["continuous_numeric"].append(col)
            continue

        # -- 5 & 6. Categorical (string / object) ------------------------------
        if nuniq > NOMINAL_CAT_THRESH:
            buckets["high_card_cat"].append(col)
        else:
            buckets["nominal_cat"].append(col)

    return buckets


buckets = classify_features(df, target, n_rows)

# convenience aliases
continuous_numeric  = buckets["continuous_numeric"]
discrete_numeric    = buckets["discrete_numeric"]
numeric_coded_cat   = buckets["numeric_coded_cat"]
quasi_id_cols       = buckets["quasi_id"]
temporal_cols       = buckets["temporal"]
high_card_cat       = buckets["high_card_cat"]
nominal_cat         = buckets["nominal_cat"]

BUCKET_LABELS = {
    "quasi_id":           "Quasi-ID",
    "temporal":           "Temporal",
    "numeric_coded_cat":  "Numeric-Coded Cat",
    "discrete_numeric":   "Discrete Numeric",
    "continuous_numeric": "Continuous Numeric",
    "high_card_cat":      "High-Card Categorical",
    "nominal_cat":        "Nominal Categorical",
}

# -- Missing-value frame (used in S2 and S7) -----------------------------------
missing     = df.isnull().sum()
missing_pct = (missing / n_rows * 100).round(2)
missing_df  = pd.DataFrame({"Missing Count": missing, "Missing %": missing_pct})
missing_df  = missing_df[missing_df["Missing Count"] > 0].sort_values("Missing %", ascending=False)

# -- Markdown helpers ----------------------------------------------------------
def md_table(headers, rows):
    """Emit a GitHub-flavoured markdown table."""
    if not rows:
        return
    col_widths = [
        max(len(str(h)), max((len(str(r[i])) for r in rows), default=0))
        for i, h in enumerate(headers)
    ]
    def fmt_row(cells):
        return "| " + " | ".join(str(c).ljust(col_widths[i]) for i, c in enumerate(cells)) + " |"
    sep = "| " + " | ".join("-" * w for w in col_widths) + " |"
    print(fmt_row(headers))
    print(sep)
    for row in rows:
        print(fmt_row(row))
    print()

# ==============================================================================
# REPORT HEADER
# ==============================================================================
print(f"# Automated EDA Report\n")
print(f"**Dataset:** `{args.file}`  ")
print(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ")
print(f"**Target:** `{target if target else 'Not specified'}`\n")
print("---\n")

# ==============================================================================
# 1. DATASET HEALTH SUMMARY
# ==============================================================================
print("## 1. Dataset Health Summary\n")

# -- 1.1 Top-level overview ----------------------------------------------------
print("### 1.1 Overview\n")
md_table(
    ["Metric", "Value"],
    [
        ["Rows",                  f"{n_rows:,}"],
        ["Columns (total)",       str(n_cols)],
        ["Target column",         target if target else "Not specified"],
        ["Duplicate rows",        f"{df.duplicated().sum():,}"],
        ["Total missing values",  f"{df.isnull().sum().sum():,}"],
    ]
)

# -- 1.2 Semantic type taxonomy (Mermaid LR + companion table) -----------------
print("### 1.2 Semantic Feature Type Taxonomy\n")
# Use LR layout so node labels read horizontally and never overlap
print("```mermaid")
print("graph LR")
print('    A["All Columns"]')
print('    A --> T["Target"]')
print('    A --> B["Quasi-ID / Near-Unique<br/>recommend DROP"]')
print('    A --> C["Temporal<br/>parse as datetime"]')
print('    A --> D["Numeric"]')
print('    A --> E["Categorical"]')
print('    D --> D1["Continuous Numeric<br/>measurements: price, area"]')
print('    D --> D2["Discrete Numeric<br/>counts / ordinal: bed, bath"]')
print('    D --> D3["Numeric-Coded Categorical<br/>codes stored as numbers: zip, ID"]')
print('    E --> E1["Nominal Categorical<br/>low cardinality -- OHE ok"]')
print('    E --> E2["High-Cardinality Categorical<br/>target / frequency encoding"]')
print("```\n")

# Companion table: one row per leaf bucket
md_table(
    ["Semantic Bucket", "Storage dtype(s)", "Detection Rule", "Default Treatment"],
    [
        ["Target",                    "any",                 "User-specified --target column",                     "Model output -- excluded from feature lists"],
        ["Quasi-ID / Near-Unique",    "numeric or string",  "nuniq / n_rows > 0.90, or numeric ID-name + ratio > 0.50", "DROP -- no reusable predictive signal"],
        ["Temporal",                  "object or datetime", "Name contains date/time/year/month or 80%+ parseable", "pd.to_datetime(); extract year/month/day/elapsed"],
        ["Numeric-Coded Categorical", "float / int",        "Numeric dtype + ID/code/zip name pattern",           "Cast to string; target or frequency encode"],
        ["Discrete Numeric",         "float / int",        "Integer or half-step values; nuniq <= 200",           "Keep as ordinal integer; OrdinalEncoder if needed"],
        ["Continuous Numeric",        "float / int",        "Remaining numeric columns",                          "StandardScaler (linear) or raw (trees); log1p if skewed"],
        ["High-Card Categorical",     "object / category",  "String dtype; nuniq > 30",                           "Target encoding or frequency encoding"],
        ["Nominal Categorical",       "object / category",  "String dtype; nuniq <= 30",                          "One-hot encode (OHE)"],
    ]
)

# -- 1.3 Feature count per bucket (Mermaid pie + companion table) --------------
print("### 1.3 Feature Count by Semantic Bucket\n")
bucket_counts = [
    ("Continuous Num",    len(continuous_numeric)),
    ("Discrete Num",      len(discrete_numeric)),
    ("Numeric-Coded Cat", len(numeric_coded_cat)),
    ("Quasi-ID",          len(quasi_id_cols)),
    ("Temporal",          len(temporal_cols)),
    ("High-Card Cat",     len(high_card_cat)),
    ("Nominal Cat",       len(nominal_cat)),
]
total_feats = sum(v for _, v in bucket_counts)

# Pie chart avoids x-axis label overlap entirely
print("```mermaid")
print('pie title Feature Distribution by Semantic Type')
for lbl, cnt in bucket_counts:
    if cnt > 0:
        print(f'    "{lbl}" : {cnt}')
print("```\n")

# Companion count table
md_table(
    ["Semantic Bucket", "Count", "% of Features", "Columns"],
    [
        [lbl, str(cnt),
         f"{cnt/total_feats*100:.0f}%" if total_feats > 0 else "0%",
         ", ".join(f"`{c}`" for c in (
             continuous_numeric  if lbl == "Continuous Num"    else
             discrete_numeric    if lbl == "Discrete Num"      else
             numeric_coded_cat   if lbl == "Numeric-Coded Cat" else
             quasi_id_cols       if lbl == "Quasi-ID"          else
             temporal_cols       if lbl == "Temporal"          else
             high_card_cat       if lbl == "High-Card Cat"     else
             nominal_cat
         )) or "—"
        ]
        for lbl, cnt in bucket_counts
    ]
)

# -- 1.4 Full feature classification table -------------------------------------
print("### 1.4 Feature Classification Table\n")
feat_rows = []
if target:
    nu = df[target].nunique()
    sv = str(df[target].dropna().iloc[0]) if df[target].dropna().shape[0] > 0 else "N/A"
    feat_rows.append([f"**{target}**", str(df[target].dtype), f"{nu:,}", f"{nu/n_rows:.4f}", "**Target**", sv])
for bkey, cols_list in buckets.items():
    for col in cols_list:
        nu  = df[col].nunique()
        sv  = str(df[col].dropna().iloc[0]) if df[col].dropna().shape[0] > 0 else "N/A"
        feat_rows.append([col, str(df[col].dtype), f"{nu:,}", f"{nu/n_rows:.4f}", BUCKET_LABELS[bkey], sv])
md_table(["Column", "dtype", "Unique", "Unique/N", "Semantic Type", "Sample Value"], feat_rows)

# -- 1.5 Target distribution ---------------------------------------------------
if target:
    print("### 1.5 Target Distribution\n")
    n_unique_target = df[target].nunique()
    if n_unique_target <= 20:
        vc = df[target].value_counts(normalize=True) * 100
        md_table(["Class", "Proportion"], [[str(k), f"{v:.2f}%"] for k, v in vc.items()])
        if n_unique_target == 2:
            imb = vc.iloc[0] / vc.iloc[1]
            if imb > 1.5:
                print(f"> [!] **Class imbalance detected** -- ratio {imb:.2f}:1. Consider stratified splits or resampling.\n")
    else:
        desc = df[target].describe()
        md_table(["Statistic", "Value"], [[stat, f"{val:.4f}"] for stat, val in desc.items()])
        skew_t = df[target].skew()
        if abs(skew_t) > 1.0:
            direction = "right" if skew_t > 0 else "left"
            print(f"> [!] Target `{target}` is **{direction}-skewed** (skewness = {skew_t:.2f})."
                  f" Consider log-transforming before modeling.\n")

# ==============================================================================
# 2. DATA RISKS
# ==============================================================================
print("---\n")
print("## 2. Data Risks\n")

# -- 2.1 Missing values -------------------------------------------------------
print("### 2.1 Missing Values\n")
if missing_df.empty:
    print("> [OK] No missing values found.\n")
else:
    mrows = []
    for col, row in missing_df.iterrows():
        pct      = row["Missing %"]
        sem_type = next((BUCKET_LABELS[k] for k, v in buckets.items() if col in v),
                        "Target" if col == target else "Unknown")
        if pct > 50:
            risk, strategy = "HIGH",   "DROP column"
        elif pct > 20:
            risk, strategy = "MEDIUM", "Impute carefully / add missing-indicator column"
        elif df[col].dtype == object:
            risk, strategy = "LOW",    "Fill with mode"
        else:
            risk, strategy = "LOW",    "Fill with median"
        mrows.append([col, sem_type, f"{int(row['Missing Count']):,}", f"{pct:.1f}%", risk, strategy])
    md_table(
        ["Column", "Semantic Type", "Missing Count", "Missing %", "Risk", "Imputation Strategy"],
        mrows
    )

# -- 2.2 Quasi-ID columns -----------------------------------------------------
print("### 2.2 Quasi-ID / Near-Unique Columns\n")
if quasi_id_cols:
    qrows = []
    for col in quasi_id_cols:
        nu = df[col].nunique()
        qrows.append([col, str(df[col].dtype), f"{nu:,}", f"{nu/n_rows:.4f}",
                      "Recommend DROP -- near-unique per row, no reusable predictive signal"])
    md_table(["Column", "dtype", "Unique", "Unique/N", "Recommendation"], qrows)
else:
    print("> [OK] No quasi-ID columns detected.\n")

# -- 2.3 Numeric-coded categoricals -------------------------------------------
print("### 2.3 Numeric-Coded Categoricals\n")
if numeric_coded_cat:
    ncrows = []
    for col in numeric_coded_cat:
        ncrows.append([col, str(df[col].dtype), f"{df[col].nunique():,}",
                       "Stored as number but is a category/code -- do NOT use raw numeric value"])
    md_table(["Column", "dtype", "Unique Values", "Note"], ncrows)
else:
    print("> [OK] No numeric-coded categoricals detected.\n")

# -- 2.4 Temporal columns -----------------------------------------------------
print("### 2.4 Temporal Columns\n")
if temporal_cols:
    trows = []
    for col in temporal_cols:
        trows.append([col, str(df[col].dtype), f"{df[col].nunique():,}",
                      "Parse as datetime; extract year / month / day / elapsed features"])
    md_table(["Column", "dtype", "Unique", "Recommendation"], trows)
else:
    print("> [OK] No temporal columns detected.\n")

# -- 2.5 Constant / near-constant columns -------------------------------------
print("### 2.5 Constant / Near-Constant Columns\n")
const_cols = [col for col in df.columns if col != target and df[col].nunique() <= 1]
if const_cols:
    for col in const_cols:
        print(f"- [!] `{col}` is constant -- **drop it**.\n")
else:
    print("> [OK] No constant columns detected.\n")

# -- 2.6 High-cardinality categorical -----------------------------------------
print("### 2.6 High-Cardinality Categorical Columns\n")
if high_card_cat:
    hcrows = []
    for col in high_card_cat:
        nu    = df[col].nunique()
        ratio = nu / n_rows
        rec   = "Quasi-ID -- consider DROP" if ratio > 0.5 else "Target encoding or frequency encoding"
        hcrows.append([col, f"{nu:,}", f"{ratio:.4f}", rec])
    md_table(["Column", "Unique Values", "Unique/N", "Recommendation"], hcrows)
else:
    print("> [OK] No high-cardinality categorical columns detected.\n")

# ==============================================================================
# 3. FEATURE ENGINEERING SUGGESTIONS
# ==============================================================================
print("---\n")
print("## 3. Feature Engineering Suggestions\n")

# -- 3.1 Skewness -- continuous numeric only ------------------------------------
print("### 3.1 Skewness (Continuous Numeric Features Only)\n")
skew_rows = []
for col in continuous_numeric:
    skew = df[col].skew()
    if abs(skew) > 1.0:
        direction = "Right" if skew > 0 else "Left"
        skew_rows.append([col, f"{skew:.3f}", direction, "log1p or sqrt transform"])
if skew_rows:
    md_table(["Column", "Skewness", "Direction", "Suggested Action"], skew_rows)
else:
    print("> [OK] No highly-skewed continuous features (threshold |skew| > 1.0).\n")

# -- 3.2 Discrete numeric features --------------------------------------------
print("### 3.2 Discrete Numeric Features\n")
if discrete_numeric:
    drows = []
    for col in discrete_numeric:
        vals     = df[col].dropna()
        has_half = ((vals % 1) != 0).any()
        note     = ("Ordered numeric with half-step values (e.g. 0.5 increments); "
                    "keep as numeric by default -- optionally bin if domain logic suggests nonlinearity." if has_half
                    else "Ordered integer count; keep as numeric by default -- "
                         "optionally bin if domain logic suggests nonlinearity.")
        drows.append([col, f"{df[col].nunique()}", f"{df[col].min():.1f}", f"{df[col].max():.1f}", note])
    md_table(["Column", "Unique", "Min", "Max", "Note"], drows)
else:
    print("> No discrete numeric features detected.\n")

# -- 3.3 Encoding recommendations -- categorical features only -----------------
print("### 3.3 Encoding Recommendations (Categorical Features)\n")
enc_rows = []
for col in nominal_cat:
    nu = df[col].nunique()
    enc_rows.append([col, "Nominal Categorical", str(nu),
                     "One-hot encode (OHE)" if nu <= 15 else "One-hot or ordinal encode"])
for col in high_card_cat:
    nu = df[col].nunique()
    enc_rows.append([col, "High-Card Categorical", f"{nu:,}",
                     "Target encoding or frequency encoding -- OHE not recommended"])
if enc_rows:
    md_table(["Column", "Semantic Type", "Unique Values", "Recommendation"], enc_rows)
else:
    print("> No actionable categorical features detected.\n")

# Note: numeric-coded categoricals excluded from OHE/ordinal advice intentionally
if numeric_coded_cat:
    print(f"> **Note:** Numeric-coded categoricals "
          f"({', '.join(f'`{c}`' for c in numeric_coded_cat)}) are listed in S2.3 above "
          f"and must be re-typed to string before encoding.\n")

# -- 3.4 Temporal feature engineering -----------------------------------------
print("### 3.4 Temporal Feature Engineering\n")
if temporal_cols:
    for col in temporal_cols:
        print(f"- `{col}`: Parse with `pd.to_datetime()` then extract "
              f"`{col}_year`, `{col}_month`, `{col}_day`, `{col}_dayofweek`, "
              f"`days_since_{col}` (elapsed-time feature).")
    print()
else:
    print("> No temporal features detected.\n")

# -- 3.5 Binary flags inside numeric features ----------------------------------
print("### 3.5 Binary-Valued Numeric Features\n")
bin_cols = [col for col in continuous_numeric + discrete_numeric if df[col].nunique() == 2]
if bin_cols:
    for col in bin_cols:
        print(f"- `{col}` has only 2 unique values -> treat as binary flag.")
    print()
else:
    print("> No binary-valued numeric features detected.\n")

# ==============================================================================
# 4. MODELING STRATEGY
# ==============================================================================
print("---\n")
print("## 4. Modeling Strategy\n")

if target:
    _target_is_numeric_m = pd.api.types.is_numeric_dtype(df[target].dtype)
    n_unique_target      = df[target].nunique()
    _is_clf_m            = (not _target_is_numeric_m) or (n_unique_target <= 20)
    if _is_clf_m and n_unique_target == 2:
        task   = "Binary Classification"
        models = ["Logistic Regression (baseline)", "Random Forest Classifier", "XGBoost / LightGBM"]
        metric = "ROC-AUC, F1, Accuracy"
    elif _is_clf_m:
        task   = "Multi-class Classification"
        models = ["Softmax Regression (baseline)", "Random Forest Classifier", "XGBoost / LightGBM"]
        metric = "Accuracy, Macro-F1, Confusion Matrix"
    else:
        task   = "Regression"
        models = ["Linear Regression (baseline)", "Random Forest Regressor", "XGBoost Regressor"]
        metric = "RMSE, MAE, R2"
else:
    task, models, metric = "Unknown -- specify `--target`", ["N/A"], "N/A"

md_table(
    ["Property", "Value"],
    [
        ["Inferred Task",    task],
        ["Primary Metrics",  metric],
        ["Dataset Size",     f"{n_rows:,} rows"],
        ["Recommendation",   "Regularized models + cross-validation"],
    ]
)
print("**Recommended model progression:**\n")
for i, m in enumerate(models, 1):
    print(f"{i}. {m}")
print()

# ==============================================================================
# 5. VALIDATION PLAN
# ==============================================================================
print("---\n")
print("## 5. Validation Plan\n")

# Determine task type from target dtype + cardinality, not cardinality alone.
# A numeric target with many unique values is regression even if nuniq <= 20 on a
# small dataset. A non-numeric target (string/bool/category) is always classification.
# Note: "numeric + nuniq <= 20 -> classification" is a heuristic rule of thumb.
# It works well in practice but is not a universal truth -- a domain expert may
# override this for datasets with discretised numeric targets.
if target:
    _target_is_numeric = pd.api.types.is_numeric_dtype(df[target].dtype)
    _nuniq_target      = df[target].nunique()
    # Classification: non-numeric target OR very low cardinality numeric (<=20)
    # Regression: numeric target with more than 20 distinct values
    _is_clf = (not _target_is_numeric) or (_target_is_numeric and _nuniq_target <= 20)
else:
    _is_clf = False

cv_strategy  = "Stratified K-Fold Cross-Validation (k = 5)" if _is_clf else "K-Fold Cross-Validation (k = 5)"
holdout_note = ("Optional 80/20 stratified split for pre-submission validation"
                if _is_clf else
                "Optional random 80/20 split for pre-submission validation (no stratification needed for regression)")

vrows = [["Strategy", cv_strategy]]
if target and _is_clf and _nuniq_target == 2:
    # ROC-AUC is preferred primary metric for binary -- robust to imbalance
    vrows += [["Primary Metric", "ROC-AUC"], ["Secondary Metrics", "F1, Accuracy, Confusion Matrix"]]
elif target and _is_clf:
    vrows += [["Primary Metric", "Macro-F1"], ["Secondary Metrics", "Accuracy, Confusion Matrix"]]
elif target:
    vrows += [["Primary Metric", "RMSE / MAE"], ["Secondary Metrics", "R2, MAPE"]]
vrows += [
    ["Holdout Split", holdout_note],
    ["Key Rule",      "Fit ALL transformers (scalers, imputers, encoders) on TRAIN fold only -- never on validation or test data"],
]
md_table(["Property", "Detail"], vrows)

# ==============================================================================
# 6. TRANSFORMATION RECOMMENDATIONS
# ==============================================================================
print("---\n")
print("## 6. Transformation Recommendations\n")

trans_rows = []
if target:
    skew_t = df[target].skew()
    trec   = (f"Consider log1p (skewness = {skew_t:.2f})" if abs(skew_t) > 1.0
              else "No transformation required")
    trans_rows.append([f"**{target}**", "**Target**", trec])

for col in continuous_numeric:
    skew = df[col].skew()
    if df[col].nunique() == 2:
        rec = "Binary flag -- keep as-is"
    elif abs(skew) > 1.0:
        rec = "log1p transform (linear models); raw OK for trees"
    else:
        rec = "StandardScaler (linear models); raw (trees)"
    trans_rows.append([col, "Continuous Numeric", rec])

for col in discrete_numeric:
    trans_rows.append([col, "Discrete Numeric",
                       "Keep as ordered numeric by default; optionally bin if domain logic suggests nonlinearity"])

for col in numeric_coded_cat:
    trans_rows.append([col, "Numeric-Coded Cat",
                       "Cast to string; apply target or frequency encoding -- do NOT use raw number"])

for col in quasi_id_cols:
    trans_rows.append([col, "Quasi-ID", "[!] DROP -- near-unique per row, no reusable signal"])

for col in temporal_cols:
    trans_rows.append([col, "Temporal",
                       "Parse datetime -> extract year/month/day/elapsed; drop raw string column"])

for col in nominal_cat:
    nu  = df[col].nunique()
    rec = f"One-hot encode ({nu} dummies)" if nu <= 15 else f"OHE or ordinal encode ({nu} categories)"
    trans_rows.append([col, "Nominal Categorical", rec])

for col in high_card_cat:
    nu = df[col].nunique()
    trans_rows.append([col, "High-Card Categorical",
                       f"Target or frequency encoding ({nu:,} categories -- OHE not recommended)"])

md_table(["Column", "Semantic Type", "Recommendation"], trans_rows)

# ==============================================================================
# 7. POTENTIAL PERFORMANCE BOTTLENECKS
# ==============================================================================
print("---\n")
print("## 7. Potential Performance Bottlenecks\n")

bottlenecks = []

# Outliers via IQR -- continuous numeric ONLY (quasi-IDs and codes excluded)
for col in continuous_numeric:
    Q1  = df[col].quantile(0.25)
    Q3  = df[col].quantile(0.75)
    IQR = Q3 - Q1
    if IQR == 0:
        continue
    n_out = ((df[col] < Q1 - 1.5 * IQR) | (df[col] > Q3 + 1.5 * IQR)).sum()
    if n_out > 0:
        pct = round(n_out / n_rows * 100, 1)
        bottlenecks.append(["OUTLIER", col, f"{n_out:,} ({pct}%)",
                             "Distorts linear models -- apply log1p or clip at IQR fence values"])

# Heavy missingness
for col, row in missing_df.iterrows():
    if row["Missing %"] > 20:
        bottlenecks.append(["MISSING", col, f"{row['Missing %']:.1f}%",
                             "High missingness -- single-value imputation adds noise; consider model-based imputation"])

# Class imbalance
if target and df[target].nunique() == 2:
    vc = df[target].value_counts(normalize=True) * 100
    if vc.iloc[0] / vc.iloc[1] > 1.5:
        bottlenecks.append(["IMBALANCE", target, f"{vc.iloc[0]:.1f}% vs {vc.iloc[1]:.1f}%",
                             "Use F1/AUC over raw accuracy; consider SMOTE or class weights"])

# Multicollinearity -- continuous numeric ONLY
if len(continuous_numeric) >= 2:
    corr  = df[continuous_numeric].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    for col_a in upper.columns:
        for col_b in upper.index:
            val = upper.loc[col_b, col_a]
            if pd.notna(val) and val > 0.85:
                bottlenecks.append(["MULTICOLLINEAR", f"{col_a} & {col_b}", f"r = {val:.2f}",
                                     "Drop one for linear models; or use PCA / VIF analysis"])

# Small dataset
if n_rows < 5000:
    bottlenecks.append(["SMALL DATA", "Dataset", f"{n_rows:,} rows",
                         "Use k-fold CV; avoid complex unregularized models"])

if bottlenecks:
    md_table(["Type", "Column / Detail", "Magnitude", "Recommendation"], bottlenecks)
else:
    print("> [OK] No major bottlenecks detected.\n")

# ==============================================================================
# 8. FEATURE USEFULNESS FOR TARGET (Q1)
# ==============================================================================
print("---\n")
print("## 8. Feature Usefulness Analysis (Q1)\n")
print("> Covers: continuous vs categorical feature classification + evidence-based"
      " usefulness for predicting the target.\n")

CORR_USEFUL         = 0.10   # |r| >= this -> useful
CORR_MARGINAL       = 0.05   # |r| in [0.05, 0.10) -> marginal
GROUP_VAR_USEFUL    = 0.10   # eta^2 ratio >= this -> useful

usefulness_rows = []   # accumulated for master table in 8.4

if target:
    # ---- 8.1 Numeric features: Pearson + Spearman correlation ---------------
    print("### 8.1 Numeric Features vs Target (Pearson & Spearman)\n")
    corr_rows = []
    for col in continuous_numeric + discrete_numeric:
        both    = df[[col, target]].dropna()
        if len(both) < 10:
            continue
        pearson  = both[col].corr(both[target], method="pearson")
        # Spearman via rank correlation (avoids scipy dependency)
        spearman = both[col].rank().corr(both[target].rank(), method="pearson")
        abs_p    = abs(pearson)
        sem_type = "Continuous Numeric" if col in continuous_numeric else "Discrete Numeric"
        if abs_p >= CORR_USEFUL:
            verdict, reason = "USEFUL",   f"|r_pearson|={abs_p:.3f} -- meaningful linear relationship"
        elif abs_p >= CORR_MARGINAL:
            verdict, reason = "MARGINAL", f"|r_pearson|={abs_p:.3f} -- weak linear; check nonlinear"
        else:
            verdict, reason = "WEAK",     f"|r_pearson|={abs_p:.3f} -- little linear signal"
        corr_rows.append([col, sem_type, f"{pearson:.3f}", f"{spearman:.3f}", verdict, reason])
        usefulness_rows.append([col, sem_type, verdict, reason])
    if corr_rows:
        md_table(["Column", "Semantic Type", "Pearson r", "Spearman r", "Verdict", "Reason"], corr_rows)
    else:
        print("> No numeric features to correlate.\n")

    # ---- 8.2 Categorical features: group-mean price analysis ----------------
    print("### 8.2 Categorical Features vs Target (Group-Mean Analysis)\n")
    cat_u_rows = []
    for col in nominal_cat + high_card_cat + numeric_coded_cat:
        both = df[[col, target]].dropna()
        if len(both) < 10:
            continue
        overall_var   = both[target].var()
        group_medians = both.groupby(col)[target].median()
        grp_var       = group_medians.var()
        eta_sq        = grp_var / overall_var if overall_var > 0 else 0
        n_groups      = both[col].nunique()
        price_spread  = group_medians.max() - group_medians.min() if len(group_medians) > 1 else 0
        sem_type      = BUCKET_LABELS.get(
            next((k for k, v in buckets.items() if col in v), ""), "Unknown")
        if eta_sq >= GROUP_VAR_USEFUL:
            verdict = "USEFUL"
            reason  = f"High between-group variance (eta^2={eta_sq:.3f}); median price spread={price_spread:,.0f}"
        elif eta_sq >= 0.01:
            verdict = "MARGINAL"
            reason  = f"Moderate group variance (eta^2={eta_sq:.3f}); {n_groups} groups"
        else:
            verdict = "WEAK"
            reason  = f"Little group price variation (eta^2={eta_sq:.3f})"
        cat_u_rows.append([col, sem_type, str(n_groups), f"{eta_sq:.4f}",
                           f"{price_spread:,.0f}", verdict, reason])
        usefulness_rows.append([col, sem_type, verdict, reason])
    if cat_u_rows:
        md_table(["Column", "Semantic Type", "Groups", "eta^2",
                  "Median Price Spread (max-min)", "Verdict", "Reason"], cat_u_rows)
    else:
        print("> No categorical features available for group analysis.\n")

    # ---- 8.3 Non-predictive features ----------------------------------------
    print("### 8.3 Non-Predictive Features\n")
    np_rows = []
    for col in quasi_id_cols:
        np_rows.append([col, "Quasi-ID", "NOT USEFUL",
                        "Near-unique per row -- identifier, not a learnable pattern"])
    for col in temporal_cols:
        np_rows.append([col, "Temporal", "NEEDS ENGINEERING",
                        "Raw date string is not useful; extract year/month/elapsed features"])
    if np_rows:
        md_table(["Column", "Semantic Type", "Verdict", "Reason"], np_rows)
        usefulness_rows.extend(np_rows)
    else:
        print("> No quasi-ID or temporal features.\n")

    # ---- 8.4 Master summary -------------------------------------------------
    print("### 8.4 Master Feature Usefulness Summary\n")
    if usefulness_rows:
        md_table(["Column", "Semantic Type", "Verdict", "Reason"], usefulness_rows)
    else:
        print("> No features evaluated.\n")
else:
    print("> Target not specified -- skipping feature usefulness analysis.\n")

# ==============================================================================
# 9. DISTRIBUTION ANALYSIS & WRANGLING PLAN (Q2)
# ==============================================================================
print("---\n")
print("## 9. Distribution Analysis and Wrangling Plan (Q2)\n")
print("> Per-feature distribution stats and recommended treatments before modeling.\n")

# ---- 9.1 Target distribution ------------------------------------------------
if target:
    print("### 9.1 Target Distribution\n")
    t           = df[target].dropna()
    Q1_t, Q3_t = t.quantile(0.25), t.quantile(0.75)
    IQR_t       = Q3_t - Q1_t
    n_out_t     = int(((t < Q1_t - 1.5*IQR_t) | (t > Q3_t + 1.5*IQR_t)).sum())
    skew_t      = t.skew()
    md_table(
        ["Statistic", "Value"],
        [
            ["Mean",           f"{t.mean():,.2f}"],
            ["Median",         f"{t.median():,.2f}"],
            ["Std",            f"{t.std():,.2f}"],
            ["Min",            f"{t.min():,.2f}"],
            ["Max",            f"{t.max():,.2f}"],
            ["Q1",             f"{Q1_t:,.2f}"],
            ["Q3",             f"{Q3_t:,.2f}"],
            ["IQR",            f"{IQR_t:,.2f}"],
            ["Skewness",       f"{skew_t:.3f}"],
            ["Kurtosis",       f"{t.kurtosis():.3f}"],
            ["Outliers (IQR)", f"{n_out_t:,} ({n_out_t/len(t)*100:.1f}%)"],
        ]
    )
    if abs(skew_t) > 1.0:
        direction = "right" if skew_t > 0 else "left"
        print(f"> [!] Target is strongly {direction}-skewed (skewness={skew_t:.2f})."
              f" Consider np.log1p() transform of target before fitting linear models.\n")

# ---- 9.2 Predictor distribution stats + treatment per feature ---------------
print("### 9.2 Predictor Distribution Stats and Wrangling Treatments\n")
dist_rows = []
for col in continuous_numeric + discrete_numeric:
    s           = df[col].dropna()
    if len(s) == 0:
        continue
    skew_c      = s.skew()
    Q1_c, Q3_c = s.quantile(0.25), s.quantile(0.75)
    IQR_c       = Q3_c - Q1_c
    n_out_c     = 0 if IQR_c == 0 else int(
        ((s < Q1_c - 1.5*IQR_c) | (s > Q3_c + 1.5*IQR_c)).sum())
    miss_pct    = df[col].isnull().mean() * 100
    sem_type    = "Continuous" if col in continuous_numeric else "Discrete"
    treatments  = []
    if miss_pct > 0:
        fill = "mode" if sem_type == "Discrete" else "median"
        treatments.append(f"Impute {miss_pct:.1f}% missing -> {fill}")
    if abs(skew_c) > 1.0:
        treatments.append(f"log1p (skew={skew_c:.2f})")
    if n_out_c > 0:
        treatments.append(f"Clip {n_out_c:,} outliers ({n_out_c/len(s)*100:.1f}%)")
    if not treatments:
        treatments.append("No special treatment needed")
    dist_rows.append([col, sem_type, f"{s.mean():.2f}", f"{s.median():.2f}",
                      f"{skew_c:.2f}", f"{n_out_c:,}", f"{miss_pct:.1f}%",
                      "; ".join(treatments)])
for col in nominal_cat + high_card_cat:
    miss_pct = df[col].isnull().mean() * 100
    nu       = df[col].nunique()
    sem_type = "Nominal Cat" if col in nominal_cat else "High-Card Cat"
    treatments = []
    if miss_pct > 0:
        treatments.append(f"Fill {miss_pct:.1f}% missing -> mode or 'Unknown'")
    if nu > NOMINAL_CAT_THRESH:
        treatments.append(f"High cardinality ({nu} cats) -> target/freq encode or group rare")
    if not treatments:
        treatments.append("OneHotEncode")
    dist_rows.append([col, sem_type, "N/A", "N/A", "N/A", "N/A",
                      f"{miss_pct:.1f}%", "; ".join(treatments)])
if dist_rows:
    md_table(["Column", "Type", "Mean", "Median", "Skewness",
              "Outliers", "Missing%", "Treatment"], dist_rows)

# ---- 9.3 Wrangling checklist ------------------------------------------------
print("### 9.3 Wrangling Checklist\n")
skewed_cont = [c for c in continuous_numeric if abs(df[c].dropna().skew()) > 1.0]
if target and abs(df[target].dropna().skew()) > 1.0:
    print(f"- Apply `np.log1p()` to target `{target}` before fitting linear models"
          f" (reverse with `np.expm1()` for predictions)")
if skewed_cont:
    print(f"- Apply `np.log1p()` to skewed continuous features:"
          f" {', '.join(f'`{c}`' for c in skewed_cont)}")
missing_feats = [c for c in df.columns if c != target and df[c].isnull().any()]
if missing_feats:
    print(f"- Impute missing values in: {', '.join(f'`{c}`' for c in missing_feats)}")
if quasi_id_cols:
    print(f"- Drop quasi-ID columns before modeling:"
          f" {', '.join(f'`{c}`' for c in quasi_id_cols)}")
if temporal_cols:
    print(f"- Parse and engineer temporal features:"
          f" {', '.join(f'`{c}`' for c in temporal_cols)}")
if numeric_coded_cat:
    print(f"- Cast numeric-coded categoricals to string before encoding:"
          f" {', '.join(f'`{c}`' for c in numeric_coded_cat)}")
print()

# ==============================================================================
# 10. TRAIN / TEST SPLIT RECOMMENDATION (Q3)
# ==============================================================================
print("---\n")
print("## 10. Train / Test Split Recommendation (Q3)\n")

_is_regression = target and not _is_clf

_stratify_param = "None (regression -- continuous target; stratify not applicable)" \
    if _is_regression else "y (preserves class proportion in train and test)"
_stratify_code  = "    # stratify not used for regression -- target is continuous\n" \
    if _is_regression else "    stratify=y,\n"
_cv_note = ("Use `KFold(n_splits=5)` for this regression task."
            " Stratified K-Fold is for classification only."
            if _is_regression else
            "Use `StratifiedKFold(n_splits=5)` for this classification task.")

_tgt  = target if target else "target"
_split_code = (
    "from sklearn.model_selection import train_test_split\n\n"
    f"X = df.drop(columns=['{_tgt}'])\n"
    f"y = df['{_tgt}']\n\n"
    "X_train, X_test, y_train, y_test = train_test_split(\n"
    "    X, y,\n"
    "    test_size=0.20,\n"
    "    random_state=42,\n"
    + _stratify_code +
    ")"
)

md_table(
    ["Parameter", "Value", "Justification"],
    [
        ["test_size",   "0.20 (80/20 split)",
         "Sufficient training data while keeping a representative held-out evaluation set"],
        ["random_state", "42",
         "Ensures reproducibility across runs and team members"],
        ["stratify",    _stratify_param,
         "Kept None for regression (continuous target has no classes to stratify)"],
        ["shuffle",     "True (default)",
         "Randomises row order before splitting to avoid ordering bias in the data"],
    ]
)
print("**Recommended code:**\n")
print("```python")
print(_split_code)
print("```\n")
print(f"> **Cross-validation note:** {_cv_note}\n")

# ==============================================================================
# 11. MISSING VALUES IN USEFUL FEATURES + IMPUTATION STRATEGY (Q4)
# ==============================================================================
print("---\n")
print("## 11. Missing Values Strategy for Useful Features (Q4)\n")

# Useful features = not flagged WEAK / NOT USEFUL, not quasi-ID
useful_cols = [r[0] for r in usefulness_rows
               if r[2] not in ("WEAK", "NOT USEFUL") and r[0] not in quasi_id_cols]

q4_rows = []
for col in useful_cols:
    miss_cnt = int(df[col].isnull().sum())
    if miss_cnt == 0:
        continue
    miss_pct = miss_cnt / n_rows * 100
    sem_type = BUCKET_LABELS.get(
        next((k for k, v in buckets.items() if col in v), ""), "Unknown")
    if miss_pct > 50:
        action = "DROP column"
        strat  = ">50% missing -- imputation would introduce too much noise"
    elif miss_pct > 20:
        action = "Impute + indicator"
        strat  = f"Median fill + add binary `{col}_was_missing` flag"
    elif df[col].dtype == object:
        action = "Impute"
        strat  = "Mode or constant 'Unknown'"
    else:
        action = "Impute"
        strat  = "Median (robust to outliers/skew)"
    q4_rows.append([col, sem_type, f"{miss_cnt:,}", f"{miss_pct:.1f}%", action, strat])

if q4_rows:
    md_table(["Column", "Semantic Type", "Missing Count", "Missing%", "Action", "Strategy"], q4_rows)
    print("> **Rule:** Fit imputers on X_train only (`fit` on X_train, `transform` on X_test)."
          " Never compute fill values from the full dataset -- that is data leakage.\n")
else:
    print("> [OK] No missing values detected in useful features -- no imputation required.\n")

# ==============================================================================
# 12. PIPELINE BLUEPRINT (Q5)
# ==============================================================================
print("---\n")
print("## 12. Pipeline Blueprint and Model Comparison (Q5)\n")
print("> Recommended ColumnTransformer + Pipeline structure for this dataset.\n")

# ---- 12.1 ColumnTransformer steps -------------------------------------------
print("### 12.1 ColumnTransformer Steps\n")
ct_rows = []
skewed_cont_feats = [c for c in continuous_numeric if abs(df[c].dropna().skew()) > 1.0]
normal_cont_feats = [c for c in continuous_numeric if c not in skewed_cont_feats]
if skewed_cont_feats:
    ct_rows.append(["cont_skewed", str(skewed_cont_feats),
                    "SimpleImputer(strategy='median') -> FunctionTransformer(np.log1p)"
                    " -> StandardScaler"])
if normal_cont_feats:
    ct_rows.append(["cont_normal", str(normal_cont_feats),
                    "SimpleImputer(strategy='median') -> StandardScaler"])
if discrete_numeric:
    ct_rows.append(["discrete", str(discrete_numeric),
                    "SimpleImputer(strategy='most_frequent') -> keep as numeric"
                    " (pass-through or OrdinalEncoder)"])
if nominal_cat:
    ct_rows.append(["nominal_cat", str(nominal_cat),
                    "SimpleImputer(strategy='most_frequent')"
                    " -> OneHotEncoder(handle_unknown='ignore', sparse_output=False)"])
if high_card_cat:
    ct_rows.append(["high_card_cat", str(high_card_cat),
                    "SimpleImputer(strategy='most_frequent')"
                    " -> TargetEncoder (or OrdinalEncoder as fallback)"])
if numeric_coded_cat:
    ct_rows.append(["numeric_coded_cat", str(numeric_coded_cat),
                    "Cast to str -> SimpleImputer(strategy='most_frequent')"
                    " -> TargetEncoder"])
if quasi_id_cols:
    ct_rows.append(["quasi_id", str(quasi_id_cols),
                    "DROP -- do not include in ColumnTransformer"])
if temporal_cols:
    ct_rows.append(["temporal", str(temporal_cols),
                    "Engineer year/month/elapsed BEFORE pipeline, then treat as numeric"])
if ct_rows:
    md_table(["Step Name", "Columns", "Transformers"], ct_rows)

# ---- 12.2 Model comparison table -------------------------------------------
print("### 12.2 Linear Model vs Decision Tree: Expected Behaviour\n")
if _is_regression:
    md_table(
        ["Model", "Key Default Params", "Strengths", "Weaknesses", "Eval Metrics"],
        [
            ["LinearRegression",
             "fit_intercept=True, normalize=False",
             "Fast, interpretable, coefficients show feature importance",
             "Assumes linearity; sensitive to outliers; log1p on skewed features is critical",
             "RMSE, MAE, R2"],
            ["DecisionTreeRegressor",
             "max_depth=None, min_samples_split=2",
             "Handles nonlinear relationships; no feature scaling required",
             "Overfits with default params (unlimited depth); high variance",
             "RMSE, MAE, R2"],
        ]
    )
else:
    md_table(
        ["Model", "Key Default Params", "Strengths", "Weaknesses", "Eval Metrics"],
        [
            ["LogisticRegression",
             "C=1.0, max_iter=1000, solver='lbfgs'",
             "Fast, interpretable, strong baseline for linear boundaries",
             "Assumes linear decision boundary; scale-sensitive",
             "ROC-AUC, F1, Accuracy"],
            ["DecisionTreeClassifier",
             "max_depth=None, min_samples_split=2",
             "Captures nonlinear boundaries; no scaling needed",
             "Overfits easily with default params; high variance",
             "ROC-AUC, F1, Accuracy"],
        ]
    )

# ---- 12.3 Post-fit evaluation checklist ------------------------------------
print("### 12.3 Evaluation Checklist\n")
_metric = "RMSE and R2" if _is_regression else "ROC-AUC and F1"
for item in [
    "Fit the full pipeline on X_train only -- never on X_test",
    "Use pipeline.predict(X_test) to evaluate on held-out data",
    f"Compare {_metric} for both models",
    "Check residual plot (LR) or feature importances (DT) to validate model behaviour",
    "If LR performs much worse than DT: check for nonlinearity; apply log transforms",
]:
    print(f"- {item}")
print()

# ==============================================================================
# 13. FEATURE SCALING COMPARISON (Q6)
# ==============================================================================
print("---\n")
print("## 13. Feature Scaling Comparison (Q6)\n")
print("> Compares StandardScaler, MinMaxScaler, and RobustScaler on two"
      " representative columns (one skewed, one near-normal).\n")

# Pick columns: most-skewed continuous + least-skewed continuous or discrete
skew_cont_ranked = sorted(
    [(c, abs(df[c].dropna().skew())) for c in continuous_numeric],
    key=lambda x: x[1], reverse=True
)
least_skewed_pool = [
    (c, abs(df[c].dropna().skew()))
    for c in continuous_numeric + discrete_numeric
    if c not in [x[0] for x in skew_cont_ranked[:1]]
]
least_skewed_pool.sort(key=lambda x: x[1])

scale_cols = []
if skew_cont_ranked:
    scale_cols.append(skew_cont_ranked[0][0])
if least_skewed_pool:
    scale_cols.append(least_skewed_pool[0][0])
scale_cols = list(dict.fromkeys(scale_cols))[:2]  # deduplicate + cap at 2

print(f"**Columns selected:** {', '.join(f'`{c}`' for c in scale_cols)}\n")
print("Rationale: the most-skewed column and the nearest-to-normal column best"
      " illustrate how each scaler behaves differently across distributions.\n")

if scale_cols:
    from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

    # ---- 13.1 Pre-scaling stats -------------------------------------------
    print("### 13.1 Pre-Scaling Distribution Stats\n")
    pre_rows = []
    for col in scale_cols:
        s = df[col].dropna()
        pre_rows.append([col, f"{s.mean():.4f}", f"{s.std():.4f}",
                         f"{s.min():.4f}", f"{s.max():.4f}", f"{s.skew():.3f}"])
    md_table(["Column", "Mean", "Std", "Min", "Max", "Skewness"], pre_rows)

    # ---- 13.2 Post-scaling stats ------------------------------------------
    print("### 13.2 Post-Scaling Stats\n")
    print("> Note: scalers fitted on full column for illustration only."
          " In practice, fit on X_train and transform X_test.\n")
    scaler_classes = [
        ("StandardScaler", StandardScaler()),
        ("MinMaxScaler",   MinMaxScaler()),
        ("RobustScaler",   RobustScaler()),
    ]
    post_rows = []
    import numpy as _np
    for col in scale_cols:
        arr = df[col].dropna().values.reshape(-1, 1)
        for sname, scaler in scaler_classes:
            scaled = scaler.fit_transform(arr).flatten()
            post_rows.append([col, sname,
                               f"{scaled.mean():.4f}", f"{scaled.std():.4f}",
                               f"{scaled.min():.4f}", f"{scaled.max():.4f}",
                               f"{_np.median(scaled):.4f}"])
    md_table(["Column", "Scaler", "Mean", "Std", "Min", "Max", "Median"], post_rows)

    # ---- 13.3 Scaler behaviour summary ------------------------------------
    print("### 13.3 Scaler Behaviour Summary\n")
    md_table(
        ["Scaler", "Centers at", "Unit of Scale", "Outlier Sensitivity", "Best Use Case"],
        [
            ["StandardScaler",
             "mean = 0",
             "std = 1 (unit variance)",
             "HIGH -- outliers shift mean and inflate std; scaled range is unbounded",
             "Normally distributed features; linear/logistic regression, SVM, PCA"],
            ["MinMaxScaler",
             "min = 0",
             "max = 1 (range [0, 1])",
             "VERY HIGH -- one extreme outlier compresses all other values into a narrow band",
             "Neural networks; features with a known bounded range and no outliers"],
            ["RobustScaler",
             "median = 0",
             "IQR = 1",
             "LOW -- uses median and IQR, so extreme outliers have little effect",
             "Skewed data or data with significant outliers (e.g. price, acre_lot)"],
        ]
    )

    # ---- 13.4 Recommendation for this dataset ----------------------------
    if skew_cont_ranked:
        most_skewed = skew_cont_ranked[0][0]
        print(f"> **Recommendation for this dataset:** Use `RobustScaler` on"
              f" skewed continuous features (e.g. `{most_skewed}`)."
              f" Use `StandardScaler` on near-normal numeric features."
              f" Avoid `MinMaxScaler` on this dataset -- most numeric columns"
              f" contain extreme outliers that would compress the useful range.\n")
else:
    print("> No continuous numeric columns available for scaling comparison.\n")

# -- Footer --------------------------------------------------------------------
print("---\n")
print(f"*Report generated by `eda_report.py` -- {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n")

# -- Close file stream ---------------------------------------------------------
sys.stdout = sys.__stdout__
_file_stream.close()
print(f"\n[OK] Report saved to: {output_file}")
