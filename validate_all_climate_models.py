
import os
import json
import re
import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support
)


# ==========================================================
# 1. PROJECT PATHS
# ==========================================================

BASE_DIR = (
    r"D:\old\application related\Study Materials"
    r"\PythonProject\climate_dataset"
)

INPUT_CSV = os.path.join(
    BASE_DIR,
    "climate_image_analysis_lfm25vl.csv"
)

OUTPUT_EXCEL = os.path.join(
    BASE_DIR,
    "climate_all_models_validation.xlsx"
)


# ==========================================================
# 2. LOAD DATASET
# ==========================================================

print("\nLoading complete model dataset...")

if not os.path.exists(INPUT_CSV):
    raise FileNotFoundError(
        f"Cannot find input CSV:\n{INPUT_CSV}"
    )

df = pd.read_csv(
    INPUT_CSV,
    encoding="utf-8-sig"
)

print("Images loaded:", len(df))
print("\nAvailable columns:")

for column in df.columns:
    print(" -", column)


# ==========================================================
# 3. FIND COLUMNS AUTOMATICALLY
# ==========================================================

def find_column(candidates=None, contains=None):

    candidates = candidates or []

    for candidate in candidates:
        if candidate in df.columns:
            return candidate

    if contains:
        for column in df.columns:
            if all(
                word.lower() in column.lower()
                for word in contains
            ):
                return column

    return None


filename_col = find_column(
    ["image_filename"]
)

clip_theme_col = find_column(
    ["predicted_theme"]
)

clip_score_col = find_column(
    ["confidence_score"]
)

clip_top3_col = find_column(
    ["top_3_predictions"]
)

blip_caption_col = find_column(
    ["generated_caption"]
)

blip_score_col = find_column(
    ["blip_average_token_probability"]
)

openclip_tag_col = find_column(
    ["librephotos_openclip_top_tag"],
    contains=["librephotos", "top_tag"]
)

openclip_top5_col = find_column(
    ["librephotos_openclip_top5"],
    contains=["librephotos", "top5"]
)

openclip_score_col = find_column(
    ["librephotos_openclip_score"],
    contains=["librephotos", "score"]
)

lfm_caption_col = find_column(
    ["lfm25_vl_caption"]
)


if filename_col is None:
    raise ValueError(
        "Missing image_filename column."
    )

if clip_theme_col is None:
    raise ValueError(
        "Missing predicted_theme column."
    )

if clip_score_col is None:
    raise ValueError(
        "Missing confidence_score column."
    )

if blip_caption_col is None:
    raise ValueError(
        "Missing generated_caption column."
    )

if lfm_caption_col is None:
    raise ValueError(
        "Missing lfm25_vl_caption column."
    )


print("\nDetected model columns:")
print("CLIP theme:", clip_theme_col)
print("CLIP score:", clip_score_col)
print("CLIP top 3:", clip_top3_col)
print("BLIP caption:", blip_caption_col)
print("BLIP token probability:", blip_score_col)
print("OpenCLIP top tag:", openclip_tag_col)
print("OpenCLIP top 5:", openclip_top5_col)
print("OpenCLIP score:", openclip_score_col)
print("LFM caption:", lfm_caption_col)


# ==========================================================
# 4. PARSE MODEL JSON OUTPUTS
# ==========================================================

def parse_json(value):

    if pd.isna(value):
        return []

    try:

        result = json.loads(str(value))

        if isinstance(result, list):
            return result

        return []

    except Exception:
        return []


def get_top_item(value, tag_keys):

    items = parse_json(value)

    if not items:
        return None, np.nan

    first = items[0]

    if not isinstance(first, dict):
        return None, np.nan

    tag = None

    for key in tag_keys:
        if key in first:
            tag = first[key]
            break

    score = first.get("score", np.nan)

    try:
        score = float(score)
    except (TypeError, ValueError):
        score = np.nan

    return tag, score


def get_top_tags(value, tag_keys):

    items = parse_json(value)

    tags = []

    for item in items:

        if not isinstance(item, dict):
            continue

        for key in tag_keys:

            if key in item:
                tags.append(str(item[key]))
                break

    return tags


# ==========================================================
# 5. CREATE UNIFIED MODEL COMPARISON
# ==========================================================

print("\nPreparing model comparison...")

comparison = pd.DataFrame()

comparison["image_filename"] = df[filename_col]

comparison["CLIP_theme"] = df[clip_theme_col]

comparison["CLIP_similarity_score"] = pd.to_numeric(
    df[clip_score_col],
    errors="coerce"
)

comparison["BLIP_caption"] = df[blip_caption_col]

if blip_score_col:
    comparison["BLIP_average_token_probability"] = (
        pd.to_numeric(
            df[blip_score_col],
            errors="coerce"
        )
    )
else:
    comparison["BLIP_average_token_probability"] = np.nan


comparison["LFM25_VL_caption"] = df[lfm_caption_col]

# CLIP top 3
if clip_top3_col:

    comparison["CLIP_top3"] = df[
        clip_top3_col
    ].apply(
        lambda x: json.dumps(
            get_top_tags(x, ["theme", "tag"]),
            ensure_ascii=False
        )
    )

else:

    comparison["CLIP_top3"] = None


# OpenCLIP top tag and score
openclip_top_tags = []
openclip_top_scores = []

if openclip_top5_col:

    for value in df[openclip_top5_col]:

        tag, score = get_top_item(
            value,
            ["tag", "theme"]
        )

        openclip_top_tags.append(tag)
        openclip_top_scores.append(score)

else:

    for value in (
        df[openclip_tag_col]
        if openclip_tag_col
        else [None] * len(df)
    ):

        openclip_top_tags.append(value)
        openclip_top_scores.append(np.nan)


comparison["OpenCLIP_top_tag"] = openclip_top_tags

comparison["OpenCLIP_top_tag_score"] = (
    openclip_top_scores
)

if openclip_score_col:

    # Use the explicit score column if available.
    explicit_scores = pd.to_numeric(
        df[openclip_score_col],
        errors="coerce"
    )

    comparison["OpenCLIP_score_column"] = explicit_scores

else:

    comparison["OpenCLIP_score_column"] = np.nan


if openclip_top5_col:

    comparison["OpenCLIP_top5"] = df[
        openclip_top5_col
    ].apply(
        lambda x: json.dumps(
            get_top_tags(x, ["tag", "theme"]),
            ensure_ascii=False
        )
    )

else:

    comparison["OpenCLIP_top5"] = None


# Add article information if available
for column in [
    "article_title",
    "published_date",
    "article_url"
]:

    if column in df.columns:
        comparison[column] = df[column]


# ==========================================================
# 6. PREPARE HUMAN VALIDATION TEMPLATE
# ==========================================================

print("\nPreparing human validation data...")

annotation_columns = [
    "human_primary_theme",
    "human_secondary_themes",
    "blip_caption_rating",
    "lfm25_caption_rating",
    "blip_factual_accuracy",
    "lfm25_factual_accuracy",
    "human_notes"
]

annotations = comparison[
    ["image_filename", "CLIP_theme",
     "OpenCLIP_top_tag", "BLIP_caption",
     "LFM25_VL_caption"]
].copy()


# Preserve previous human annotations when rerunning.
if os.path.exists(OUTPUT_EXCEL):

    try:

        previous = pd.read_excel(
            OUTPUT_EXCEL,
            sheet_name="Human_Annotations"
        )

        if "image_filename" in previous.columns:

            keep_columns = [
                "image_filename"
            ] + [
                col for col in annotation_columns
                if col in previous.columns
            ]

            previous = previous[keep_columns]

            annotations = annotations.drop(
                columns=[
                    col for col in annotation_columns
                    if col in annotations.columns
                ],
                errors="ignore"
            )

            annotations = annotations.merge(
                previous,
                on="image_filename",
                how="left"
            )

            print("Previous human annotations restored.")

    except Exception as e:

        print(
            "Could not restore previous annotations:",
            e
        )


for column in annotation_columns:

    if column not in annotations.columns:
        annotations[column] = ""


# ==========================================================
# 7. NORMALIZE CLIMATE THEME LABELS
# ==========================================================

# Add aliases here if your human labels or model tags
# use different wording for the same theme.

ALIASES = {

    "wildfires": "wildfires and forest fires",
    "forest fires": "wildfires and forest fires",
    "wildfire": "wildfires and forest fires",

    "melting glaciers": "melting glaciers and polar ice",
    "melting polar ice caps": "melting glaciers and polar ice",
    "polar ice": "melting glaciers and polar ice",

    "flooding": "floods and rising sea levels",
    "river flooding": "floods and rising sea levels",
    "rising sea levels": "floods and rising sea levels",

    "heatwaves": "extreme heat and heatwaves",
    "extreme heat": "extreme heat and heatwaves",

    "drought": "drought and water scarcity",
    "water scarcity": "drought and water scarcity",

    "air pollution": "air pollution",
    "industrial pollution": "air pollution",

    "renewable energy": "renewable energy",
    "wind energy": "renewable energy",
    "solar energy": "renewable energy",

    "deforestation": "deforestation",
    "climate adaptation": "climate adaptation and resilience",
    "climate resilience": "climate adaptation and resilience",

    "wildlife affected by climate change":
        "wildlife affected by climate change",

    "endangered animals":
        "wildlife affected by climate change"
}


def normalize_theme(value):

    if pd.isna(value):
        return ""

    value = str(value).strip().lower()

    value = re.sub(
        r"[_-]+",
        " ",
        value
    )

    value = re.sub(
        r"\s+",
        " ",
        value
    )

    return ALIASES.get(value, value)


# ==========================================================
# 8. VALIDATE CLIP AND OPENCLIP
# ==========================================================

print("\nCalculating classification metrics...")

def classification_metrics(
    y_true,
    y_pred,
    model_name
):

    valid = pd.DataFrame({
        "actual": y_true,
        "predicted": y_pred
    })

    valid = valid[
        (valid["actual"] != "") &
        (valid["predicted"] != "")
    ]

    if len(valid) == 0:
        return None

    accuracy = accuracy_score(
        valid["actual"],
        valid["predicted"]
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            valid["actual"],
            valid["predicted"],
            average="macro",
            zero_division=0
        )
    )

    return {
        "Model": model_name,
        "Images evaluated": len(valid),
        "Accuracy": round(accuracy, 4),
        "Macro precision": round(precision, 4),
        "Macro recall": round(recall, 4),
        "Macro F1": round(f1, 4)
    }


# ==========================================================
# 9. CALCULATE TOP-1 AND TOP-5 RESULTS
# ==========================================================

def calculate_top_k(
    human_labels,
    predictions,
    model_name
):

    hits = []
    total = 0

    for actual, predicted_tags in zip(
        human_labels,
        predictions
    ):

        if not actual:
            continue

        if not isinstance(predicted_tags, list):
            continue

        if len(predicted_tags) == 0:
            continue

        normalized_tags = [
            normalize_theme(tag)
            for tag in predicted_tags
        ]

        total += 1

        hits.append(
            actual in normalized_tags
        )

    if total == 0:
        return None

    return {
        "Model": model_name,
        "Images evaluated": total,
        "Top-1 accuracy": round(
            sum(
                hit
                for hit in hits
            ) / total, 4
        ) if model_name == "OpenCLIP" else np.nan,
        "Top-5 hit rate": round(
            sum(hits) / total, 4
        )
    }


# ==========================================================
# 10. BUILD VALIDATION SUMMARY
# ==========================================================

summary_rows = []

human_labels = annotations[
    "human_primary_theme"
].apply(normalize_theme).tolist()

clip_predictions = comparison[
    "CLIP_theme"
].apply(normalize_theme).tolist()

clip_result = classification_metrics(
    human_labels,
    clip_predictions,
    "CLIP"
)

if clip_result:
    summary_rows.append(clip_result)


openclip_predictions = [
    [tag] if isinstance(tag, str) and tag.strip()
    else []
    for tag in comparison["OpenCLIP_top_tag"]
]

openclip_top1 = classification_metrics(
    human_labels,
    [
        tags[0] if tags else ""
        for tags in openclip_predictions
    ],
    "OpenCLIP"
)

if openclip_top1:
    summary_rows.append(openclip_top1)


# ==========================================================
# 11. CAPTION QUALITY METRICS
# ==========================================================

caption_metrics = []

for column, model_name in [
    ("blip_caption_rating", "BLIP"),
    ("lfm25_caption_rating", "LFM2.5-VL")
]:

    ratings = pd.to_numeric(
        annotations[column],
        errors="coerce"
    )

    if ratings.notna().any():

        caption_metrics.append({
            "Model": model_name,
            "Images rated": int(ratings.notna().sum()),
            "Average human rating": round(
                ratings.mean(), 3
            ),
            "Minimum rating": int(ratings.min()),
            "Maximum rating": int(ratings.max())
        })


factual_metrics = []

for column, model_name in [
    ("blip_factual_accuracy", "BLIP"),
    ("lfm25_factual_accuracy", "LFM2.5-VL")
]:

    values = (
        annotations[column]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    values = values[
        values.isin(["yes", "no", "partly"])
    ]

    if len(values) > 0:

        factual_metrics.append({
            "Model": model_name,
            "Images evaluated": len(values),
            "Fully accurate (%)": round(
                (values == "yes").mean() * 100, 2
            ),
            "Partly accurate (%)": round(
                (values == "partly").mean() * 100, 2
            ),
            "Inaccurate (%)": round(
                (values == "no").mean() * 100, 2
            )
        })


# ==========================================================
# 12. MODEL SCORE SUMMARY
# ==========================================================

score_summary = pd.DataFrame([

    {
        "Model": "CLIP",
        "Score type": "Image-text similarity",
        "Average raw score": comparison[
            "CLIP_similarity_score"
        ].mean(),
        "Interpretation": (
            "Similarity to the selected candidate theme"
        )
    },

    {
        "Model": "OpenCLIP",
        "Score type": "Image-text similarity",
        "Average raw score": comparison[
            "OpenCLIP_top_tag_score"
        ].mean(),
        "Interpretation": (
            "Similarity to the top predicted tag"
        )
    },

    {
        "Model": "BLIP",
        "Score type": "Average token probability",
        "Average raw score": comparison[
            "BLIP_average_token_probability"
        ].mean(),
        "Interpretation": (
            "Average probability of generated caption tokens"
        )
    },

    {
        "Model": "LFM2.5-VL",
        "Score type": "Not available in saved output",
        "Average raw score": np.nan,
        "Interpretation": (
            "Caption generated; no comparable score saved"
        )
    }

])


# ==========================================================
# 13. EXPORT ALL RESULTS TO EXCEL
# ==========================================================

print("\nExporting validation workbook...")

with pd.ExcelWriter(
    OUTPUT_EXCEL,
    engine="openpyxl"
) as writer:

    comparison.to_excel(
        writer,
        sheet_name="All_Model_Comparisons",
        index=False
    )

    annotations.to_excel(
        writer,
        sheet_name="Human_Annotations",
        index=False
    )

    score_summary.to_excel(
        writer,
        sheet_name="Raw_Score_Summary",
        index=False
    )

    pd.DataFrame(
        summary_rows
    ).to_excel(
        writer,
        sheet_name="Classification_Metrics",
        index=False
    )

    pd.DataFrame(
        caption_metrics
    ).to_excel(
        writer,
        sheet_name="Caption_Ratings",
        index=False
    )

    pd.DataFrame(
        factual_metrics
    ).to_excel(
        writer,
        sheet_name="Caption_Factual_Accuracy",
        index=False
    )


# ==========================================================
# 14. FINAL TERMINAL SUMMARY
# ==========================================================

print("\n========================================")
print("ALL MODEL VALIDATION PREPARATION DONE")
print("========================================")

print("Images:", len(df))

print("\nRaw model scores:")

print(
    score_summary[
        ["Model", "Score type", "Average raw score"]
    ].to_string(index=False)
)

print("\nClassification metrics:")

if summary_rows:
    print(pd.DataFrame(summary_rows).to_string(index=False))
else:
    print(
        "Human labels not entered yet. "
        "Fill the Human_Annotations sheet first."
    )

print("\nCaption ratings:")

if caption_metrics:
    print(pd.DataFrame(caption_metrics).to_string(index=False))
else:
    print("No human caption ratings entered yet.")

print("\nExcel report saved:")
print(OUTPUT_EXCEL)

print("========================================")
