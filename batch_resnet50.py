
import pandas as pd
import torch
import torch.nn.functional as F
import os
import json

from PIL import Image
from torchvision.models import resnet50, ResNet50_Weights


# ==========================================
# 1. DEFINE PROJECT PATHS
# ==========================================

PROJECT_DIR = (
    r"D:\old\application related\Study Materials\PythonProject"
)

DATASET_DIR = os.path.join(
    PROJECT_DIR,
    "climate_dataset"
)

IMAGE_FOLDER = os.path.join(
    DATASET_DIR,
    "images"
)

INPUT_CSV = os.path.join(
    DATASET_DIR,
    "climate_image_analysis_blip1.csv"
)

OUTPUT_CSV = os.path.join(
    DATASET_DIR,
    "climate_image_analysis_resnet50.csv"
)

OUTPUT_EXCEL = os.path.join(
    DATASET_DIR,
    "climate_image_analysis_resnet50.xlsx"
)


# ==========================================
# 2. CHECK INPUT FILES
# ==========================================

print("\nChecking project files...")

if not os.path.isfile(INPUT_CSV):
    raise FileNotFoundError(
        "Input CSV not found: " + INPUT_CSV
    )

if not os.path.isdir(IMAGE_FOLDER):
    raise FileNotFoundError(
        "Images folder not found: " + IMAGE_FOLDER
    )

print("Input CSV found!")
print("Images folder found!")


# ==========================================
# 3. LOAD CLIP AND BLIP RESULTS
# ==========================================

print("\nLoading existing CLIP and BLIP results...")

df = pd.read_csv(
    INPUT_CSV,
    encoding="utf-8-sig"
)

print("Records loaded:", len(df))
print("Available columns:", df.columns.tolist())

if "image_filename" not in df.columns:
    raise ValueError(
        "image_filename column is missing!"
    )


# ==========================================
# 4. SELECT DEVICE
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\nUsing device:", device)


# ==========================================
# 5. LOAD PRETRAINED RESNET50 MODEL
# ==========================================

print("\nLoading pretrained ResNet50 model...")

weights = ResNet50_Weights.DEFAULT

model = resnet50(weights=weights)

model = model.to(device)

model.eval()

# Image preprocessing
preprocess = weights.transforms()

# ImageNet category labels
categories = weights.meta["categories"]

print("ResNet50 model loaded successfully!")
print("Number of ImageNet categories:", len(categories))


# ==========================================
# 6. PROCESS IMAGES
# ==========================================

top1_labels = []
top1_scores = []
top5_predictions = []

for index, row in df.iterrows():

    filename = row["image_filename"]

    print(
        f"\nProcessing {index + 1}/{len(df)}: {filename}"
    )

    if pd.isna(filename):

        top1_labels.append(None)
        top1_scores.append(None)
        top5_predictions.append(None)

        continue

    filename = str(filename).strip()

    image_path = os.path.join(
        IMAGE_FOLDER,
        filename
    )

    if not os.path.isfile(image_path):

        print("Image not found!")

        top1_labels.append(None)
        top1_scores.append(None)
        top5_predictions.append(None)

        continue

    try:

        # Open image
        image = Image.open(image_path).convert("RGB")

        # Preprocess image
        image_tensor = preprocess(image)

        # Add batch dimension
        image_tensor = image_tensor.unsqueeze(0)

        # Move image to selected device
        image_tensor = image_tensor.to(device)

        # Model prediction
        with torch.no_grad():

            logits = model(image_tensor)

            probabilities = F.softmax(
                logits,
                dim=1
            )[0]

        # Get top five predictions
        top5_values, top5_indices = torch.topk(
            probabilities,
            k=5
        )

        predictions = []

        for score, category_index in zip(
            top5_values,
            top5_indices
        ):

            predictions.append({
                "category": categories[category_index.item()],
                "score": round(score.item(), 4)
            })

        # Top one prediction
        best_prediction = predictions[0]

        top1_labels.append(
            best_prediction["category"]
        )

        top1_scores.append(
            best_prediction["score"]
        )

        top5_predictions.append(
            json.dumps(predictions)
        )

        print(
            "Top prediction:",
            best_prediction["category"]
        )

        print(
            "Score:",
            best_prediction["score"]
        )

    except Exception as e:

        print("Error processing image:", e)

        top1_labels.append(None)
        top1_scores.append(None)
        top5_predictions.append(None)


# ==========================================
# 7. ADD RESNET50 RESULTS
# ==========================================

df["resnet50_top1_category"] = top1_labels

df["resnet50_top1_score"] = top1_scores

df["resnet50_top5_predictions"] = top5_predictions


# ==========================================
# 8. EXPORT RESULTS
# ==========================================

print("\nSaving results...")

df.to_csv(
    OUTPUT_CSV,
    index=False,
    encoding="utf-8-sig"
)

df.to_excel(
    OUTPUT_EXCEL,
    index=False
)


# ==========================================
# 9. FINAL SUMMARY
# ==========================================

successful = df["resnet50_top1_category"].notna().sum()

failed = len(df) - successful

print("\n====================================")
print("RESNET50 CLASSIFICATION COMPLETED")
print("====================================")

print("Total images:", len(df))
print("Images classified:", successful)
print("Failed or missing:", failed)

print("\nCSV saved:")
print(OUTPUT_CSV)

print("\nExcel saved:")
print(OUTPUT_EXCEL)

print("====================================")
