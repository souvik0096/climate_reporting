
import pandas as pd
import torch
import os
import json

from PIL import Image
from transformers import pipeline


# ======================================
# 1. DEFINE PROJECT PATHS
# ======================================

BASE_DIR = r"D:\old\application related\Study Materials\PythonProject\climate_dataset"

IMAGE_FOLDER = os.path.join(BASE_DIR, "images")

METADATA_PATH = os.path.join(BASE_DIR, "image_metadata1.csv")

OUTPUT_PATH = os.path.join(BASE_DIR, "climate_image_analysis.csv")


# ======================================
# 2. LOAD METADATA
# ======================================
print("CSV exists:", os.path.exists(METADATA_PATH))

df = pd.read_csv(METADATA_PATH, encoding="cp1252")

print("CSV loaded successfully!")

print("Total records:", len(df))

print("Column names:")
print(df.columns.tolist())

print("\nFirst five records:")
print(df.head())

# Test with 10 images first
df = df.copy()


# ======================================
# 3. LOAD CLIP MODEL
# ======================================

device = 0 if torch.cuda.is_available() else -1

classifier = pipeline(
    "zero-shot-image-classification",
    model="openai/clip-vit-base-patch32",
    device=device
)


# ======================================
# 4. DEFINE CLIMATE CATEGORIES
# ======================================

categories = [
    "melting glaciers and polar ice",
    "wildfires and forest fires",
    "floods and rising sea levels",
    "drought and water scarcity",
    "extreme heat and heatwaves",
    "storms and extreme weather",
    "deforestation",
    "air pollution",
    "renewable energy",
    "climate protests",
    "wildlife affected by climate change",
    "human impact of climate change",
    "climate adaptation and resilience"
]


# ======================================
# 5. PROCESS ALL IMAGES
# ======================================

analysis_results = []

for index, row in df.iterrows():

    filename = str(row["image_filename"])

    image_path = os.path.join(
        IMAGE_FOLDER, filename
    )

    print(f"\nProcessing: {filename}")

    if not os.path.exists(image_path):
        print("Image not found!")
        continue

    try:

        image = Image.open(image_path).convert("RGB")

        predictions = classifier(
            image,
            candidate_labels=categories
        )

        # Highest scoring category
        top_prediction = predictions[0]

        # Store top three predictions
        top_three = predictions[:3]

        analysis_results.append({

            "image_filename": filename,

            "predicted_theme": top_prediction["label"],

            "confidence_score": round(
                top_prediction["score"], 4
            ),

            "top_3_predictions": json.dumps([
                {
                    "theme": p["label"],
                    "score": round(p["score"], 4)
                }
                for p in top_three
            ])

        })

        print("Predicted:", top_prediction["label"])
        print("Score:", round(top_prediction["score"], 4))

    except Exception as e:

        print("Error:", e)


# ======================================
# 6. MERGE RESULTS WITH ORIGINAL METADATA
# ======================================

results_df = pd.DataFrame(analysis_results)

final_df = df.merge(
    results_df,
    on="image_filename",
    how="left"
)


# ======================================
# 7. EXPORT RESULTS
# ======================================

final_df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)

print("\n================================")
print("BATCH PROCESSING COMPLETED")
print("Images analysed:", len(results_df))
print("Output:", OUTPUT_PATH)
print("================================")
