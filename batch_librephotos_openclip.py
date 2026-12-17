
import os
import json
import pandas as pd
import torch
import torch.nn.functional as F
import open_clip

from PIL import Image


# ==================================================
# 1. PROJECT PATHS
# ==================================================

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

# Existing dataset containing CLIP and BLIP results
INPUT_CSV = os.path.join(
    DATASET_DIR,
    "climate_image_analysis_blip1.csv"
)

# New output files
OUTPUT_CSV = os.path.join(
    DATASET_DIR,
    "climate_image_analysis_librephotos_openclip.csv"
)

OUTPUT_EXCEL = os.path.join(
    DATASET_DIR,
    "climate_image_analysis_librephotos_openclip.xlsx"
)


# ==================================================
# 2. CONFIGURATION
# ==================================================

MODEL_NAME = "ViT-B-32"

PRETRAINED = "datacomp_xl_s13b_b90k"

# Maximum number of tags to assign to each image
MAX_TAGS = 5

# Minimum relative softmax score for a tag
MIN_TAG_SCORE = 0.03

# Number of prompt variations per tag
PROMPT_TEMPLATES = [
    "a photo of {}.",
    "a picture of {}.",
    "an image of {}.",
    "a close-up photo of {}.",
    "a cropped photo of {}.",
    "a good photo of {}.",
    "a bright photo of {}.",
    "a dark photo of {}."
]


# ==================================================
# 3. CLIMATE-RELATED TAG CATEGORIES
# ==================================================

CLIMATE_TAGS = [

    "melting glaciers",

    "melting polar ice caps",

    "rising sea levels",

    "coastal flooding",

    "river flooding",

    "urban flooding",

    "wildfires",

    "forest fires",

    "drought",

    "water scarcity",

    "extreme heat",

    "heatwaves",

    "storms",

    "hurricanes",

    "extreme rainfall",

    "deforestation",

    "air pollution",

    "industrial pollution",

    "greenhouse gas emissions",

    "renewable energy",

    "solar energy",

    "wind energy",

    "climate protests",

    "climate activism",

    "climate change scientists",

    "climate research",

    "wildlife affected by climate change",

    "endangered animals",

    "agriculture affected by climate change",

    "damaged crops",

    "climate adaptation",

    "climate resilience",

    "carbon emissions",

    "sustainable transportation",

    "environmental conservation",

    "environmental destruction",

    "climate change impacts on humans",

    "environmental restoration",

    "reforestation",

    "greenhouse gases"
]


# ==================================================
# 4. CHECK INPUT FILES
# ==================================================

print("\nChecking project files...")

if not os.path.isfile(INPUT_CSV):

    raise FileNotFoundError(
        "Input CSV not found: " + INPUT_CSV
    )

if not os.path.isdir(IMAGE_FOLDER):

    raise FileNotFoundError(
        "Image folder not found: " + IMAGE_FOLDER
    )

print("Input CSV found!")
print("Image folder found!")


# ==================================================
# 5. LOAD EXISTING DATASET
# ==================================================

print("\nLoading existing dataset...")

try:

    df = pd.read_csv(
        INPUT_CSV,
        encoding="utf-8-sig"
    )

except UnicodeDecodeError:

    df = pd.read_csv(
        INPUT_CSV,
        encoding="cp1252"
    )

print("Records loaded:", len(df))

if "image_filename" not in df.columns:

    raise ValueError(
        "The CSV must contain image_filename."
    )


# ==================================================
# 6. SELECT DEVICE
# ==================================================

device = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("\nSelected device:", device)


# ==================================================
# 7. LOAD OPENCLIP MODEL
# ==================================================

print("\nLoading LibrePhotos-style OpenCLIP model...")

model, _, preprocess = open_clip.create_model_and_transforms(
    MODEL_NAME,
    pretrained=PRETRAINED
)

tokenizer = open_clip.get_tokenizer(MODEL_NAME)

model = model.to(device)

model.eval()

print("OpenCLIP model loaded successfully!")


# ==================================================
# 8. CREATE TEXT EMBEDDINGS FOR CLIMATE TAGS
# ==================================================

print("\nGenerating text embeddings for climate tags...")

tag_embeddings = []

with torch.inference_mode():

    for tag in CLIMATE_TAGS:

        # Create several descriptions for each tag
        prompts = [
            template.format(tag)
            for template in PROMPT_TEMPLATES
        ]

        text_tokens = tokenizer(prompts).to(device)

        # Generate text embeddings
        text_features = model.encode_text(text_tokens)

        # Normalize individual prompt embeddings
        text_features = F.normalize(
            text_features,
            dim=-1
        )

        # Average prompt embeddings
        average_embedding = text_features.mean(
            dim=0
        )

        # Normalize the averaged embedding
        average_embedding = F.normalize(
            average_embedding,
            dim=0
        )

        tag_embeddings.append(average_embedding)

# Combine all tag embeddings
tag_embeddings = torch.stack(tag_embeddings)

print("Total climate tags:", len(CLIMATE_TAGS))


# ==================================================
# 9. GET MODEL LOGIT SCALE
# ==================================================

logit_scale = model.logit_scale.exp()

print(
    "OpenCLIP logit scale:",
    round(logit_scale.item(), 3)
)


# ==================================================
# 10. PROCESS IMAGES
# ==================================================

all_tags = []
top_tags = []
top_scores = []
top_predictions = []

successful = 0
failed = 0

print("\nStarting image tagging...")


for index, row in df.iterrows():

    filename = row["image_filename"]

    print(
        f"\nProcessing {index + 1}/{len(df)}: {filename}"
    )

    if pd.isna(filename):

        all_tags.append(None)
        top_tags.append(None)
        top_scores.append(None)
        top_predictions.append(None)

        failed += 1
        continue

    filename = str(filename).strip()

    image_path = os.path.join(
        IMAGE_FOLDER,
        filename
    )

    if not os.path.isfile(image_path):

        print("Image not found!")

        all_tags.append(None)
        top_tags.append(None)
        top_scores.append(None)
        top_predictions.append(None)

        failed += 1
        continue

    try:

        # Open image
        image = Image.open(image_path).convert("RGB")

        # Preprocess image
        image_tensor = preprocess(image).unsqueeze(0)

        image_tensor = image_tensor.to(device)

        # Generate image embedding
        with torch.inference_mode():

            image_features = model.encode_image(
                image_tensor
            )

            # Normalize image embedding
            image_features = F.normalize(
                image_features,
                dim=-1
            )

            # Calculate similarity with all climate tags
            similarities = (
                image_features @ tag_embeddings.T
            )

            # Apply model logit scale
            logits = logit_scale * similarities

            # Softmax across candidate climate tags
            probabilities = torch.softmax(
                logits,
                dim=-1
            )[0]

        # Sort tags by score
        top_values, top_indices = torch.topk(
            probabilities,
            k=len(CLIMATE_TAGS)
        )

        predictions = []

        for score, tag_index in zip(
            top_values,
            top_indices
        ):

            tag_name = CLIMATE_TAGS[
                tag_index.item()
            ]

            predictions.append({
                "tag": tag_name,
                "score": round(score.item(), 5)
            })

        # Select tags above the threshold
        selected_tags = [
            prediction
            for prediction in predictions
            if prediction["score"] >= MIN_TAG_SCORE
        ][:MAX_TAGS]

        # If no tag passes threshold, retain the best match
        if not selected_tags and predictions:

            selected_tags = predictions[:1]

        # Store results
        all_tags.append(
            json.dumps(selected_tags, ensure_ascii=False)
        )

        top_tags.append(
            predictions[0]["tag"]
        )

        top_scores.append(
            round(predictions[0]["score"], 5)
        )

        top_predictions.append(
            json.dumps(
                predictions[:5],
                ensure_ascii=False
            )
        )

        successful += 1

        print(
            "Top tag:",
            predictions[0]["tag"]
        )

        print(
            "Top score:",
            round(predictions[0]["score"], 5)
        )

        print(
            "Selected tags:",
            [item["tag"] for item in selected_tags]
        )

    except Exception as e:

        print("Error:", e)

        all_tags.append(None)
        top_tags.append(None)
        top_scores.append(None)
        top_predictions.append(None)

        failed += 1


# ==================================================
# 11. ADD OPENCLIP RESULTS TO DATAFRAME
# ==================================================

print("\nAdding OpenCLIP results to dataset...")

df["librephotos_openclip_tags"] = all_tags

df["librephotos_openclip_top_tag"] = top_tags

df["librephotos_openclip_top_score"] = top_scores

df["librephotos_openclip_top5"] = top_predictions


# ==================================================
# 12. EXPORT RESULTS
# ==================================================

print("\nExporting results...")

df.to_csv(
    OUTPUT_CSV,
    index=False,
    encoding="utf-8-sig"
)

df.to_excel(
    OUTPUT_EXCEL,
    index=False
)


# ==================================================
# 13. FINAL SUMMARY
# ==================================================

print("\n========================================")
print("LIBREPHOTOS-STYLE OPENCLIP COMPLETED")
print("========================================")

print("Total images:", len(df))

print("Successfully tagged:", successful)

print("Failed or missing:", failed)

print(
    "Average top-tag score:",
    round(
        df["librephotos_openclip_top_score"].mean(),
        5
    )
)

print("\nCSV saved:")
print(OUTPUT_CSV)

print("\nExcel saved:")
print(OUTPUT_EXCEL)

print("========================================")
