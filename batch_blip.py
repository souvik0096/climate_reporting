
import pandas as pd
import torch
import os

from PIL import Image
from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration
)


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

OUTPUT_CSV = os.path.join(
    DATASET_DIR,
    "climate_image_analysis_blip1.csv"
)

OUTPUT_EXCEL = os.path.join(
    DATASET_DIR,
    "climate_image_analysis_blip1.xlsx"
)


# ==========================================
# 2. FIND EXISTING CLIP FILE
# ==========================================

print("\nSearching for CLIP results...")

input_file = None

for root, dirs, files in os.walk(PROJECT_DIR):

    dirs[:] = [
        d for d in dirs
        if d not in [".venv", "__pycache__", "images"]
    ]

    for filename in files:

        lower_name = filename.lower()

        if (
            lower_name.startswith("climate_image_analysis")
            and "_blip" not in lower_name
            and lower_name.endswith((".csv", ".xlsx"))
        ):

            candidate = os.path.join(root, filename)

            if lower_name == "climate_image_analysis.csv":
                input_file = candidate
                break

            if input_file is None:
                input_file = candidate

    if input_file is not None:
        break


if input_file is None:

    raise FileNotFoundError(
        "CLIP results file not found!"
    )


print("CLIP file found:", input_file)


# ==========================================
# 3. LOAD CLIP DATA
# ==========================================

print("\nLoading CLIP results...")

if input_file.lower().endswith(".csv"):

    try:
        df = pd.read_csv(
            input_file,
            encoding="utf-8-sig"
        )

    except UnicodeDecodeError:

        df = pd.read_csv(
            input_file,
            encoding="cp1252"
        )

else:

    df = pd.read_excel(input_file)


print("Records loaded:", len(df))
print("Columns:", df.columns.tolist())


if "image_filename" not in df.columns:

    raise ValueError(
        "Missing image_filename column!"
    )


# ==========================================
# 4. CHECK IMAGE FOLDER
# ==========================================

if not os.path.isdir(IMAGE_FOLDER):

    raise FileNotFoundError(
        "Images folder not found: " + IMAGE_FOLDER
    )


# ==========================================
# 5. SELECT DEVICE
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\nUsing device:", device)


# ==========================================
# 6. LOAD BLIP MODEL
# ==========================================

print("\nLoading BLIP processor...")

processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

print("Loading BLIP model...")

model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

model.to(device)
model.eval()

print("BLIP model loaded successfully!")


# ==========================================
# 7. GENERATE CAPTIONS AND SCORES
# ==========================================

generated_captions = []
blip_scores = []

for index, row in df.iterrows():

    filename = row["image_filename"]

    if pd.isna(filename):

        generated_captions.append(None)
        blip_scores.append(None)
        continue

    filename = str(filename).strip()

    image_path = os.path.join(
        IMAGE_FOLDER,
        filename
    )

    print(
        f"\nProcessing {index + 1}/{len(df)}: {filename}"
    )

    if not os.path.isfile(image_path):

        print("Image not found!")

        generated_captions.append(None)
        blip_scores.append(None)

        continue

    try:

        # Open image
        image = Image.open(image_path).convert("RGB")

        # Prepare image for BLIP
        inputs = processor(
            images=image,
            return_tensors="pt"
        ).to(device)

        # Generate caption and token scores
        with torch.no_grad():

            output = model.generate(
                **inputs,
                max_new_tokens=50,
                return_dict_in_generate=True,
                output_scores=True
            )

        # Decode generated caption
        caption = processor.decode(
            output.sequences[0],
            skip_special_tokens=True
        )

        # Calculate selected-token probabilities
        token_probabilities = []

        for step, step_scores in enumerate(output.scores):

            probabilities = torch.softmax(
                step_scores.float(),
                dim=-1
            )

            generated_token_id = output.sequences[
                0, step + 1
            ]

            token_probability = probabilities[
                0, generated_token_id
            ]

            token_probabilities.append(
                token_probability.item()
            )

        # Calculate average token probability
        if token_probabilities:

            average_probability = (
                sum(token_probabilities)
                / len(token_probabilities)
            )

        else:

            average_probability = None

        # Store results
        generated_captions.append(caption)

        blip_scores.append(
            round(average_probability, 4)
            if average_probability is not None
            else None
        )

        print("BLIP caption:", caption)
        print(
            "Average token probability:",
            blip_scores[-1]
        )

    except Exception as e:

        print("Error processing image:", e)

        generated_captions.append(None)
        blip_scores.append(None)


# ==========================================
# 8. ADD RESULTS TO DATAFRAME
# ==========================================

df["generated_caption"] = generated_captions

df["blip_average_token_probability"] = blip_scores


# ==========================================
# 9. EXPORT CSV AND EXCEL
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
# 10. FINAL SUMMARY
# ==========================================

successful = df["generated_caption"].notna().sum()

failed = len(df) - successful

print("\n====================================")
print("BLIP PROCESSING COMPLETED")
print("====================================")

print("Total images:", len(df))
print("Captions generated:", successful)
print("Failed or missing:", failed)

print(
    "Average BLIP token probability:",
    df["blip_average_token_probability"].mean()
)

print("\nCSV saved:")
print(OUTPUT_CSV)

print("\nExcel saved:")
print(OUTPUT_EXCEL)

print("====================================")
