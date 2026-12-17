
import os
import time
import pandas as pd
import torch
import transformers

from PIL import Image
from transformers import (
    AutoProcessor,
    AutoModelForImageTextToText
)


# ==================================================
# 1. PROJECT PATHS
# ==================================================

BASE_DIR = (
    r"D:\old\application related\Study Materials"
    r"\PythonProject\climate_dataset"
)

IMAGE_FOLDER = os.path.join(
    BASE_DIR, "images"
)

INPUT_CSV = os.path.join(
    BASE_DIR,
    "climate_image_analysis_librephotos_openclip.csv"
)

OUTPUT_CSV = os.path.join(
    BASE_DIR,
    "climate_image_analysis_lfm25vl.csv"
)

OUTPUT_EXCEL = os.path.join(
    BASE_DIR,
    "climate_image_analysis_lfm25vl.xlsx"
)


# ==================================================
# 2. MODEL CONFIGURATION
# ==================================================

MODEL_ID = "LiquidAI/LFM2.5-VL-450M"

PROMPT = (
    "Describe this photograph objectively in one or two "
    "sentences. Identify the main visible subjects, "
    "activities, objects and environmental conditions. "
    "Do not invent a location, date, cause or climate "
    "impact that cannot be established from the image."
)

MAX_NEW_TOKENS = 100


# ==================================================
# 3. CHECK ENVIRONMENT
# ==================================================

print("\nChecking environment...")

print("PyTorch version:", torch.__version__)
print("Transformers version:", transformers.__version__)

if not os.path.isfile(INPUT_CSV):
    raise FileNotFoundError(
        f"Input CSV not found:\n{INPUT_CSV}"
    )

if not os.path.isdir(IMAGE_FOLDER):
    raise FileNotFoundError(
        f"Image folder not found:\n{IMAGE_FOLDER}"
    )

if int(transformers.__version__.split(".")[0]) < 5:
    raise RuntimeError(
        "This model requires Transformers 5.1 or newer. "
        "Upgrade Transformers in your PyCharm environment."
    )

print("Input CSV found!")
print("Image folder found!")


# ==================================================
# 4. LOAD DATASET
# ==================================================

print("\nLoading existing dataset...")

df = pd.read_csv(
    INPUT_CSV,
    encoding="utf-8-sig"
)

if "image_filename" not in df.columns:
    raise ValueError(
        "The CSV must contain image_filename."
    )

print("Records loaded:", len(df))
print("Available columns:")
print(df.columns.tolist())


# ==================================================
# 5. SET DEVICE
# ==================================================

# Start with CPU for compatibility with your setup.
device = torch.device("cpu")

torch.set_num_threads(4)

print("\nSelected device:", device)


# ==================================================
# 6. LOAD PROCESSOR
# ==================================================

print("\nLoading LFM2.5-VL processor...")

processor = AutoProcessor.from_pretrained(
    MODEL_ID
)

print("Processor loaded successfully!")


# ==================================================
# 7. LOAD MODEL
# ==================================================

print("\nLoading LFM2.5-VL model...")
print("The first download may take some time.")

model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    dtype=torch.float32,
    low_cpu_mem_usage=True
)

model.to(device)
model.eval()

print("LFM2.5-VL model loaded successfully!")


# ==================================================
# 8. IMAGE CAPTION FUNCTION
# ==================================================

def generate_caption(image):

    conversation = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": image
                },
                {
                    "type": "text",
                    "text": PROMPT
                }
            ]
        }
    ]

    # Prepare model inputs using the official chat template.
    inputs = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
        tokenize=True
    )

    # Move inputs to CPU.
    inputs = inputs.to(device)

    # Remember prompt length so we can extract only
    # the newly generated caption.
    prompt_length = inputs["input_ids"].shape[1]

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False
        )

    generated_tokens = outputs[
        :, prompt_length:
    ]

    caption = processor.batch_decode(
        generated_tokens,
        skip_special_tokens=True
    )[0]

    return caption.strip()


# ==================================================
# 9. CREATE OUTPUT COLUMNS
# ==================================================

if "lfm25_vl_caption" not in df.columns:
    df["lfm25_vl_caption"] = None

if "lfm25_vl_status" not in df.columns:
    df["lfm25_vl_status"] = "Pending"

df["lfm25_vl_model"] = MODEL_ID


# ==================================================
# 10. PROCESS ALL IMAGES
# ==================================================

print("\nStarting image caption generation...")

successful = 0
failed = 0

start_time = time.time()

for index, row in df.iterrows():

    filename = row["image_filename"]

    print(
        f"\nProcessing {index + 1}/{len(df)}: "
        f"{filename}"
    )

    if pd.isna(filename):

        print("Missing filename!")

        df.at[index, "lfm25_vl_caption"] = None
        df.at[index, "lfm25_vl_status"] = "Missing filename"

        failed += 1
        continue

    filename = str(filename).strip()

    image_path = os.path.join(
        IMAGE_FOLDER,
        filename
    )

    if not os.path.isfile(image_path):

        print("Image file not found!")

        df.at[index, "lfm25_vl_caption"] = None
        df.at[index, "lfm25_vl_status"] = "Image not found"

        failed += 1
        continue

    try:

        with Image.open(image_path) as img:

            image = img.convert("RGB")

        caption = generate_caption(image)

        if not caption:
            raise ValueError(
                "Model returned an empty caption."
            )

        df.at[index, "lfm25_vl_caption"] = caption
        df.at[index, "lfm25_vl_status"] = "Success"

        successful += 1

        print("LFM2.5-VL caption:")
        print(caption)

    except Exception as e:

        print("Error processing image:")
        print(str(e))

        df.at[index, "lfm25_vl_caption"] = None
        df.at[index, "lfm25_vl_status"] = "Failed"

        failed += 1

    # Save a checkpoint after every image.
    # This protects completed results if the run stops.
    df.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    print(
        f"Progress saved. "
        f"Successful: {successful}, Failed: {failed}"
    )


# ==================================================
# 11. EXPORT FINAL RESULTS
# ==================================================

print("\nSaving final results...")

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
# 12. FINAL SUMMARY
# ==================================================

elapsed = time.time() - start_time

print("\n========================================")
print("LFM2.5-VL PROCESSING COMPLETED")
print("========================================")

print("Total images:", len(df))
print("Captions generated:", successful)
print("Failed or missing:", failed)

print(
    "Execution time:",
    round(elapsed / 60, 2),
    "minutes"
)

print("\nCSV saved:")
print(OUTPUT_CSV)

print("\nExcel saved:")
print(OUTPUT_EXCEL)

print("========================================")
