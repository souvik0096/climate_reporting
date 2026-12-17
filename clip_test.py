
from transformers import pipeline
from PIL import Image
import os

# STEP 1: Define image location
image_path = (
    "D:/old/application related/Study Materials/"
    "PythonProject/climate_dataset/images/image_0001.jpg"
)

# STEP 2: Check whether image exists
if not os.path.exists(image_path):
    print("Image not found!")
    exit()

print("Image found successfully!")

# STEP 3: Load image
image = Image.open(image_path).convert("RGB")

print("Image loaded:", image.size)

# STEP 4: Load CLIP model
print("Loading CLIP model...")

classifier = pipeline(
    "zero-shot-image-classification",
    model="openai/clip-vit-base-patch32"
)

print("CLIP model loaded successfully!")

# STEP 5: Define climate categories
categories = [
    "melting glaciers",
    "wildfires",
    "floods",
    "drought",
    "deforestation",
    "renewable energy",
    "climate protests",
    "air pollution",
    "extreme heat"
]

# STEP 6: Classify image
print("Analysing image...")

results = classifier(
    image,
    candidate_labels=categories
)

# STEP 7: Display results
print("\n===== CLIMATE IMAGE ANALYSIS =====")

for result in results:
    print(
        result["label"],
        ":",
        round(result["score"], 4)
    )

print("\nAnalysis completed!")
