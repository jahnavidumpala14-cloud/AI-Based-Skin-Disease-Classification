
import os
import hashlib
import shutil
import random
from pathlib import Path
from collections import defaultdict

# Original and new dataset paths
SOURCE = Path("dataset_split")
DEST = Path("dataset_clean")

CLASSES = [
    "acne",
    "eczema",
    "healthy",
    "psoriasis",
    "ringworm"
]

random.seed(42)

# Stop if destination already exists
if DEST.exists():
    raise FileExistsError(
        "dataset_clean already exists. "
        "Rename or inspect it before running again."
    )

# Calculate image hash
def get_hash(file_path):
    sha = hashlib.sha256()

    with open(file_path, "rb") as f:
        sha.update(f.read())

    return sha.hexdigest()


# Collect unique images by class
unique_images = defaultdict(dict)

for split in ["train", "validation", "test"]:

    for disease in CLASSES:

        folder = SOURCE / split / disease

        for image in folder.iterdir():

            if not image.is_file():
                continue

            image_hash = get_hash(image)

            if image_hash not in unique_images[disease]:
                unique_images[disease][image_hash] = image

print("Duplicate removal completed.")

# Create clean dataset
for split in ["train", "validation", "test"]:
    for disease in CLASSES:
        (DEST / split / disease).mkdir(
            parents=True,
            exist_ok=True
        )

# Split unique images
for disease in CLASSES:

    images = list(unique_images[disease].values())
    random.shuffle(images)

    total = len(images)

    train_end = int(total * 0.70)
    val_end = int(total * 0.85)

    split_data = {
        "train": images[:train_end],
        "validation": images[train_end:val_end],
        "test": images[val_end:]
    }

    for split, files in split_data.items():

        for index, image in enumerate(files):

            destination = (
                DEST / split / disease /
                f"{disease}_{index}{image.suffix.lower()}"
            )

            shutil.copy2(image, destination)

    print(f"{disease}: {total} unique images")

print("\nClean dataset created successfully!")
print("Original dataset remains unchanged.")
