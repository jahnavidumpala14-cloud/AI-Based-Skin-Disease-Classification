
import os
import shutil
import random

SOURCE_DIR = "raw_dataset/extracted"
DEST_DIR = "dataset"

categories = {
    "acne": "acne",
    "Eczema": "eczema",
    "Psoriasis": "psoriasis",
    "Ringworm": "ringworm",
    "normal": "healthy"
}

os.makedirs(DEST_DIR, exist_ok=True)

for source, destination in categories.items():

    source_path = os.path.join(SOURCE_DIR, source)
    destination_path = os.path.join(DEST_DIR, destination)

    os.makedirs(destination_path, exist_ok=True)

    if not os.path.exists(source_path):
        print(f"Missing folder: {source_path}")
        continue

    count = 0

    for filename in os.listdir(source_path):
        src = os.path.join(source_path, filename)

        if os.path.isfile(src):
            if filename.lower().endswith(
                (".jpg", ".jpeg", ".png", ".webp")
            ):
                shutil.copy2(
                    src,
                    os.path.join(destination_path, filename)
                )
                count += 1

    print(f"{destination}: {count} images")

print("\nDataset preparation completed!")
