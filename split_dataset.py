
import os
import random
import shutil

SOURCE_DIR = "dataset"
OUTPUT_DIR = "dataset_split"

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

random.seed(42)

categories = [
    "acne",
    "eczema",
    "psoriasis",
    "ringworm",
    "healthy"
]

for category in categories:

    source_folder = os.path.join(SOURCE_DIR, category)

    images = [
        f for f in os.listdir(source_folder)
        if f.lower().endswith(
            (".jpg", ".jpeg", ".png", ".webp")
        )
    ]

    random.shuffle(images)

    total = len(images)

    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VAL_RATIO)

    splits = {
        "train": images[:train_end],
        "validation": images[train_end:val_end],
        "test": images[val_end:]
    }

    for split_name, files in splits.items():

        output_folder = os.path.join(
            OUTPUT_DIR, split_name, category
        )

        os.makedirs(output_folder, exist_ok=True)

        for file in files:
            shutil.copy2(
                os.path.join(source_folder, file),
                os.path.join(output_folder, file)
            )

        print(f"{category} - {split_name}: {len(files)}")

print("\nDataset splitting completed!")
