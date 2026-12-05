
import os
import hashlib
from pathlib import Path
from collections import defaultdict

# Dataset location
ROOT = Path(__file__).resolve().parent / "dataset_clean"

SPLITS = ["train", "validation", "test"]

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".gif"
}

# Store image hashes and their locations
image_hashes = defaultdict(list)

print("\n========== DATASET VERIFICATION ==========\n")

for split in SPLITS:

    split_path = ROOT / split

    if not split_path.exists():
        print(f"ERROR: {split} folder not found!")
        continue

    print(f"\n{split.upper()} DATASET")

    total = 0

    for class_folder in sorted(split_path.iterdir()):

        if not class_folder.is_dir():
            continue

        files = [
            f for f in class_folder.rglob("*")
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
        ]

        print(f"{class_folder.name}: {len(files)} images")

        total += len(files)

        for file in files:

            sha256 = hashlib.sha256()

            with open(file, "rb") as image:
                for chunk in iter(lambda: image.read(1024 * 1024), b""):
                    sha256.update(chunk)

            image_hashes[sha256.hexdigest()].append(
                (split, class_folder.name, str(file))
            )

    print("Total images:", total)

# Check duplicates across different splits
print("\n========== DUPLICATE CHECK ==========")

cross_split_duplicates = []

for locations in image_hashes.values():

    splits_found = set(item[0] for item in locations)

    if len(splits_found) > 1:
        cross_split_duplicates.append(locations)

print("Duplicate groups across splits:",
      len(cross_split_duplicates))

for i, group in enumerate(cross_split_duplicates[:20], 1):

    print(f"\nDuplicate group {i}:")

    for split, class_name, path in group:
        print(f"  {split} | {class_name} | {path}")

print("\n========== CHECK COMPLETED ==========")
