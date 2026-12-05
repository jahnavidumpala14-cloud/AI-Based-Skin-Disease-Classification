
import hashlib
from pathlib import Path
from collections import defaultdict

ROOT = Path("dataset_clean")

hash_locations = defaultdict(list)

for split in ["train", "validation", "test"]:
    for disease in ROOT.joinpath(split).iterdir():

        for image in disease.iterdir():
            if not image.is_file():
                continue

            with open(image, "rb") as f:
                image_hash = hashlib.sha256(f.read()).hexdigest()

            hash_locations[image_hash].append(
                (split, disease.name, image.name)
            )

duplicates = {
    h: locations
    for h, locations in hash_locations.items()
    if len({x[0] for x in locations}) > 1
}

print("========== CLEAN DATASET VERIFICATION ==========")

for split in ["train", "validation", "test"]:
    total = sum(
        len(list((ROOT / split / disease).glob("*")))
        for disease in ["acne", "eczema", "healthy",
                        "psoriasis", "ringworm"]
    )
    print(f"{split}: {total} images")

print("Cross-split duplicate groups:", len(duplicates))

if len(duplicates) == 0:
    print("SUCCESS: No cross-split duplicates found!")
else:
    print("WARNING: Duplicates still exist.")
