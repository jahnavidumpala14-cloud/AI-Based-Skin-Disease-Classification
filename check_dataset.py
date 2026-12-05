
import os

dataset_path = "dataset"

categories = [
    "acne",
    "eczema",
    "psoriasis",
    "ringworm",
    "healthy"
]

print("SKIN DISEASE DATASET CHECK")
print("--------------------------")

for category in categories:

    folder_path = os.path.join(dataset_path, category)

    # Create folder if missing or if it is not a directory
    if not os.path.isdir(folder_path):
        if os.path.exists(folder_path):
            os.remove(folder_path)

        os.makedirs(folder_path)

    images = [
        f for f in os.listdir(folder_path)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
        and os.path.isfile(os.path.join(folder_path, f))
    ]

    print(f"{category}: {len(images)} images")

print("--------------------------")
print("Dataset folders checked successfully!")
