from pathlib import Path
import yaml

# ============================================
# STEP 2: DATASET STRUCTURE CREATION
# ============================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset"

# Classes for our e-waste detection system
CLASS_NAMES = [
    "PCB",
    "RAM",
    "Cable",
    "Charger",
    "Smartphone"
]

# Required folders
folders = [
    DATASET_DIR / "images" / "train",
    DATASET_DIR / "images" / "val",
    DATASET_DIR / "labels" / "train",
    DATASET_DIR / "labels" / "val"
]

print("=" * 60)
print("AI E-WASTE DATASET SETUP")
print("=" * 60)

# Create folders
for folder in folders:
    folder.mkdir(parents=True, exist_ok=True)
    print(f"[OK] {folder.relative_to(PROJECT_DIR)}")

# Create data.yaml
data = {
    "path": str(DATASET_DIR),
    "train": "images/train",
    "val": "images/val",
    "names": {
        index: name
        for index, name in enumerate(CLASS_NAMES)
    }
}

yaml_path = DATASET_DIR / "data.yaml"

with open(yaml_path, "w", encoding="utf-8") as file:
    yaml.dump(
        data,
        file,
        sort_keys=False,
        allow_unicode=True
    )

print("\n[OK] data.yaml created")
print("\nClasses:")

for index, name in enumerate(CLASS_NAMES):
    print(f"{index} -> {name}")

print("\nDataset setup completed successfully.")