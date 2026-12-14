from pathlib import Path
from PIL import Image
from collections import Counter
import yaml

# ============================================
# STEP 2: DATASET EVALUATION
# ============================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset"

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}

LABEL_EXTENSIONS = {".txt"}

# Expected YOLO classes
CLASS_NAMES = [
    "PCB",
    "RAM",
    "Cable",
    "Charger",
    "Smartphone"
]

NUM_CLASSES = len(CLASS_NAMES)


def get_images(folder):
    """Return all supported images from a folder."""
    if not folder.exists():
        return []

    return [
        file for file in folder.rglob("*")
        if file.suffix.lower() in IMAGE_EXTENSIONS
    ]


def check_images(image_files):
    """Check whether images can be opened."""
    valid = 0
    corrupted = []

    for image_file in image_files:
        try:
            with Image.open(image_file) as img:
                img.verify()
            valid += 1
        except Exception:
            corrupted.append(image_file)

    return valid, corrupted


def read_label_file(label_file):
    """
    Read YOLO labels and validate their format.
    Returns:
        valid_lines
        invalid_lines
        class_counter
    """

    valid_lines = 0
    invalid_lines = 0
    class_counter = Counter()

    try:
        with open(label_file, "r", encoding="utf-8") as file:
            lines = file.readlines()

        for line_number, line in enumerate(lines, start=1):

            line = line.strip()

            # Ignore empty lines
            if not line:
                continue

            parts = line.split()

            # YOLO detection requires 5 values
            if len(parts) != 5:
                invalid_lines += 1
                continue

            try:
                class_id = int(parts[0])

                x = float(parts[1])
                y = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])

            except ValueError:
                invalid_lines += 1
                continue

            # Check class
            if not (0 <= class_id < NUM_CLASSES):
                invalid_lines += 1
                continue

            # Check normalized coordinates
            if not (0 <= x <= 1):
                invalid_lines += 1
                continue

            if not (0 <= y <= 1):
                invalid_lines += 1
                continue

            if not (0 < width <= 1):
                invalid_lines += 1
                continue

            if not (0 < height <= 1):
                invalid_lines += 1
                continue

            valid_lines += 1
            class_counter[class_id] += 1

    except Exception:
        invalid_lines += 1

    return valid_lines, invalid_lines, class_counter


def evaluate_split(split):
    """Evaluate train or validation dataset."""

    image_dir = DATASET_DIR / "images" / split
    label_dir = DATASET_DIR / "labels" / split

    print("\n" + "-" * 60)
    print(f"{split.upper()} DATASET")
    print("-" * 60)

    images = get_images(image_dir)

    print(f"Images found: {len(images)}")

    valid_images, corrupted_images = check_images(images)

    print(f"Valid images: {valid_images}")
    print(f"Corrupted images: {len(corrupted_images)}")

    missing_labels = []
    valid_labels = 0
    invalid_labels = 0
    class_counter = Counter()

    for image in images:

        label_file = label_dir / f"{image.stem}.txt"

        if not label_file.exists():
            missing_labels.append(image)
            continue

        valid, invalid, counts = read_label_file(label_file)

        valid_labels += valid
        invalid_labels += invalid
        class_counter.update(counts)

    print(f"Missing labels: {len(missing_labels)}")
    print(f"Valid annotations: {valid_labels}")
    print(f"Invalid annotations: {invalid_labels}")

    print("\nClass distribution:")

    for class_id, class_name in enumerate(CLASS_NAMES):
        count = class_counter[class_id]
        print(f"{class_id} -> {class_name:<12}: {count}")

    return {
        "images": len(images),
        "valid_images": valid_images,
        "corrupted_images": len(corrupted_images),
        "missing_labels": len(missing_labels),
        "valid_annotations": valid_labels,
        "invalid_annotations": invalid_labels,
        "class_counter": class_counter
    }


def main():

    print("=" * 60)
    print("AI E-WASTE DATASET EVALUATION")
    print("=" * 60)

    train_result = evaluate_split("train")
    val_result = evaluate_split("val")

    # ========================================
    # FINAL EVALUATION
    # ========================================

    print("\n" + "=" * 60)
    print("FINAL DATASET REPORT")
    print("=" * 60)

    total_images = (
        train_result["images"] +
        val_result["images"]
    )

    total_corrupted = (
        train_result["corrupted_images"] +
        val_result["corrupted_images"]
    )

    total_missing = (
        train_result["missing_labels"] +
        val_result["missing_labels"]
    )

    total_invalid = (
        train_result["invalid_annotations"] +
        val_result["invalid_annotations"]
    )

    print(f"Total images       : {total_images}")
    print(f"Corrupted images   : {total_corrupted}")
    print(f"Missing labels     : {total_missing}")
    print(f"Invalid annotations: {total_invalid}")

    print("\nClass distribution:")

    total_classes = (
        train_result["class_counter"] +
        val_result["class_counter"]
    )

    for class_id, class_name in enumerate(CLASS_NAMES):
        print(
            f"{class_name:<12}: "
            f"{total_classes[class_id]}"
        )

    # ========================================
    # QUALITY CHECK
    # ========================================

    problems = []

    if total_images == 0:
        problems.append("No images found.")

    if total_corrupted > 0:
        problems.append("Corrupted images found.")

    if total_missing > 0:
        problems.append("Images without labels found.")

    if total_invalid > 0:
        problems.append("Invalid YOLO annotations found.")

    for class_id, class_name in enumerate(CLASS_NAMES):
        if total_classes[class_id] == 0:
            problems.append(
                f"No annotations found for class: {class_name}"
            )

    print("\n" + "=" * 60)

    if problems:
        print("DATASET STATUS: NOT READY")
        print("=" * 60)

        for problem in problems:
            print(f"[!] {problem}")

    else:
        print("DATASET STATUS: READY FOR TRAINING")
        print("=" * 60)
        print("[✓] Images are valid")
        print("[✓] Labels are present")
        print("[✓] YOLO annotations are valid")
        print("[✓] All classes are represented")


if __name__ == "__main__":
    main()