from pathlib import Path
from ultralytics import YOLO

# ============================================
# E-WASTE MODEL VALIDATION
# ============================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_DIR
    / "results"
    / "ewaste_detection"
    / "weights"
    / "best.pt"
)

DATASET_FILE = (
    PROJECT_DIR
    / "dataset"
    / "data.yaml"
)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found:\n{MODEL_PATH}\n"
        "Train the model first."
    )

if not DATASET_FILE.exists():
    raise FileNotFoundError(
        f"Dataset file not found:\n{DATASET_FILE}"
    )

print("=" * 60)
print("E-WASTE MODEL VALIDATION")
print("=" * 60)

# Load trained model
model = YOLO(str(MODEL_PATH))

print("\n[OK] Trained model loaded.")

# Validate model
metrics = model.val(
    data=str(DATASET_FILE),
    imgsz=640,
    batch=8,
    device="auto",
    plots=True
)

print("\n" + "=" * 60)
print("VALIDATION RESULTS")
print("=" * 60)

print(f"mAP50     : {metrics.box.map50:.4f}")
print(f"mAP50-95  : {metrics.box.map:.4f}")
print(f"Precision : {metrics.box.mp:.4f}")
print(f"Recall    : {metrics.box.mr:.4f}")

print("\nValidation completed.")