from pathlib import Path
from ultralytics import YOLO

# ============================================
# AI E-WASTE DETECTION - MODEL TRAINING
# ============================================

# Project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Dataset configuration
DATASET_FILE = PROJECT_DIR / "dataset" / "data.yaml"

# Results directory
RESULTS_DIR = PROJECT_DIR / "results"

# --------------------------------------------
# Check dataset
# --------------------------------------------

if not DATASET_FILE.exists():
    raise FileNotFoundError(
        f"data.yaml not found:\n{DATASET_FILE}"
    )

print("=" * 60)
print("AI-BASED E-WASTE DETECTION")
print("YOLO MODEL TRAINING")
print("=" * 60)

print(f"\nDataset file:")
print(DATASET_FILE)

# --------------------------------------------
# Load pretrained YOLO model
# --------------------------------------------

print("\nLoading YOLO model...")

model = YOLO("yolo11n.pt")

print("[OK] YOLO model loaded")

# --------------------------------------------
# Train
# --------------------------------------------

print("\nStarting training...\n")

result = model.train(
    data=str(DATASET_FILE),

    # Training epochs
    epochs=50,

    # Image resolution
    imgsz=640,

    # Batch size
    batch=8,

    # Automatically select CPU/GPU
    device="auto",

    # Number of workers
    workers=2,

    # Save results
    project=str(RESULTS_DIR),

    # Experiment name
    name="ewaste_detection",

    # Save checkpoints
    save=True,

    # Validate during training
    val=True,

    # Stop if model does not improve
    patience=10,

    # Cache images in RAM when possible
    cache=False,

    # Random seed
    seed=42,

    # Verbose output
    verbose=True
)

# --------------------------------------------
# Training completed
# --------------------------------------------

BEST_MODEL = (
    RESULTS_DIR
    / "ewaste_detection"
    / "weights"
    / "best.pt"
)

print("\n" + "=" * 60)
print("TRAINING COMPLETED")
print("=" * 60)

if BEST_MODEL.exists():

    print("\n[OK] Best model created:")
    print(BEST_MODEL)

else:

    print("\n[WARNING] best.pt was not found.")