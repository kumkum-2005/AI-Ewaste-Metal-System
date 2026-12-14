from pathlib import Path
from ultralytics import YOLO

# ============================================
# STEP 3 - TEST TRAINED MODEL
# ============================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_DIR
    / "results"
    / "ewaste_detection"
    / "weights"
    / "best.pt"
)

TEST_IMAGE = PROJECT_DIR / "test.jpg"

# ============================================
# Check files
# ============================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "Trained model not found. "
        "Train the model first."
    )

if not TEST_IMAGE.exists():
    raise FileNotFoundError(
        f"Test image not found: {TEST_IMAGE}"
    )

# ============================================
# Load model
# ============================================

model = YOLO(str(MODEL_PATH))

print("=" * 60)
print("E-WASTE DETECTION")
print("=" * 60)

# ============================================
# Prediction
# ============================================

results = model.predict(
    source=str(TEST_IMAGE),
    conf=0.40,
    save=True
)

# ============================================
# Display results
# ============================================

for result in results:

    print("\nDetected Objects:")

    if result.boxes is None or len(result.boxes) == 0:
        print("No e-waste object detected.")
        continue

    for box in result.boxes:

        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        class_name = result.names[class_id]

        print(
            f"Object: {class_name} | "
            f"Confidence: {confidence * 100:.2f}%"
        )

print("\nPrediction completed.")