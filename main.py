import os

# ==========================================
# AI-Based Smart E-Waste Metal Detection
# ==========================================

PROJECT_NAME = "AI-Based Smart E-Waste Metal Detection and Identification System"

print("=" * 60)
print(PROJECT_NAME)
print("=" * 60)

# Project folders
folders = [
    "dataset",
    "models",
    "src",
    "hardware",
    "results",
    "app"
]

print("\nChecking project folders...\n")

for folder in folders:
    if os.path.exists(folder):
        print(f"[✓] {folder} folder exists")
    else:
        os.makedirs(folder)
        print(f"[+] {folder} folder created")

print("\n" + "=" * 60)
print("Project setup completed successfully!")
print("=" * 60)

print("\nPlanned AI modules:")
print("1. E-Waste Detection")
print("2. Metal Detection")
print("3. Metal Identification")
print("4. Recovery Priority Prediction")
print("5. Smart Sorting")