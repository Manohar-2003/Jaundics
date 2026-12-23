
from pathlib import Path

# Dataset folder locations
dataset_path = Path("C:/Users/bvsmr/Downloads/Education/sclera/dataset/web_sourced")

normal_path = dataset_path / "normal"
yellow_path = dataset_path / "simulated_yellow"

# Supported image formats
extensions = {".jpg", ".jpeg", ".png"}

# Count images
normal_images = [
    file for file in normal_path.iterdir()
    if file.is_file() and file.suffix.lower() in extensions
]

yellow_images = [
    file for file in yellow_path.iterdir()
    if file.is_file() and file.suffix.lower() in extensions
]

# Display results
print("ScleraAI Dataset Report")
print("-----------------------")

print("Normal images:", len(normal_images))
print("Simulated yellow images:", len(yellow_images))
print("Total images:", len(normal_images) + len(yellow_images))
