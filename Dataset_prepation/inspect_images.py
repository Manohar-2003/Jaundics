
from pathlib import Path
from PIL import Image

dataset_path = Path("C:/Users/bvsmr/Downloads/Education/sclera/dataset/web_sourced")

for category in ["normal", "simulated_yellow"]:
    folder = dataset_path / category

    print(f"\n--- {category.upper()} ---")

    for file in folder.iterdir():
        if file.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        try:
            with Image.open(file) as img:
                print(
                    f"{file.name} | "
                    f"Format: {img.format} | "
                    f"Size: {img.size} | "
                    f"Mode: {img.mode}"
                )

        except Exception as error:
            print(f"ERROR: {file.name} - {error}")

'''
import cv2
from pathlib import Path

image_path = Path(
    r"C:/Users/bvsmr/Downloads/Education/sclera/dataset/web_sourced"
)

# Check whether the file exists
if not image_path.is_file():
    raise FileNotFoundError(f"Image not found: {image_path}")

# Read original image
image = cv2.imread(str(image_path))

if image is None:
    raise ValueError("OpenCV cannot read this image.")

# Get image information
height, width, channels = image.shape

print("\n========== IMAGE REPORT ==========")

print("File name:", image_path.name)
print("Width:", width)
print("Height:", height)
print("Channels:", channels)
print("File size:", round(image_path.stat().st_size / 1024, 2), "KB")

# Calculate brightness
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

print("Average brightness:", round(gray.mean(), 2))
print("Minimum brightness:", gray.min())
print("Maximum brightness:", gray.max())

# Save a resized preview for local inspection
scale = min(1, 1000 / max(height, width))

preview = cv2.resize(
    image,
    None,
    fx=scale,
    fy=scale,
    interpolation=cv2.INTER_AREA
)

output = Path("eye_inspection")
output.mkdir(exist_ok=True)

preview_path = output / "eye_preview.jpg"

cv2.imwrite(str(preview_path), preview)

print("\nPreview saved:", preview_path.resolve())

# Display original image
cv2.namedWindow("Original Eye Image", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Original Eye Image", 1000, 700)

cv2.imshow("Original Eye Image", preview)

print("\nPress any key to close the image window.")

cv2.waitKey(0)
cv2.destroyAllWindows()
'''