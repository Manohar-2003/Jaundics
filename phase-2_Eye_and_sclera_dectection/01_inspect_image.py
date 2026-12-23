
from pathlib import Path
import cv2

# 1. Define the input image path
image_path = Path("C:/Users/bvsmr/OneDrive/Pictures/Camera Roll 1/test_pic.jpg")

# 2. Check whether the image exists
if not image_path.exists():
    raise FileNotFoundError(
        f"Image not found: {image_path.resolve()}"
    )

# 3. Load the image
image = cv2.imread(str(image_path))

if image is None:
    raise ValueError("OpenCV could not read the image.")

# 4. Get image dimensions
height, width, channels = image.shape

# 5. Display image information
print("IMAGE INSPECTION REPORT")
print("-----------------------")
print(f"Width       : {width} pixels")
print(f"Height      : {height} pixels")
print(f"Channels    : {channels}")
print(f"Image shape : {image.shape}")
print(f"Data type   : {image.dtype}")

# 6. Display the original image
cv2.imshow("Original Eye Image", image)

print("\nPress any key to close the image window.")
cv2.waitKey(0)
cv2.destroyAllWindows()
