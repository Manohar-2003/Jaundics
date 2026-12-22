
import cv2
import numpy as np

# Step 1: Open the eye image
image = cv2.imread("C:/Users/bvsmr/Downloads/Education/sclera/dataset_review/normal_contact_sheet.jpg")

if image is None:
    raise FileNotFoundError("Could not find eye.jpg")

# Step 2: Display the image
cv2.imshow("Original Eye Image", image)

# Step 3: Select the sclera region
print("Draw a rectangle around the white part of the eye.")
print("Avoid the iris, eyelids and reflections.")

roi = cv2.selectROI("Original Eye Image", image)

# Step 4: Close the selection window
cv2.destroyAllWindows()

x, y, width, height = roi

if width == 0 or height == 0:
    raise ValueError("No region selected.")

# Step 5: Extract selected pixels
sclera = image[y:y+height, x:x+width]

# Step 6: Convert BGR to RGB
sclera_rgb = cv2.cvtColor(sclera, cv2.COLOR_BGR2RGB)
# Convert BGR to LAB
sclera_lab = cv2.cvtColor(sclera, cv2.COLOR_BGR2LAB)

# Calculate average LAB values
mean_lab = np.mean(sclera_lab, axis=(0, 1))

print("Mean LAB:", mean_lab)

# Step 7: Calculate colour statistics
mean_rgb = np.mean(sclera_rgb, axis=(0, 1))
median_rgb = np.median(sclera_rgb, axis=(0, 1))

print("Mean RGB:", mean_rgb)
print("Median RGB:", median_rgb)

# Step 8: Display selected region
cv2.imshow("Selected Sclera Region", sclera)
cv2.waitKey(0)
cv2.destroyAllWindows()
