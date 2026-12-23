from pathlib import Path
import cv2
import mediapipe as mp

# Original image
IMAGE_PATH = Path(
    "C:/Users/bvsmr/OneDrive/Pictures/Camera Roll 1/test_pic.jpg"
)

# Output folder
OUTPUT_DIR = Path("eye_crops")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Read image
image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

height, width = image.shape[:2]

# Eye landmark groups
eye_1_indices = [
    33, 133, 160, 159, 158, 157,
    173, 144, 145, 153, 154, 155
]

eye_2_indices = [
    362, 263, 387, 386, 385, 384,
    398, 373, 374, 380, 381, 382
]

mp_face_mesh = mp.solutions.face_mesh

with mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5
) as face_mesh:

    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_image)

    if not results.multi_face_landmarks:
        raise RuntimeError("No face detected in the image.")

    landmarks = results.multi_face_landmarks[0].landmark

    eye_groups = [
        ("eye_1.jpg", eye_1_indices),
        ("eye_2.jpg", eye_2_indices)
    ]

    for filename, indices in eye_groups:

        points = [
            (
                int(landmarks[i].x * width),
                int(landmarks[i].y * height)
            )
            for i in indices
        ]

        x_values = [point[0] for point in points]
        y_values = [point[1] for point in points]

        # Find eye boundaries
        x_min = min(x_values)
        x_max = max(x_values)
        y_min = min(y_values)
        y_max = max(y_values)

        eye_width = x_max - x_min
        eye_height = y_max - y_min

        # Add padding around the eye
        pad_x = int(eye_width * 0.25)
        pad_y = int(eye_height * 0.50)

        x_min = max(0, x_min - pad_x)
        x_max = min(width, x_max + pad_x)
        y_min = max(0, y_min - pad_y)
        y_max = min(height, y_max + pad_y)

        # Crop eye
        eye_crop = image[y_min:y_max, x_min:x_max]

        if eye_crop.size == 0:
            raise RuntimeError(f"Empty crop generated: {filename}")

        output_path = OUTPUT_DIR / filename

        if not cv2.imwrite(str(output_path), eye_crop):
            raise RuntimeError(f"Could not save: {output_path}")

        print(f"Saved: {output_path}")
        print(f"Crop dimensions: {eye_crop.shape[1]} x {eye_crop.shape[0]}")

print("\nEye cropping completed.")