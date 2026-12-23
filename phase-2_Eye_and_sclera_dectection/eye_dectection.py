
from pathlib import Path
import cv2
import mediapipe as mp

# 1. Project paths
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "face_landmarker.task"
OUTPUT_DIR = BASE_DIR / "eye_detection"
OUTPUT_DIR.mkdir(exist_ok=True)

IMAGE_PATH = Path(
    "C:/Users/bvsmr/OneDrive/Pictures/Camera Roll 1/test_pic.jpg"
)

# 2. Check required files
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

if not IMAGE_PATH.exists():
    raise FileNotFoundError(
        f"Image not found: {IMAGE_PATH}"
    )

# 3. Load image
image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise ValueError("Unable to read input image.")

height, width = image.shape[:2]

# 4. Configure Face Landmarker
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=RunningMode.IMAGE,
    num_faces=1
)

# 5. Detect face landmarks
mp_image = mp.Image.create_from_file(str(IMAGE_PATH))

with FaceLandmarker.create_from_options(options) as detector:

    results = detector.detect(mp_image)

# 6. Check detection
if not results.face_landmarks:
    print("No face detected. Try another clear image.")

else:
    landmarks = results.face_landmarks[0]

    # Eye landmark groups
    eye_groups = {
        "eye_1": [33, 133, 160, 159, 158, 157,
                  173, 144, 145, 153, 154, 155],

        "eye_2": [362, 263, 387, 386, 385, 384,
                  398, 373, 374, 380, 381, 382]
    }

    output_image = image.copy()

    # 7. Draw eye regions and save crops
    for eye_name, indices in eye_groups.items():

        points = []

        for index in indices:
            landmark = landmarks[index]

            x = round(landmark.x * width)
            y = round(landmark.y * height)

            points.append((x, y))

        x_min = max(0, min(p[0] for p in points) - 15)
        y_min = max(0, min(p[1] for p in points) - 15)
        x_max = min(width, max(p[0] for p in points) + 15)
        y_max = min(height, max(p[1] for p in points) + 15)

        eye_crop = image[y_min:y_max, x_min:x_max]

        if eye_crop.size == 0:
            print(f"Invalid crop: {eye_name}")
            continue

        cv2.rectangle(
            output_image,
            (x_min, y_min),
            (x_max, y_max),
            (0, 255, 0),
            2
        )

        cv2.imwrite(
            str(OUTPUT_DIR / f"{eye_name}.jpg"),
            eye_crop
        )

        print(f"Saved {eye_name}")

    # 8. Save annotated image
    result_path = OUTPUT_DIR / "detected_eyes.jpg"

    cv2.imwrite(str(result_path), output_image)

    print("Face detection completed.")
    print(f"Result saved: {result_path}")

    cv2.imshow("Detected Eyes", output_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
