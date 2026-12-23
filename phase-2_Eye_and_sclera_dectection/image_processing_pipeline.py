
from pathlib import Path
from datetime import datetime
import csv
import cv2
import mediapipe as mp
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = BASE_DIR / "quality_results"
ACCEPTED_DIR = RESULTS_DIR / "accepted"
REVIEW_DIR = RESULTS_DIR / "review"
REJECTED_DIR = RESULTS_DIR / "rejected"

REPORT_PATH = RESULTS_DIR / "quality_report.csv"

SUPPORTED_FORMATS = (
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
)

# Initial thresholds: calibrate using your dataset.
MIN_WIDTH = 150
MIN_HEIGHT = 80
MIN_SHARPNESS = 50.0
MIN_BRIGHTNESS = 60.0
MAX_BRIGHTNESS = 200.0
MIN_CONTRAST = 20.0
MAX_GLARE_RATIO = 0.15

EYE_1_INDICES = [
    33, 133, 160, 159, 158, 157,
    173, 144, 145, 153, 154, 155
]

EYE_2_INDICES = [
    362, 263, 387, 386, 385, 384,
    398, 373, 374, 380, 381, 382
]


# ==================================================
# 2. CREATE OUTPUT FOLDERS
# ==================================================

for folder in [
    ACCEPTED_DIR,
    REVIEW_DIR,
    REJECTED_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)


# ==================================================
# 3. DISPLAY IMAGE AT A SUITABLE SIZE
# ==================================================

def fit_for_display(image, max_width=1000, max_height=700):

    height, width = image.shape[:2]

    scale = min(
        max_width / width,
        max_height / height,
        1.0
    )

    if scale == 1.0:
        return image.copy()

    new_width = int(width * scale)
    new_height = int(height * scale)

    return cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )


# ==================================================
# 4. MANUAL IMAGE CONFIRMATION
# ==================================================

def confirm_image(image):

    preview = fit_for_display(image)

    cv2.namedWindow(
        "Confirm Face Image",
        cv2.WINDOW_NORMAL
    )

    cv2.imshow(
        "Confirm Face Image",
        preview
    )

    print("\nIMAGE PREVIEW")
    print("Press Y to ACCEPT the image.")
    print("Press N or ESC to REJECT the image.")

    key = cv2.waitKey(0) & 0xFF

    cv2.destroyWindow("Confirm Face Image")

    if key in (ord("y"), ord("Y")):
        print("Image manually accepted.")
        return True

    print("Image rejected by user.")
    return False


# ==================================================
# 5. CAMERA CAPTURE
# ==================================================

def capture_camera():

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        camera.release()
        print("Could not open the camera.")
        return None

    print("\nCAMERA MODE")
    print("Press SPACE to capture.")
    print("Press ESC to cancel.")

    captured_image = None

    try:

        while True:

            success, frame = camera.read()

            if not success:
                print("Could not read camera frame.")
                break

            display = fit_for_display(frame)

            cv2.putText(
                display,
                "SPACE: Capture | ESC: Cancel",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.imshow("ScleraAI Camera", display)

            key = cv2.waitKey(1) & 0xFF

            if key == 32:  # SPACE
                captured_image = frame.copy()
                break

            if key == 27:  # ESC
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()

    return captured_image


# ==================================================
# 6. SELECT IMAGE SOURCE
# ==================================================

def select_image_source():

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    try:

        choice = messagebox.askyesnocancel(
            "ScleraAI Image Input",
            "YES = Capture using camera\n"
            "NO = Upload existing image\n"
            "CANCEL = Exit",
            parent=root
        )

        if choice is None:
            return None, None, None

        if choice is True:

            image = capture_camera()

            if image is None:

                use_upload = messagebox.askyesno(
                    "Camera unavailable",
                    "Camera could not capture an image.\n"
                    "Would you like to upload an image instead?",
                    parent=root
                )

                if use_upload:
                    choice = False
                else:
                    return None, None, None

            else:
                return image, "Camera", "camera_capture"

        if choice is False:

            image_path = filedialog.askopenfilename(
                title="Select a face image",
                filetypes=[
                    (
                        "Image files",
                        "*.jpg *.jpeg *.png *.bmp *.webp"
                    ),
                    ("All files", "*.*")
                ],
                parent=root
            )

            if not image_path:
                print("No image selected.")
                return None, None, None

            image_path = Path(image_path)

            if image_path.suffix.lower() not in SUPPORTED_FORMATS:
                print("Unsupported image format.")
                return None, None, None

            image = cv2.imread(str(image_path))

            if image is None:
                print("Image is corrupted or unreadable.")
                return None, None, None

            return image, "Upload", image_path.name

    finally:
        root.destroy()

    return None, None, None


# ==================================================
# 7. VALIDATE IMAGE
# ==================================================

def validate_image(image):

    if image is None:
        return "No image was provided."

    if not isinstance(image, np.ndarray):
        return "Invalid image data."

    if image.size == 0:
        return "Image is empty."

    if image.ndim != 3 or image.shape[2] != 3:
        return "Image must have three colour channels."

    height, width = image.shape[:2]

    if width < 100 or height < 100:
        return "Original image resolution is too small."

    if not np.isfinite(image).all():
        return "Image contains invalid pixel values."

    return None


# ==================================================
# 8. FACE AND EYE DETECTION
# ==================================================

def detect_eyes(image):

    height, width = image.shape[:2]

    rgb_image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=2,
        refine_landmarks=True,
        min_detection_confidence=0.5
    ) as face_mesh:

        results = face_mesh.process(rgb_image)

    if not results.multi_face_landmarks:
        return None, "No face detected."

    if len(results.multi_face_landmarks) != 1:
        return None, "Multiple faces detected."

    face = results.multi_face_landmarks[0]

    eye_groups = {
        "eye_1": EYE_1_INDICES,
        "eye_2": EYE_2_INDICES
    }

    eye_crops = {}

    for eye_name, indices in eye_groups.items():

        points = []

        for index in indices:

            landmark = face.landmark[index]

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            points.append((x, y))

        x_values = [p[0] for p in points]
        y_values = [p[1] for p in points]

        x_min = min(x_values)
        x_max = max(x_values)
        y_min = min(y_values)
        y_max = max(y_values)

        eye_width = x_max - x_min
        eye_height = y_max - y_min

        if eye_width <= 0 or eye_height <= 0:
            eye_crops[eye_name] = None
            continue

        # Padding around the eye.
        pad_x = int(eye_width * 0.30)
        pad_y = int(eye_height * 0.60)

        x1 = max(0, x_min - pad_x)
        y1 = max(0, y_min - pad_y)

        x2 = min(width, x_max + pad_x)
        y2 = min(height, y_max + pad_y)

        crop = image[y1:y2, x1:x2]

        if crop.size == 0:
            eye_crops[eye_name] = None
        else:
            eye_crops[eye_name] = crop

    return eye_crops, None


# ==================================================
# 9. EYE IMAGE QUALITY CHECK
# ==================================================

def check_quality(eye_image):

    height, width = eye_image.shape[:2]

    gray = cv2.cvtColor(
        eye_image,
        cv2.COLOR_BGR2GRAY
    )

    sharpness = float(
        cv2.Laplacian(
            gray,
            cv2.CV_64F
        ).var()
    )

    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    # Approximate bright-pixel measurement.
    glare_ratio = float(
        np.mean(gray >= 245)
    )

    rejection_reasons = []
    review_reasons = []

    if width < MIN_WIDTH or height < MIN_HEIGHT:
        rejection_reasons.append("Insufficient resolution")

    if sharpness < MIN_SHARPNESS:
        rejection_reasons.append("Image is too blurry")

    if brightness < MIN_BRIGHTNESS:
        rejection_reasons.append("Image is too dark")

    elif brightness > MAX_BRIGHTNESS:
        rejection_reasons.append("Image is overexposed")

    if contrast < MIN_CONTRAST:
        review_reasons.append("Low contrast")

    if glare_ratio > MAX_GLARE_RATIO:
        review_reasons.append("Possible glare or reflection")

    if rejection_reasons:
        status = "REJECTED"

    elif review_reasons:
        status = "REVIEW"

    else:
        status = "ACCEPTED"

    return {
        "width": width,
        "height": height,
        "sharpness": round(sharpness, 2),
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "glare_ratio": round(glare_ratio, 4),
        "status": status,
        "reason": "; ".join(
            rejection_reasons + review_reasons
        )
    }


# ==================================================
# 10. SAVE EYE IMAGE
# ==================================================

def save_eye(crop, folder, filename):

    output_path = folder / filename

    success = cv2.imwrite(
        str(output_path),
        crop
    )

    if not success:
        raise OSError(
            f"Could not save image: {output_path}"
        )

    return output_path


# ==================================================
# 11. GENERATE CSV REPORT
# ==================================================

def generate_report(report_rows):

    fieldnames = [
        "image_name",
        "source_type",
        "eye_name",
        "width",
        "height",
        "sharpness",
        "brightness",
        "contrast",
        "glare_ratio",
        "status",
        "reason",
        "sclera_visibility"
    ]

    with REPORT_PATH.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(report_rows)


# ==================================================
# 12. MAIN PIPELINE
# ==================================================

def main():

    print("\n================================")
    print(" SCLERAAI IMAGE PROCESSING")
    print("================================")

    image, source_type, image_name = select_image_source()

    if image is None:
        print("Pipeline cancelled.")
        return

    # Manual confirmation before processing.
    if not confirm_image(image):
        print("Please select or capture another image.")
        return

    # Validate image.
    error = validate_image(image)

    if error:
        print("IMAGE VALIDATION FAILED:", error)
        return

    height, width = image.shape[:2]

    print(f"\nImage source: {source_type}")
    print(f"Image dimensions: {width} x {height}")

    # Face and eye detection.
    eye_crops, error = detect_eyes(image)

    if error:
        print("FACE DETECTION FAILED:", error)
        return

    report_rows = []

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Process both eyes separately.
    for eye_name, crop in eye_crops.items():

        if crop is None:

            report_rows.append({
                "image_name": image_name,
                "source_type": source_type,
                "eye_name": eye_name,
                "width": 0,
                "height": 0,
                "sharpness": "",
                "brightness": "",
                "contrast": "",
                "glare_ratio": "",
                "status": "REJECTED",
                "reason": "Eye crop could not be created",
                "sclera_visibility": "Not assessed"
            })

            print(f"\n{eye_name}: REJECTED")
            continue

        quality = check_quality(crop)

        filename = (
            f"{Path(image_name).stem}_"
            f"{eye_name}_{timestamp}.jpg"
        )

        if quality["status"] == "ACCEPTED":
            save_eye(crop, ACCEPTED_DIR, filename)

        elif quality["status"] == "REVIEW":
            save_eye(crop, REVIEW_DIR, filename)

        else:
            save_eye(crop, REJECTED_DIR, filename)

        report_rows.append({
            "image_name": image_name,
            "source_type": source_type,
            "eye_name": eye_name,
            "width": quality["width"],
            "height": quality["height"],
            "sharpness": quality["sharpness"],
            "brightness": quality["brightness"],
            "contrast": quality["contrast"],
            "glare_ratio": quality["glare_ratio"],
            "status": quality["status"],
            "reason": quality["reason"],
            "sclera_visibility": "Manual inspection required"
        })

        print(f"\n{eye_name}: {quality['status']}")
        print("Resolution:", quality["width"], "x", quality["height"])
        print("Sharpness:", quality["sharpness"])
        print("Brightness:", quality["brightness"])
        print("Contrast:", quality["contrast"])
        print("Glare ratio:", quality["glare_ratio"])
        print("Reason:", quality["reason"] or "No quality issue detected")

    # Generate CSV report.
    generate_report(report_rows)

    print("\n================================")
    print(" PIPELINE COMPLETED")
    print("================================")

    print("Accepted folder:", ACCEPTED_DIR)
    print("Review folder:", REVIEW_DIR)
    print("Rejected folder:", REJECTED_DIR)
    print("CSV report:", REPORT_PATH)


if __name__ == "__main__":
    main()
