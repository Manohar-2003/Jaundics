"""
ScleraAI - Phase 3: Reviewable sclera mask annotation
------------------------------------------------------
Reads only single-eye images accepted by Phase 2. It does not run face
detection. Because the current automatic masks include eyelid and skin,
this version asks the user to mark visible sclera and saves a separate
reviewed result set without replacing the earlier automatic outputs.

Controls in the image window:
  Left-drag: paint visible sclera
  Right-drag: erase mask pixels
  [ / ]: decrease / increase brush size
  U: undo the last stroke
  C: clear this image's mask
  Enter: save mask and continue
  N: skip this image
  Q or Esc: stop processing
"""

from pathlib import Path
import csv

import cv2
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = (
    BASE_DIR
    / "phase-2_Eye_and_sclera_dectection"
    / "quality_results"
    / "accepted"
)

# Keep the previous automatic masks and report unchanged.
OUTPUT_DIR = BASE_DIR / "sclera_detection_review_results"
EYE_CROPS_DIR = OUTPUT_DIR / "eye_crops"
MASKS_DIR = OUTPUT_DIR / "sclera_masks"
OVERLAYS_DIR = OUTPUT_DIR / "overlays"
REPORT_PATH = OUTPUT_DIR / "sclera_detection_report.csv"

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
DISPLAY_MAX_WIDTH = 1100
MIN_BRUSH_RADIUS = 1
MAX_BRUSH_RADIUS = 12


def create_output_folders():
    for folder in (EYE_CROPS_DIR, MASKS_DIR, OVERLAYS_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def find_input_images():
    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"Input folder not found:\n{INPUT_DIR}\n\n"
            "Check that accepted eye images are saved inside "
            "quality_results\\accepted."
        )

    return sorted(
        path for path in INPUT_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def make_overlay(image, mask):
    overlay = image.copy()
    green = np.zeros_like(image)
    green[:, :] = (0, 255, 0)
    selected = mask > 0
    if np.any(selected):
        overlay[selected] = cv2.addWeighted(
            image[selected], 0.4, green[selected], 0.6, 0
        )
    return overlay


def annotate_sclera_mask(image, image_name):
    """Let the user paint the visible sclera mask on a zoomed image."""
    height, width = image.shape[:2]
    scale = min(4.0, DISPLAY_MAX_WIDTH / width)
    window_name = f"Mark visible sclera - {image_name}"
    mask = np.zeros((height, width), dtype=np.uint8)
    undo_stack = []
    brush_radius = 2
    active_stroke = None
    previous_point = None
    action = {"value": None}

    def image_point(display_x, display_y):
        x = int(round(display_x / scale))
        y = int(round(display_y / scale))
        return (
            min(max(x, 0), width - 1),
            min(max(y, 0), height - 1),
        )

    def draw_segment(start, end, value):
        cv2.line(
            mask,
            start,
            end,
            value,
            thickness=brush_radius * 2 + 1,
            lineType=cv2.LINE_8,
        )

    def on_mouse(event, display_x, display_y, flags, _):
        nonlocal active_stroke, previous_point
        point = image_point(display_x, display_y)

        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            undo_stack.append(mask.copy())
            active_stroke = 255 if event == cv2.EVENT_LBUTTONDOWN else 0
            previous_point = point
            draw_segment(point, point, active_stroke)
        elif event == cv2.EVENT_MOUSEMOVE and active_stroke is not None:
            if flags & cv2.EVENT_FLAG_LBUTTON:
                active_stroke = 255
            elif flags & cv2.EVENT_FLAG_RBUTTON:
                active_stroke = 0
            else:
                active_stroke = None

            if active_stroke is not None and previous_point is not None:
                draw_segment(previous_point, point, active_stroke)
                previous_point = point
        elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
            active_stroke = None
            previous_point = None

    print(f"\nAnnotating {image_name}")
    print("Paint only the visible sclera; leave iris, eyelids, lashes, and glare unpainted.")
    print("Left-drag paints, right-drag erases, U undo, C clear, Enter save, N skip, Q quit.")

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(
        window_name,
        int(round(width * scale)),
        int(round(height * scale)),
    )
    cv2.setMouseCallback(window_name, on_mouse)

    try:
        while True:
            display = cv2.resize(
                make_overlay(image, mask),
                (int(round(width * scale)), int(round(height * scale))),
                interpolation=cv2.INTER_NEAREST,
            )
            cv2.imshow(window_name, display)
            key = cv2.waitKey(20) & 0xFF

            if key in (10, 13):
                if np.any(mask):
                    action["value"] = "SAVE"
                    break
                print("Mask is empty; paint sclera, press N to skip, or Q to stop.")
            elif key in (ord("n"), ord("N")):
                action["value"] = "SKIP"
                break
            elif key in (ord("q"), ord("Q"), 27):
                action["value"] = "QUIT"
                break
            elif key in (ord("u"), ord("U")) and undo_stack:
                mask[:] = undo_stack.pop()
            elif key in (ord("c"), ord("C")):
                undo_stack.append(mask.copy())
                mask[:] = 0
            elif key in (ord("["), ord("{")):
                brush_radius = max(MIN_BRUSH_RADIUS, brush_radius - 1)
            elif key in (ord("]"), ord("}")):
                brush_radius = min(MAX_BRUSH_RADIUS, brush_radius + 1)

            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                action["value"] = "SKIP"
                break
    finally:
        cv2.destroyWindow(window_name)

    return mask, action["value"]


def write_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not save image: {path}")


def process_one_image(image_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Could not read image: {image_path}")

    mask, action = annotate_sclera_mask(image, image_path.name)
    height, width = image.shape[:2]

    if action == "QUIT":
        return None

    if action == "SKIP":
        return {
            "image_name": image_path.name,
            "width": width,
            "height": height,
            "mask_pixels": 0,
            "mask_percentage_of_crop": 0.0,
            "status": "SKIPPED",
            "reason": "No mask saved; image skipped by user",
        }

    mask_pixels = int(np.count_nonzero(mask))
    mask_percentage = 100.0 * mask_pixels / (width * height)
    overlay = make_overlay(image, mask)

    write_image(EYE_CROPS_DIR / image_path.name, image)
    write_image(MASKS_DIR / f"{image_path.stem}_mask.png", mask)
    write_image(OVERLAYS_DIR / f"{image_path.stem}_overlay.jpg", overlay)

    return {
        "image_name": image_path.name,
        "width": width,
        "height": height,
        "mask_pixels": mask_pixels,
        "mask_percentage_of_crop": round(mask_percentage, 2),
        "status": "MANUALLY_ANNOTATED",
        "reason": "Mask painted and saved by user; visually review the overlay",
    }


def write_report(rows):
    fieldnames = [
        "image_name",
        "width",
        "height",
        "mask_pixels",
        "mask_percentage_of_crop",
        "status",
        "reason",
    ]

    with REPORT_PATH.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    print("=" * 58)
    print("SCLERAAI - PHASE 3: REVIEWABLE SCLERA MASK ANNOTATION")
    print("=" * 58)
    print(f"Accepted eye images: {INPUT_DIR}")
    print("This workflow uses manual mask painting; it does not guess anatomy.")

    images = find_input_images()
    print(f"Images found: {len(images)}")
    if not images:
        print("No supported images found in the accepted folder.")
        return

    create_output_folders()
    report_rows = []

    for index, image_path in enumerate(images, start=1):
        print(f"\n[{index}/{len(images)}] {image_path.name}")
        try:
            result = process_one_image(image_path)
        except (OSError, cv2.error) as error:
            result = {
                "image_name": image_path.name,
                "width": "",
                "height": "",
                "mask_pixels": 0,
                "mask_percentage_of_crop": 0.0,
                "status": "ERROR",
                "reason": str(error),
            }
            print(f"ERROR: {error}")

        if result is None:
            break

        report_rows.append(result)
        write_report(report_rows)
        print(
            f"Status: {result['status']} | "
            f"Mask pixels: {result['mask_pixels']}"
        )

    print("\n" + "=" * 58)
    print("ANNOTATION SESSION FINISHED")
    print("=" * 58)
    print(f"Output folder: {OUTPUT_DIR}")
    print(f"CSV report: {REPORT_PATH}")
    print("Review each saved overlay before using its mask.")


if __name__ == "__main__":
    main()
