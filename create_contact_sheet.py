
from pathlib import Path
from PIL import Image, ImageDraw
import math

dataset_path = Path("C:/Users/bvsmr/Downloads/Education/sclera/dataset/web_sourced")
output_path = Path("dataset_review")
output_path.mkdir(exist_ok=True)

for category in ["normal", "simulated_yellow"]:

    folder = dataset_path / category

    files = [
        f for f in folder.iterdir()
        if f.is_file() and f.suffix.lower() in
        [".jpg", ".jpeg", ".png", ".webp"]
    ]

    thumb_width = 180
    thumb_height = 130
    label_height = 30
    columns = 4
    rows = math.ceil(len(files) / columns)

    sheet = Image.new(
        "RGB",
        (columns * thumb_width,
         rows * (thumb_height + label_height)),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    for index, file in enumerate(files):
        with Image.open(file) as img:
            img = img.convert("RGB")
            img.thumbnail((thumb_width - 10, thumb_height - 10))

            x = (index % columns) * thumb_width
            y = (index // columns) * (thumb_height + label_height)

            sheet.paste(img, (x + 5, y + 5))
            draw.text(
                (x + 5, y + thumb_height),
                file.name[:24],
                fill="black"
            )

    sheet.save(output_path / f"{category}_contact_sheet.jpg")

print("Contact sheets created successfully.")
