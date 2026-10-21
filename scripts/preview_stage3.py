"""Create a contact sheet with one original per family and difficulty."""

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_engine.stage3.config import FAMILIES, FONT_DIR
from data_engine.stage3.dataset import read_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    rows = read_rows(args.dataset / "samples.jsonl")
    sheet = Image.new("RGB", (1440, 1500), "#d8dee5")
    draw = ImageDraw.Draw(sheet)
    face = ImageFont.truetype(str(FONT_DIR / "DejaVuSans.ttf"), 14)
    labels = ("count", "spatial", "angle", "arithmetic")
    for col, family in enumerate(FAMILIES):
        for level in range(1, 6):
            sample = next(row for row in rows if row["task_family"] == family and row["difficulty"] == level and row["variant"] == "original")
            with Image.open(args.dataset / sample["image_path"]) as image:
                image.thumbnail((350, 262))
                x, y = col * 360 + 5, (level - 1) * 300 + 30
                sheet.paste(image, (x, y))
            draw.text((col * 360 + 8, (level - 1) * 300 + 7), f"{labels[col]} | difficulty {level}", font=face, fill="#17232e")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
