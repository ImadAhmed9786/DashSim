"""Generates a sleek multi-size DashSim.ico application icon using Pillow."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw


def build_icon(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Rounded dark-blue badge
    draw.rounded_rectangle([12, 12, size - 12, size - 12], radius=56, fill=(10, 18, 36, 255), outline=(56, 189, 248, 255), width=8)

    # Perspective road trapezoid
    draw.polygon([(94, 82), (162, 82), (218, 224), (38, 224)], fill=(30, 41, 59, 255))
    # Center dashed road line
    for y0, y1 in [(96, 118), (134, 162), (180, 212)]:
        draw.rectangle([123, y0, 133, y1], fill=(56, 189, 248, 255))

    # Pothole + ADAS detection square
    draw.ellipse([78, 152, 116, 174], fill=(244, 63, 94, 255))
    draw.rectangle([72, 144, 122, 182], outline=(52, 211, 153, 255), width=5)

    # Top glowing sensor arc
    draw.arc([72, 34, 184, 118], start=205, end=335, fill=(56, 189, 248, 255), width=8)
    draw.ellipse([116, 62, 140, 86], fill=(52, 211, 153, 255))

    img.save(out_path, format="ICO", sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])


if __name__ == "__main__":
    build_icon(Path(__file__).resolve().parent / "dashsim.ico")
    print("Icon created!")
