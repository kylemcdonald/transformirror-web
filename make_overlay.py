"""Makes the overlay: a white border around the image with the credits in the bottom border.

  python make_overlay.py    # writes overlay-tokyo-bay.png, 504x504 with an 18 px border

The middle is transparent, so the image shows through. The text is Pixel Operator
(fonts/, CC0) at 16 px, drawn without smoothing, so every pixel is either black or
white. It starts where the left border ends, and its ink is centered in the bottom border.
"""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
TEXT = "Transformirror (TokyoBay Light Wish ver.) Daito MANABE and Kyle McDONALD"


def make_overlay(size, border, text, font_path, font_size):
    image = Image.new("RGBA", (size, size), (255, 255, 255, 255))
    ImageDraw.Draw(image).rectangle((border, border, size - border - 1, size - border - 1), fill=(0, 0, 0, 0))
    # Draw the text once on its own, without anti-aliasing, to find where its ink
    # really is: textbbox can be a pixel off from what fontmode "1" draws.
    font = ImageFont.truetype(str(font_path), font_size)
    mask = Image.new("1", (size * 2, font_size * 4), 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.fontmode = "1"
    mask_draw.text((font_size, font_size), text, font=font, fill=1)
    left, top, right, bottom = mask.getbbox()
    ink = mask.crop((left, top, right, bottom))
    if ink.width > size - 2 * border:
        raise ValueError(f"the text is {ink.width} px wide, wider than the image ({size - 2 * border} px)")
    y = size - border + (border - ink.height) // 2
    image.paste((0, 0, 0, 255), (border, y), ink)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, default=504)
    parser.add_argument("--border", type=int, default=18)
    parser.add_argument("--text", default=TEXT)
    parser.add_argument("--font", default=str(ROOT / "fonts" / "PixelOperator.ttf"))
    parser.add_argument("--font-size", type=int, default=16)
    parser.add_argument("--out", default=str(ROOT / "overlay-tokyo-bay.png"))
    args = parser.parse_args()
    make_overlay(args.size, args.border, args.text, args.font, args.font_size).save(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
