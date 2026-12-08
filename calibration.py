"""Shows a calibration pattern on the installation's screen, to see from one photo
which part of the picture the LED wall shows, and whether it is scaled.

  python calibration.py                  # writes calibration.png and shows it until Esc
  python calibration.py --seconds 1800   # and quits by itself after 30 minutes
  python calibration.py --no-show        # only writes calibration.png

Stop the mirror first (systemctl stop transformirror). The pattern goes on the
screen named by "screen" in settings.json, with its origin at the top left, like
the mirror's square (display_size, 504x504):

* The square is coloured blocks of 64 px, named like a chessboard: columns A, B, ...
  from the left, rows 1, 2, ... from the top (A to H and 1 to 8 for 504, the last
  ones cut short by the edge of the square). Each block is split into four 32 px
  squares of two shades. Outside the square the blocks are grey and the names go
  on (J, K, ... and 10, 11, ...), so if the wall shows more than the square, it is
  plain to see how much more.
* Around the inside of the square's edges is a 32 px frame of 4 px bands, from the
  edge in: white, red, orange, yellow, green, cyan, blue, black. Where the wall cuts
  an edge off, the first band that can be seen says how many pixels are missing:
  no white is 4 or more, no red 8 or more, and so on.
* The block in the middle (E5 for 504) has 1 px stripes (vertical at the top left, horizontal at
  the top right), a 1 px checkerboard (bottom left) and 2 px stripes (bottom right).
  Shown one pixel to one LED they are crisp; if the picture is scaled they blur or
  make moire patterns.
"""

import argparse
import colorsys
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
BLOCK = 64
BAND = 4
BANDS = [(255, 255, 255), (255, 0, 0), (255, 140, 0), (255, 255, 0), (0, 255, 0), (0, 255, 255), (0, 0, 255), (0, 0, 0)]


def column_name(index):
    """0 -> A, 25 -> Z, 26 -> AA."""
    name = ""
    index += 1
    while index:
        index, rest = divmod(index - 1, 26)
        name = chr(ord("A") + rest) + name
    return name


def rgb(red, green, blue):
    return int(red * 255), int(green * 255), int(blue * 255)


def make_pattern(width, height, square, font_path):
    image = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(image)
    draw.fontmode = "1"
    font = ImageFont.truetype(str(font_path), 32)
    columns, rows = -(-width // BLOCK), -(-height // BLOCK)
    square_columns = -(-square // BLOCK)
    half = BLOCK // 2

    for row in range(rows):
        for column in range(columns):
            x, y = column * BLOCK, row * BLOCK
            grey = (90, 90, 90), (60, 60, 60)
            hue = column / square_columns
            saturation = 0.75 if row % 2 == 0 else 0.45
            colour = rgb(*colorsys.hsv_to_rgb(hue, saturation, 0.9)), rgb(*colorsys.hsv_to_rgb(hue, saturation, 0.6))
            for sub_y in (0, 1):
                for sub_x in (0, 1):
                    left, top = x + sub_x * half, y + sub_y * half
                    right, bottom = left + half - 1, top + half - 1
                    shade = (sub_x + sub_y) % 2
                    draw.rectangle((left, top, right, bottom), fill=grey[shade])
                    # Colour only inside the square, so that anything outside it is grey.
                    if left < square and top < square:
                        draw.rectangle((left, top, min(right, square - 1), min(bottom, square - 1)), fill=colour[shade])

    # The middle block: lines one and two pixels wide, to show scaling.
    x0 = y0 = (square_columns // 2) * BLOCK
    for i in range(half):
        draw.line((x0 + i, y0, x0 + i, y0 + half - 1), fill=(255, 255, 255) if i % 2 == 0 else (0, 0, 0))
        draw.line((x0 + half, y0 + i, x0 + BLOCK - 1, y0 + i), fill=(255, 255, 255) if i % 2 == 0 else (0, 0, 0))
        for j in range(half):
            draw.point((x0 + i, y0 + half + j), fill=(255, 255, 255) if (i + j) % 2 == 0 else (0, 0, 0))
        draw.line((x0 + half + i, y0 + half, x0 + half + i, y0 + BLOCK - 1), fill=(255, 255, 255) if i // 2 % 2 == 0 else (0, 0, 0))

    # The frame of bands around the inside of the square's edges.
    for number, colour in enumerate(BANDS):
        inset = number * BAND
        draw.rectangle((inset, inset, square - 1 - inset, square - 1 - inset), outline=colour, width=BAND)

    # Block names, in white with a black outline so they read on every colour.
    for row in range(rows):
        for column in range(columns):
            if (column, row) == (square_columns // 2, square_columns // 2):
                continue
            centre = (column * BLOCK + half, row * BLOCK + half)
            name = f"{column_name(column)}{row + 1}"
            draw.text(centre, name, font=font, fill=(255, 255, 255), anchor="mm", stroke_width=2, stroke_fill=(0, 0, 0))
    return image


def show(path, settings, seconds):
    import pyglet

    from local_direct import DEFAULT_SETTINGS, select_screen

    screens = pyglet.display.get_display().get_screens()
    screen, output = select_screen(screens, {**DEFAULT_SETTINGS, **settings}["screen"])
    print(f"showing {path.name} on {screen.width}x{screen.height} at {screen.x},{screen.y} {output or ''}", flush=True)
    window = pyglet.window.Window(fullscreen=True, screen=screen, caption="Transformirror calibration")
    window.set_mouse_visible(False)
    image = pyglet.image.load(str(path))

    @window.event
    def on_draw():
        window.clear()
        image.blit(0, window.height - image.height)

    @window.event
    def on_key_press(symbol, modifiers):
        if symbol == pyglet.window.key.ESCAPE:
            pyglet.app.exit()

    if seconds:
        pyglet.clock.schedule_once(lambda _dt: pyglet.app.exit(), seconds)
    pyglet.app.run()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--settings", default=str(ROOT / "settings.json"))
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--square", type=int, help="the square's size; display_size from the settings if left out")
    parser.add_argument("--font", default=str(ROOT / "fonts" / "PixelOperator.ttf"))
    parser.add_argument("--out", default=str(ROOT / "calibration.png"))
    parser.add_argument("--seconds", type=float, help="quit after this long")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    # local_direct (for its defaults) needs an X display to import, so only show() uses it.
    settings = json.loads(Path(args.settings).read_text())
    square = args.square or int(settings.get("display_size", 576))
    out = Path(args.out)
    make_pattern(args.width, args.height, square, args.font).save(out)
    print(f"wrote {out}", flush=True)
    if not args.no_show:
        show(out, settings, args.seconds)


if __name__ == "__main__":
    main()
