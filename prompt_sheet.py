"""Renders prompt files on photos of the site, as a page for review.

Takes the center square of each photo, scales it to 960x960 and runs it through
the Stylizer with each line of each prompt file, with the settings the installation
uses, so the results are 480x480. The photos should be at least 960 px square. Writes index.html and its images to one folder, and prints the page to a PDF
with Chromium if it is installed.

  python prompt_sheet.py --out-dir data/sheet --pdf odaiba-prompts.pdf \\
      --prompts "Period 1: Christmas" prompts-odaiba-santa.txt \\
      --prompts "Period 2: New Year" prompts-odaiba-sheep.txt \\
      --label prompts-odaiba-santa.txt 4 "modified: anime" \\
      photos/IMG_1058.JPG photos/IMG_1059.JPG

--label FILE NUMBER TEXT marks prompt NUMBER (counting from 1) of a prompt file, for
example to show which prompts changed since the last sheet.
"""

import argparse
import html
import os
import shutil
import subprocess
from pathlib import Path
from urllib.parse import quote

import cv2

from stylizer import Stylizer

JPEG_QUALITY = 80
COLUMNS = 3
STYLE = """
@page { size: letter; margin: 10mm; }
body { margin: 16px; background: #fff; color: #000; font: 10pt/1.35 system-ui, sans-serif; }
main { max-width: 150mm; margin: auto; }
h1 { font-size: 16pt; margin: 0 0 4px; }
h2 { font-size: 13pt; margin: 0 0 4px; }
section:has(h2) { break-before: page; }
section { break-inside: avoid; margin-bottom: 14px; }
section div { display: grid; grid-template-columns: repeat(%d, 1fr); gap: 3px; }
img { display: block; width: 100%%; }
p { margin: 0 0 4px; }
.label { color: #c00; font-weight: bold; }
.note { color: #555; margin-bottom: 10px; }
""" % COLUMNS


def load_square(path, size):
    """The center square of a photo, as a size x size RGB array."""
    image = cv2.imread(str(path))
    if image is None:
        raise SystemExit(f"could not read {path}")
    side = min(image.shape[:2])
    y, x = (image.shape[0] - side) // 2, (image.shape[1] - side) // 2
    square = cv2.resize(image[y : y + side, x : x + side], (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(square, cv2.COLOR_BGR2RGB)


def save(path, image):
    cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])


def block(names, text, heading=""):
    """The heading goes inside the block, so that it is not left at the foot of a page."""
    images = "".join(f'<img src="{name}" alt="">' for name in names)
    return f"<section>{heading}<p>{text}</p><div>{images}</div></section>"


def print_pdf(page, pdf):
    """Returns False if no Chromium is installed."""
    chromium = shutil.which("chromium") or shutil.which("chromium-browser") or shutil.which("google-chrome")
    if chromium is None:
        return False
    command = [chromium, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", page.as_uri()]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return True


def print_link(path):
    url = os.environ.get("AGENT_FILES_URL")
    if url:
        print(f"{url}/#{quote(str(path.resolve()))}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photos", nargs="+", type=Path)
    parser.add_argument("--prompts", nargs=2, action="append", required=True, metavar=("TITLE", "FILE"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--pdf", help="name of the PDF to write in the output folder")
    parser.add_argument("--title", default="Transformirror prompts")
    parser.add_argument("--label", nargs=3, action="append", default=[], metavar=("FILE", "NUMBER", "TEXT"))
    parser.add_argument("--size", type=int, default=960, help="the model's size")
    parser.add_argument("--output-size", type=int, default=480, help="what its results are downsampled to")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-compile", action="store_true", help="skip stable-fast")
    args = parser.parse_args()

    labels = {}
    for file, number, text in args.label:
        labels[(Path(file).name, int(number))] = text
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stylizer = Stylizer(size=args.size, output_size=args.output_size, seed=args.seed, compiled=not args.no_compile)
    frames = [load_square(path, args.size) for path in args.photos]
    names = [f"input-{path.stem}.jpg" for path in args.photos]
    for name, path in zip(names, args.photos):
        save(args.out_dir / name, load_square(path, stylizer.output_size))
    note = (
        f"The center square of {len(frames)} photos of the site, scaled to {args.size}x{args.size}, then SDXL Turbo "
        f"image-to-image with each prompt at the installation's settings, downsampled to "
        f"{stylizer.output_size}x{stylizer.output_size}. "
    )
    if labels:
        note += "Prompts marked in red have changed since the last version. "
    note += "Every prompt is followed by its result for each photo, in this order:"
    parts = [f"<h1>{html.escape(args.title)}</h1>", f'<p class="note">{note}</p>', block(names, "Photos")]

    count = 0
    for section, (title, path) in enumerate(args.prompts, 1):
        prompts = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        heading = f'<h2>{html.escape(title)}</h2><p class="note">{html.escape(Path(path).name)}, {len(prompts)} prompts</p>'
        for number, prompt in enumerate(prompts, 1):
            names = [f"{section}-{number:02}-{photo.stem}.jpg" for photo in args.photos]
            for name, frame in zip(names, frames):
                save(args.out_dir / name, stylizer(frame, prompt))
            label = labels.pop((Path(path).name, number), None)
            text = f"<b>{section}.{number}</b> "
            if label:
                text += f'<span class="label">[{html.escape(label)}]</span> '
            parts.append(block(names, text + html.escape(prompt), heading if number == 1 else ""))
            count += len(names)

    if labels:
        raise SystemExit(f"labels for prompts that do not exist: {sorted(labels)}")
    title = html.escape(args.title)
    page = args.out_dir / "index.html"
    page.write_text(
        f'<!doctype html><html lang="en"><meta charset="utf-8"><title>{title}</title>'
        f'<style>{STYLE}</style><main>{"".join(parts)}</main></html>\n',
        encoding="utf-8",
    )
    print(f"{count} images", flush=True)
    print_link(page)
    if args.pdf:
        pdf = args.out_dir / args.pdf
        if print_pdf(page.resolve(), pdf.resolve()):
            print_link(pdf)
        else:
            print("no Chromium found, so no PDF: print index.html from a browser instead", flush=True)


if __name__ == "__main__":
    main()
