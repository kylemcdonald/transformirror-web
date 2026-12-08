"""Times the Stylizer on this machine, without a camera or a display.

  python benchmark.py                      # compiled, 960x960 down to 480, one UNet pass
  python benchmark.py --steps 4 --strength 0.5    # two passes from the same timestep
  python benchmark.py --no-compile
  python benchmark.py --image frames/sample.jpg --out result.jpg

Stop local_direct.py first: two models on one GPU slow each other down.
"""

import argparse
import time

import cv2
import numpy as np
import torch

from stylizer import Stylizer

DEFAULT_PROMPT = "Ukiyo-e portrait, Japanese woodblock print, bold outlines, vibrant flat colors, Mount Fuji in the background"


def load_image(path, size):
    if path is None:
        # Noise is the worst case for nothing here, but it is not a blank frame either.
        return np.random.default_rng(0).integers(0, 255, (size, size, 3), dtype=np.uint8)
    image = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    side = min(image.shape[:2])
    y, x = (image.shape[0] - side) // 2, (image.shape[1] - side) // 2
    return cv2.resize(image[y : y + side, x : x + side], (size, size), interpolation=cv2.INTER_AREA)


def timed(function, runs):
    times = []
    for _ in range(runs):
        torch.cuda.synchronize()
        started = time.perf_counter()
        result = function()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - started) * 1000)
    return result, float(np.median(times)), float(np.max(times))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, default=960)
    parser.add_argument("--output-size", type=int, default=480)
    parser.add_argument("--steps", type=int, default=2, help="as in settings.json")
    parser.add_argument("--strength", type=float, default=0.5, help="as in settings.json")
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--image", help="input image, center-cropped to a square")
    parser.add_argument("--out", help="where to save the stylized image")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    args = parser.parse_args()

    started = time.perf_counter()
    stylizer = Stylizer(
        size=args.size, output_size=args.output_size, steps=args.steps, strength=args.strength, compiled=not args.no_compile
    )
    print(f"loaded in {time.perf_counter() - started:.1f} s, compiled: {stylizer.compiled}", flush=True)
    print(f"{args.size}x{args.size} down to {stylizer.output_size}, {args.steps} steps at strength {args.strength}: {stylizer.passes} UNet passes, timesteps {stylizer.timesteps.tolist()}", flush=True)
    frame = load_image(args.image, args.size)
    started = time.perf_counter()
    stylizer(frame, args.prompt)
    stylizer.warmup()
    print(f"warmed up in {time.perf_counter() - started:.1f} s", flush=True)

    output, median, worst = timed(lambda: stylizer(frame, args.prompt), args.runs)
    print(f"whole frame: median {median:.1f} ms, max {worst:.1f} ms, {1000 / median:.1f} fps")

    with torch.inference_mode():
        pixels = torch.from_numpy(frame).to(stylizer.device).permute(2, 0, 1)[None].half().div_(255)
        pixels = pixels.contiguous(memory_format=torch.channels_last)
        latents, encode_ms, _ = timed(lambda: stylizer.encode(pixels), args.runs)
        denoised, unet_ms, _ = timed(lambda: stylizer.denoise(latents), args.runs)
        _, decode_ms, _ = timed(lambda: stylizer.decode(denoised), args.runs)
    print(f"encode {encode_ms:.1f} ms, unet {unet_ms:.1f} ms ({stylizer.passes} passes), decode {decode_ms:.1f} ms")
    print(f"GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")

    if args.out:
        cv2.imwrite(args.out, cv2.cvtColor(output, cv2.COLOR_RGB2BGR))
        print(args.out)


if __name__ == "__main__":
    main()
