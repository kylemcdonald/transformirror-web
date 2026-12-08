"""Transformirror on one machine: webcam -> SDXL Turbo img2img -> fullscreen.

The camera (a Logitech Brio 4K) is captured with ffmpeg, which takes the centered
square of the picture and scales it to size x size (960). Each frame is stylized at
that size with the current prompt (see stylizer.py) and area-downsampled to
output_size (480), which keeps more of the camera picture and comes out sharper
than stylizing at 480. The result is drawn pixel for pixel in the middle of a
504x504 square at the top left of the IMAGENICS screen (the LED wall is 504x504),
on a black background. The overlay (made by make_overlay.py) covers the square: an
18 px white frame, with the credits along the bottom. The frame covers the outer
6 px of the image.

The whole piece runs at camera_fps (15). The model takes 53 ms a frame at 960 on an
RTX 4090, so at 15 it stylizes every camera frame, and the display keeps every frame
on screen for four refreshes of the 60 Hz screen. That is smoother than running flat
out and dropping whichever frames the model was too late for. Until the model is
ready (about 15 s after start) the camera is shown as it is.

Prompts come from a text file, one per line, shown in order for prompt_cycle_time
seconds each. The file can change by date (prompt_schedule in settings.json). If
audio/NN.wav exists it is played when prompt NN (counting from 00) comes up.
Settings come from settings.json. Both files are reloaded when they change, but the
camera, size, model, screen, overlay, audio and prompt server settings are only read
at startup.

Keys: Esc quits, R toggles raw/processed, S toggles the status text.

Sending SIGUSR1 saves the current input and output to stills/ as JPEGs.

The prompt server (http://<this machine>:5000) tries a prompt on frames/sample.jpg
and can switch on saving a camera frame to frames/ every few seconds.
"""

import argparse
import collections
import ctypes
import datetime
import io
import json
import os
import queue
import re
import signal
import subprocess
import threading
import time
from concurrent.futures import Future
from pathlib import Path

import cv2
import numpy as np
import pyglet
from pyglet.gl import (
    GL_BLEND,
    GL_LINEAR,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_SRC_ALPHA,
    GL_TEXTURE_2D,
    GL_TEXTURE_MAG_FILTER,
    GL_TEXTURE_MIN_FILTER,
    glBindTexture,
    glBlendFunc,
    glClearColor,
    glDisable,
    glEnable,
    glTexParameteri,
)

ROOT = Path(__file__).resolve().parent

DEFAULT_SETTINGS = {
    # A /dev/video* device. For testing without a camera this can be a video file,
    # or "lavfi:" and an ffmpeg source such as lavfi:testsrc2=size=3840x2160:rate=30.
    "camera_device": "/dev/video0",
    "capture_width": 3840,
    "capture_height": 2160,
    # The frame rate of the camera, and so of the model and the display. It has to
    # be one the camera offers at this size, and one the model can keep up with.
    "camera_fps": 15,
    # Set with v4l2-ctl each time the camera is opened. A Brio lowers its frame
    # rate in dim light unless exposure_dynamic_framerate is off.
    "camera_controls": {"exposure_dynamic_framerate": 0},
    "mirror": True,
    # The camera's square is scaled to size, and the model works at that size. Its
    # result is area-downsampled to output_size (None for the same), which is drawn
    # pixel for pixel.
    "size": 960,
    "output_size": 480,
    "prompts_file": "prompts.txt",
    # Prompt files by date, on this machine's clock: a list of {"start": "YYYY-MM-DD",
    # "end": "YYYY-MM-DD", "prompts_file": ...}, both dates included and either one
    # left out for no limit. The first entry that includes today is used, and
    # prompts_file when none does.
    "prompt_schedule": [],
    "prompt_cycle_time": 30,
    # Used only if the prompts file is missing or empty.
    "prompt": "A beautiful portrait",
    # As in the diffusers img2img pipeline: the last int(steps * strength) timesteps
    # of a steps-step schedule are run, so 2 steps at 0.5 is one UNet pass from
    # timestep 499 (and so is 0.7).
    "strength": 0.5,
    "steps": 2,
    "seed": 0,
    "compile_model": True,
    # The square that is drawn: "native" is size plus the border on each side, pixel
    # for pixel. "fit" is the height of the screen. "fixed" is display_size.
    "display": "fixed",
    "display_size": 504,
    # The image is drawn this far in from each edge of the square. The overlay's
    # frame can be wider and cover the image's edges: a 480 image in a 504 square
    # is 12 px in, and the 18 px frame covers its outer 6 px.
    "border": 12,
    # A screen index or an xrandr output/vendor/display name. The EDID vendor IMG
    # is exposed as IMAGENICS Co., Ltd., so this remains stable if the HDMI port changes.
    "screen": "IMAGENICS Co., Ltd.",
    "display_position": "top-left",  # "top-left" or "center"
    "background": [0, 0, 0],
    "overlay": None,  # a PNG drawn over the whole square, such as overlay-tokyo-bay.png (make_overlay.py)
    "audio": True,
    "show_status": False,
    "prompt_server_port": 5000,  # None to disable
}

STILLS_DIR = ROOT / "stills"
FRAMES_DIR = ROOT / "frames"
SAMPLE_IMAGE = FRAMES_DIR / "sample.jpg"
PROMPT_FRONTEND = ROOT / "prompt_app_frontend.html"
SAVE_FRAME_INTERVAL = 5.0  # seconds between saved camera frames, when switched on
STATS_INTERVAL = 2.0  # seconds that the model's frame rate is averaged over
LOG_INTERVAL = 10.0

EDID_VENDOR_NAMES = {
    "IMG": "IMAGENICS Co., Ltd.",
}


def _edid_text(edid_hex):
    """Return (three-letter vendor, monitor name) from xrandr EDID hex."""
    try:
        edid = bytes.fromhex(edid_hex)
    except ValueError:
        return None, None
    if len(edid) < 10:
        return None, None
    vendor_word = int.from_bytes(edid[8:10], "big")
    vendor = "".join(chr(((vendor_word >> shift) & 0x1F) + 64) for shift in (10, 5, 0))
    monitor_name = None
    for offset in range(54, min(len(edid), 126), 18):
        descriptor = edid[offset : offset + 18]
        if descriptor[:5] == b"\x00\x00\x00\xfc\x00":
            monitor_name = descriptor[5:18].decode("ascii", errors="ignore").strip(" \n\x00")
            break
    return vendor, monitor_name


def xrandr_outputs():
    """Read connected X11 outputs and their EDID identities."""
    try:
        text = subprocess.check_output(["xrandr", "--props"], text=True, stderr=subprocess.STDOUT)
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        print(f"xrandr output lookup unavailable: {exc}", flush=True)
        return []

    outputs = []
    current = None
    reading_edid = False
    for line in text.splitlines():
        match = re.match(r"^(\S+) connected(?: primary)? (\d+)x(\d+)([+-]\d+)([+-]\d+)", line)
        if match:
            current = {
                "output": match.group(1),
                "width": int(match.group(2)),
                "height": int(match.group(3)),
                "x": int(match.group(4)),
                "y": int(match.group(5)),
                "edid": "",
            }
            outputs.append(current)
            reading_edid = False
            continue
        if current is None:
            continue
        if line.strip() == "EDID:":
            reading_edid = True
            continue
        if reading_edid:
            chunk = line.strip()
            if re.fullmatch(r"[0-9a-fA-F]{32}", chunk):
                current["edid"] += chunk
                continue
            reading_edid = False

    for output in outputs:
        vendor, monitor_name = _edid_text(output.pop("edid"))
        output["vendor"] = vendor
        output["vendor_name"] = EDID_VENDOR_NAMES.get(vendor)
        output["monitor_name"] = monitor_name
    return outputs


def select_screen(screens, selector):
    """Select a pyglet screen by index or connected display identity."""
    if selector is None:
        return screens[-1], None
    if isinstance(selector, int) or (isinstance(selector, str) and selector.isdigit()):
        return screens[int(selector)], None

    wanted = str(selector).casefold()
    outputs = xrandr_outputs()
    for output in outputs:
        identities = (
            output["output"],
            output["vendor"],
            output["vendor_name"],
            output["monitor_name"],
        )
        if not any(wanted in str(identity).casefold() for identity in identities if identity):
            continue
        for screen in screens:
            geometry = (screen.x, screen.y, screen.width, screen.height)
            expected = (output["x"], output["y"], output["width"], output["height"])
            if geometry == expected:
                return screen, output
        raise RuntimeError(f"display {selector!r} found by xrandr, but not by pyglet: {output}")

    connected = [
        "/".join(str(value) for value in (o["output"], o["vendor"], o["vendor_name"], o["monitor_name"]) if value)
        for o in outputs
    ]
    raise RuntimeError(f"display {selector!r} is not connected; found: {connected}")


def output_size(cfg):
    """The size of the model's result, and of the image on screen."""
    return int(cfg.get("output_size") or cfg["size"])


def scheduled_prompts_file(values, today):
    """The prompts file for today: the first prompt_schedule entry that includes it, or prompts_file."""
    for entry in values.get("prompt_schedule") or []:
        start, end = entry.get("start"), entry.get("end")
        if (start is None or datetime.date.fromisoformat(start) <= today) and (
            end is None or today <= datetime.date.fromisoformat(end)
        ):
            return str(entry["prompts_file"])
    return str(values["prompts_file"])


class Settings:
    """settings.json and the prompts file, reloaded when they change."""

    def __init__(self, path, overrides=None):
        self.path = Path(path)
        self.overrides = overrides or {}
        self.mtime = None
        self.values = {**DEFAULT_SETTINGS, **self.overrides}
        self.lock = threading.Lock()
        self.prompts = []
        self.prompts_path = None
        self.prompts_mtime = None
        self.prompt_index = 0
        self.prompt_started = time.monotonic()
        self.reload()

    def reload(self):
        self.reload_settings()
        self.reload_prompts()

    def reload_settings(self):
        try:
            mtime = self.path.stat().st_mtime
        except FileNotFoundError:
            return
        if mtime == self.mtime:
            return
        self.mtime = mtime
        try:
            data = json.loads(self.path.read_text())
            scheduled_prompts_file({**DEFAULT_SETTINGS, **data}, datetime.date.today())
        except Exception as exc:
            print(f"settings not reloaded ({exc!r})", flush=True)
            return
        with self.lock:
            self.values = {**DEFAULT_SETTINGS, **data, **self.overrides}
        print(f"settings: {json.dumps(self.values, ensure_ascii=False)}", flush=True)

    def reload_prompts(self):
        path = ROOT / scheduled_prompts_file(self.get(), datetime.date.today())
        try:
            mtime = path.stat().st_mtime
        except FileNotFoundError:
            if self.prompts or self.prompts_path is None:
                print(f"prompts file missing: {path}", flush=True)
            with self.lock:
                self.prompts = []
                self.prompts_path = path
                self.prompts_mtime = None
            return
        if path == self.prompts_path and mtime == self.prompts_mtime:
            return
        prompts = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        with self.lock:
            if path != self.prompts_path:
                # A different file, such as on the first day of a new period: start at its first prompt.
                self.prompt_index = 0
                self.prompt_started = time.monotonic()
            self.prompts = prompts
            self.prompts_path = path
            self.prompts_mtime = mtime
            self.prompt_index %= max(1, len(prompts))
        print(f"loaded {len(prompts)} prompts from {path.name}", flush=True)

    def get(self):
        with self.lock:
            return dict(self.values)

    def all_prompts(self):
        """The same list object until the prompts file changes."""
        with self.lock:
            return self.prompts

    def current_prompt(self):
        """Returns (prompt, index, count), moving on every prompt_cycle_time seconds."""
        with self.lock:
            if not self.prompts:
                return str(self.values["prompt"]), 0, 0
            now = time.monotonic()
            if now - self.prompt_started >= max(1.0, float(self.values["prompt_cycle_time"])):
                self.prompt_index = (self.prompt_index + 1) % len(self.prompts)
                self.prompt_started = now
            return self.prompts[self.prompt_index], self.prompt_index, len(self.prompts)


def die_with_parent():
    """Runs in the ffmpeg child, so that it does not outlive this process."""
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
    except Exception:
        pass


class Capture(threading.Thread):
    """Keeps the newest camera frame, as a size x size RGB square."""

    def __init__(self, settings, stop):
        super().__init__(daemon=True)
        self.settings = settings
        self.stop = stop
        cfg = settings.get()
        self.device = str(cfg["camera_device"])
        self.capture_size = (int(cfg["capture_width"]), int(cfg["capture_height"]))
        self.camera_fps = int(cfg["camera_fps"])
        self.controls = dict(cfg["camera_controls"] or {})
        self.size = int(cfg["size"])
        self.lock = threading.Lock()
        self.frame = None
        self.frame_id = 0
        self.fps = 0.0
        self.status = "starting"
        self.process = None

    def is_camera(self):
        return self.device.startswith("/dev/")

    def command(self):
        if self.is_camera():
            width, height = self.capture_size
            source = ["-f", "v4l2", "-input_format", "mjpeg", "-framerate", str(self.camera_fps)]
            source += ["-video_size", f"{width}x{height}", "-i", self.device]
        elif self.device.startswith("lavfi:"):
            source = ["-re", "-f", "lavfi", "-i", self.device.removeprefix("lavfi:")]
        else:
            source = ["-re", "-stream_loop", "-1", "-i", self.device]
        # Whatever size the camera really gives, this is its centered square.
        square = f"crop='min(iw,ih)':'min(iw,ih)',scale={self.size}:{self.size}:flags=area"
        return [
            *["ffmpeg", "-hide_banner", "-loglevel", "error", "-fflags", "nobuffer", "-flags", "low_delay"],
            *source,
            *["-an", "-sn", "-vf", square, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        ]

    def apply_controls(self):
        for name, value in self.controls.items():
            result = subprocess.run(
                ["v4l2-ctl", "-d", self.device, f"--set-ctrl={name}={value}"], capture_output=True, text=True, check=False
            )
            if result.returncode:
                print(f"camera control {name}={value} not set: {result.stderr.strip()}", flush=True)

    def run(self):
        frame_bytes = self.size * self.size * 3
        count = 0
        last_t = time.perf_counter()
        while not self.stop.is_set():
            if self.is_camera() and not os.path.exists(self.device):
                self.status = f"{self.device} not found"
                self.fps = 0.0
                time.sleep(1.0)
                continue
            if self.is_camera():
                self.apply_controls()
            self.process = subprocess.Popen(
                self.command(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, preexec_fn=die_with_parent
            )
            print(f"capture started: {' '.join(self.process.args)}", flush=True)
            while not self.stop.is_set():
                data = self.process.stdout.read(frame_bytes)
                if len(data) != frame_bytes:
                    break
                frame = np.frombuffer(data, np.uint8).reshape(self.size, self.size, 3)
                # np.array copies, so the frame is writable and contiguous either way.
                frame = np.array(frame[:, ::-1] if self.settings.get()["mirror"] else frame)
                with self.lock:
                    self.frame = frame
                    self.frame_id += 1
                self.status = "live"
                count += 1
                now = time.perf_counter()
                if now - last_t >= 1.0:
                    self.fps = count / (now - last_t)
                    count = 0
                    last_t = now
            self.process.kill()
            error = self.process.stderr.read().decode(errors="replace").strip()
            self.process.wait()
            if not self.stop.is_set():
                self.status = "camera stopped; retrying"
                self.fps = 0.0
                print(f"{self.status}{': ' + error.splitlines()[-1] if error else ''}", flush=True)
                time.sleep(1.0)

    def latest(self):
        with self.lock:
            return self.frame, self.frame_id

    def close(self):
        """Unblocks the read in run()."""
        if self.process is not None:
            self.process.kill()


class Audio:
    """Plays audio/NN.wav for prompt NN. Does nothing if pygame or the file is missing."""

    def __init__(self, enabled):
        self.mixer = None
        if not enabled:
            return
        try:
            import pygame

            pygame.mixer.init()
            self.mixer = pygame.mixer
        except Exception as exc:
            print(f"no audio: {exc}", flush=True)

    def play(self, index):
        path = ROOT / "audio" / f"{index:02d}.wav"
        if self.mixer is None or not path.exists():
            return
        try:
            self.mixer.music.stop()
            self.mixer.music.load(str(path))
            self.mixer.music.play()
            print(f"playing {path.name}", flush=True)
        except Exception as exc:
            print(f"could not play {path.name}: {exc}", flush=True)

    def close(self):
        if self.mixer is not None:
            self.mixer.quit()


def save_jpeg(path, frame):
    cv2.imwrite(str(path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])


class Inference(threading.Thread):
    def __init__(self, capture, settings, audio, stop):
        super().__init__(daemon=True)
        self.capture = capture
        self.settings = settings
        self.audio = audio
        self.stop = stop
        self.lock = threading.Lock()
        self.output = None
        self.output_id = 0
        self.ready = False
        self.status = "loading model"
        self.ms = 0.0
        self.max_ms = 0.0
        self.fps = 0.0
        self.stills_requested = False
        self.save_frames = False
        self.last_frame_saved = 0.0
        self.jobs = queue.Queue()

    def load(self):
        from stylizer import Stylizer

        cfg = self.settings.get()
        started = time.perf_counter()
        stylizer = Stylizer(
            size=int(cfg["size"]),
            output_size=output_size(cfg),
            seed=int(cfg["seed"]),
            steps=int(cfg["steps"]),
            strength=float(cfg["strength"]),
            compiled=bool(cfg["compile_model"]),
        )
        stylizer.warmup()
        print(f"model ready in {time.perf_counter() - started:.0f} s, compiled: {stylizer.compiled}", flush=True)
        return stylizer

    def generate(self, prompt):
        """For the prompt server. Returns a Future of the stylized sample image."""
        future = Future()
        self.jobs.put((prompt, future))
        return future

    def run_jobs(self, stylizer):
        while not self.jobs.empty():
            prompt, future = self.jobs.get()
            try:
                image = cv2.imread(str(SAMPLE_IMAGE))
                if image is None:
                    raise FileNotFoundError(f"Sample image not found at {SAMPLE_IMAGE}")
                image = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), (stylizer.size, stylizer.size), interpolation=cv2.INTER_AREA)
                future.set_result(stylizer(image, prompt))
            except Exception as exc:
                future.set_exception(exc)

    def save_stills(self, frame, output, prompt):
        STILLS_DIR.mkdir(exist_ok=True)
        name = time.strftime("%Y%m%d-%H%M%S")
        save_jpeg(STILLS_DIR / f"{name}-input.jpg", frame)
        save_jpeg(STILLS_DIR / f"{name}-output.jpg", output)
        print(f"saved stills/{name}-input.jpg and -output.jpg: {prompt}", flush=True)

    def maybe_save_frame(self, frame):
        now = time.time()
        if now - self.last_frame_saved < SAVE_FRAME_INTERVAL:
            return
        self.last_frame_saved = now
        FRAMES_DIR.mkdir(exist_ok=True)
        path = FRAMES_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}.png"
        cv2.imwrite(str(path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        print(f"saved {path.relative_to(ROOT)}", flush=True)

    def latest(self):
        with self.lock:
            return self.output, self.output_id

    def run(self):
        while not self.stop.is_set():
            try:
                stylizer = self.load()
                break
            except Exception as exc:
                self.status = f"model load failed: {exc}"
                print(self.status, flush=True)
                time.sleep(5.0)
        else:
            return

        last_id = -1
        shown_index = None
        prepared = None
        times = []
        last_t = time.perf_counter()
        while not self.stop.is_set():
            now = time.perf_counter()
            if now - last_t >= STATS_INTERVAL:
                self.fps = len(times) / (now - last_t)
                if times:
                    self.ms = float(np.mean(times))
                    self.max_ms = max(times)
                times = []
                last_t = now
            self.run_jobs(stylizer)
            prompts = self.settings.all_prompts()
            if prompts is not prepared:
                stylizer.prepare(prompts)
                prepared = prompts
            frame, frame_id = self.capture.latest()
            if frame is None or frame_id == last_id:
                time.sleep(0.001)
                continue
            last_id = frame_id
            prompt, index, count = self.settings.current_prompt()
            if index != shown_index:
                shown_index = index
                print(f"prompt {index + 1}/{count}: {prompt}", flush=True)
                self.audio.play(index)
            started = time.perf_counter()
            try:
                output = stylizer(frame, prompt)
            except Exception as exc:
                self.status = f"inference failed: {exc}"
                print(self.status, flush=True)
                time.sleep(0.5)
                continue
            times.append((time.perf_counter() - started) * 1000.0)
            with self.lock:
                self.output = output
                self.output_id += 1
            self.ready = True
            self.status = "running"
            if self.stills_requested:
                self.stills_requested = False
                self.save_stills(frame, output, prompt)
            if self.save_frames:
                self.maybe_save_frame(frame)



def create_prompt_app(inference):
    from flask import Flask, jsonify, request, send_file

    app = Flask(__name__)

    @app.post("/generate")
    def generate():
        payload = request.get_json(force=True, silent=True) or {}
        prompt = payload.get("prompt", "").strip()
        if not prompt:
            return jsonify({"error": "Prompt is required"}), 400
        if not inference.ready:
            return jsonify({"error": "The model is still loading"}), 503
        try:
            image = inference.generate(prompt).result(timeout=30)
        except Exception as exc:
            return jsonify({"error": f"Failed to generate image: {exc}"}), 500
        _, encoded = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        return send_file(io.BytesIO(encoded.tobytes()), mimetype="image/jpeg", download_name="result.jpg")

    @app.get("/save-state")
    def get_save_state():
        return jsonify({"enabled": inference.save_frames})

    @app.post("/save-state")
    def set_save_state():
        enabled = (request.get_json(force=True, silent=True) or {}).get("enabled")
        if not isinstance(enabled, bool):
            return jsonify({"error": "'enabled' must be a boolean"}), 400
        inference.save_frames = enabled
        return jsonify({"enabled": inference.save_frames})

    @app.get("/")
    def index():
        return send_file(PROMPT_FRONTEND, mimetype="text/html")

    return app


def start_prompt_server(inference, port):
    """Returns the server, or None if it could not be started."""
    try:
        from werkzeug.serving import make_server

        server = make_server("0.0.0.0", int(port), create_prompt_app(inference), threaded=True)
    except Exception as exc:
        print(f"no prompt server: {exc}", flush=True)
        return None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"prompt server on port {port}", flush=True)
    return server


class Display:
    def __init__(self, capture, inference, settings):
        self.capture = capture
        self.inference = inference
        self.settings = settings
        cfg = settings.get()
        self.size = output_size(cfg)  # of the image on screen
        self.show_raw = False
        self.show_status = bool(cfg["show_status"])
        self.showing = None  # "raw" or "processed"
        self.shown_id = None  # (showing, id) of the frame in the texture
        self.shown_t = 0.0  # when that frame was first drawn
        self.shown_draws = 0  # how many refreshes it has been on screen for
        self.frame_period = 1.0 / float(cfg["camera_fps"])
        self.draw_times = collections.deque(maxlen=120)
        self.refresh_period = 0.0  # measured, because the window may not be on a 60 Hz screen
        self.refreshes = collections.Counter()  # {refreshes on screen: frames} since take_stats()
        self.stats_t = time.perf_counter()
        self.draw_count = 0
        self.draw_fps = 0.0
        self.last_draw_t = time.perf_counter()

        screens = pyglet.display.get_display().get_screens()
        screen, output = select_screen(screens, cfg["screen"])
        identity = ""
        if output:
            identity = f" ({output['output']}, {output['vendor_name'] or output['vendor']}, {output['monitor_name']})"
        print(
            f"screens: {[(s.x, s.y, s.width, s.height) for s in screens]}; "
            f"using {screen.x},{screen.y}{identity}",
            flush=True,
        )
        self.window = pyglet.window.Window(fullscreen=True, screen=screen, caption="Transformirror", vsync=True)
        self.window.set_mouse_visible(False)
        self.window.push_handlers(on_draw=self.on_draw, on_key_press=self.on_key_press)
        print(f"window: {self.window.width}x{self.window.height}", flush=True)

        self.texture = pyglet.image.Texture.create(self.size, self.size)
        glBindTexture(GL_TEXTURE_2D, self.texture.id)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        self.overlay = None
        if cfg["overlay"]:
            try:
                self.overlay = pyglet.image.load(str(ROOT / cfg["overlay"])).get_texture()
            except Exception as exc:
                print(f"overlay not loaded: {exc}", flush=True)
        self.label = pyglet.text.Label(
            "", font_size=14, x=20, y=20, anchor_y="bottom", color=(200, 200, 200, 255), multiline=True, width=1800
        )

    def update_texture(self, now):
        if self.inference.ready and not self.show_raw:
            frame, frame_id = self.inference.latest()
            showing = "processed"
        else:
            frame, frame_id = self.capture.latest()
            showing = "raw"
        if frame is None or (showing, frame_id) == self.shown_id:
            return
        # A new frame waits until the one on screen has had its whole frame period,
        # give or take half a refresh. Otherwise a frame that arrives just before a
        # refresh is shown for one refresh and the next one for three, and motion
        # stutters. After one late frame the wait puts arrivals a whole refresh
        # ahead of when they are needed, so it does not keep happening.
        if self.shown_id is not None:
            if now - self.shown_t < self.frame_period - 0.5 * self.refresh_period:
                return
            self.refreshes[self.shown_draws] += 1
        if frame.shape[0] != self.size:
            # The camera picture, before the model is ready or with R, is at the model's size.
            frame = cv2.resize(frame, (self.size, self.size), interpolation=cv2.INTER_AREA)
        image = pyglet.image.ImageData(self.size, self.size, "RGB", frame.tobytes(), pitch=-self.size * 3)
        self.texture.blit_into(image, 0, 0, 0)
        self.shown_id = (showing, frame_id)
        self.shown_t = now
        self.shown_draws = 0
        self.showing = showing

    def take_stats(self):
        """Returns frames shown per second and {refreshes on screen: frames} since the last call."""
        now = time.perf_counter()
        counts = dict(sorted(self.refreshes.items()))
        fps = sum(counts.values()) / (now - self.stats_t)
        self.refreshes.clear()
        self.stats_t = now
        return fps, counts

    def image_rect(self, cfg):
        """Where the square goes: (x, y, side), never stretched. The overlay covers
        it, and the image goes inside it, border pixels in from each edge."""
        width, height = self.window.width, self.window.height
        if cfg["display"] == "fit":
            side = min(width, height)
        elif cfg["display"] == "native":
            side = self.size + 2 * int(cfg["border"])
        elif cfg["display"] == "fixed":
            side = int(cfg["display_size"])
        else:
            raise ValueError(f"unknown display mode: {cfg['display']!r}")
        if cfg["display_position"] == "top-left":
            # pyglet/OpenGL uses a bottom-left origin.
            return 0, height - side, side
        if cfg["display_position"] != "center":
            raise ValueError(f"unknown display_position: {cfg['display_position']!r}")
        return (width - side) // 2, (height - side) // 2, side

    def on_draw(self):
        cfg = self.settings.get()
        red, green, blue = (float(c) / 255.0 for c in cfg["background"])
        glClearColor(red, green, blue, 1.0)
        self.window.clear()
        now = time.perf_counter()
        self.draw_times.append(now)
        self.update_texture(now)
        self.shown_draws += 1
        x, y, side = self.image_rect(cfg)
        if self.showing is not None:
            border = int(cfg["border"])
            self.texture.blit(x + border, y + border, width=side - 2 * border, height=side - 2 * border)
        if self.overlay is not None:
            # Texture.blit does not blend, so without this the overlay's transparent
            # middle would cover the image.
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            self.overlay.blit(x, y, width=side, height=side)
            glDisable(GL_BLEND)
        if self.show_status:
            prompt, index, count = self.settings.current_prompt()
            self.label.text = (
                f"capture: {self.capture.status} {self.capture.fps:.1f} fps   "
                f"model: {self.inference.status} {self.inference.ms:.0f} ms, {self.inference.fps:.1f} fps   "
                f"showing: {self.showing or 'none'}   screen {self.draw_fps:.0f} Hz\n"
                f"prompt {index + 1}/{count}: {prompt}"
            )
            self.label.draw()

        self.draw_count += 1
        now = time.perf_counter()
        if now - self.last_draw_t >= 1.0:
            self.draw_fps = self.draw_count / (now - self.last_draw_t)
            self.draw_count = 0
            self.last_draw_t = now
            if len(self.draw_times) > 10:
                self.refresh_period = float(np.median(np.diff(self.draw_times)))

    def on_key_press(self, symbol, _modifiers):
        if symbol == pyglet.window.key.ESCAPE:
            pyglet.app.exit()
        elif symbol == pyglet.window.key.R:
            self.show_raw = not self.show_raw
        elif symbol == pyglet.window.key.S:
            self.show_status = not self.show_status
        return pyglet.event.EVENT_HANDLED


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--settings", default=str(ROOT / "settings.json"))
    parser.add_argument("--no-compile", action="store_true", help="skip stable-fast, whatever settings.json says")
    args = parser.parse_args()
    os.chdir(ROOT)

    settings = Settings(args.settings, {"compile_model": False} if args.no_compile else None)
    cfg = settings.get()
    stop = threading.Event()
    audio = Audio(cfg["audio"])
    capture = Capture(settings, stop)
    inference = Inference(capture, settings, audio, stop)
    capture.start()
    inference.start()
    server = start_prompt_server(inference, cfg["prompt_server_port"]) if cfg["prompt_server_port"] else None

    display = Display(capture, inference, settings)

    def log_status(_dt):
        shown_fps, refreshes = display.take_stats()
        print(
            f"capture {capture.fps:.1f} fps ({capture.status}), model {inference.fps:.1f} fps "
            f"at {inference.ms:.1f} ms, max {inference.max_ms:.1f} ({inference.status}), "
            f"display {shown_fps:.1f} fps ({display.showing}) on a {display.draw_fps:.0f} Hz screen, "
            f"refreshes per frame {refreshes}",
            flush=True,
        )

    pyglet.clock.schedule_interval(lambda _dt: settings.reload(), 1.0)
    pyglet.clock.schedule_interval(log_status, LOG_INTERVAL)
    signal.signal(signal.SIGTERM, lambda *_: pyglet.app.exit())
    signal.signal(signal.SIGINT, lambda *_: pyglet.app.exit())
    signal.signal(signal.SIGUSR1, lambda *_: setattr(inference, "stills_requested", True))
    try:
        # Faster than any screen, so that vsync sets the pace and no refresh is missed.
        pyglet.app.run(1 / 120)
    finally:
        stop.set()
        capture.close()
        if server is not None:
            server.shutdown()
        audio.close()


if __name__ == "__main__":
    main()
