# transformirror-web

## Odaiba: the square mirror on one machine

The `odaiba` branch runs the installation on a single machine with an RTX 4090, a Logitech Brio 4K and one screen:

```
./run-local.sh
```

`local_direct.py` captures the Brio at 3840x2160, takes the centered 2160x2160 square, scales it to 1024x1024, runs SDXL Turbo image-to-image at 1024x1024 and draws the result from the top-left of the IMAGENICS display, pixel for pixel, on black. Nothing is stretched. Its docstring lists the keys and what else it does.

* `settings.json` holds the settings. `local_direct.py` lists all of them with their defaults. `"screen": "IMAGENICS Co., Ltd."` selects the display by EDID, `"display_position": "top-left"` anchors the square at its top-left, and `"display": "fixed"` with `"display_size": 576` draws it at 576x576. `"show_status": true` (or the S key) shows the frame rates on screen.
* `prompts.txt` holds one prompt per line. Each is shown for `prompt_cycle_time` seconds. If `audio/00.wav`, `audio/01.wav` and so on exist, each is played when its prompt comes up.
* `kill -USR1 <pid>` saves the current camera frame and its result to `stills/`.
* `python benchmark.py` times the model alone. Stop the mirror first.
* `prompts-odaiba-santa.txt` (Christmas) and `prompts-odaiba-sheep.txt` (New Year 2027, the Year of the Sheep) are the prompts for the two periods. Copy one to `prompts.txt` to use it.
* `python prompt_sheet.py` renders prompt files on photos of the site and prints the results to a PDF for review. Its docstring has an example.

The model takes 54 ms a frame on the 4090, so it tops out at 18 frames a second. The piece is locked to 15 instead (`camera_fps`), which is smoother: the camera runs at 15, the model stylizes every frame, and the display keeps each frame on screen for the same number of refreshes. The log prints all the rates every 10 seconds, and how many refreshes each frame was on screen for:

```
capture 15.0 fps (live), model 15.0 fps at 54.7 ms, max 54.9 (running), display 15.0 fps (processed) on a 30 Hz screen, refreshes per frame {2: 150}
```

It needs the Python environment described below (torch 2.1.0, xformers and stable-fast). Without stable-fast it still runs, at 96 ms a frame, which is too slow for 15.

### Starting and stopping

On the installation machine the mirror runs as `transformirror.service` (`install-local.sh`), and two keyboard shortcuts control it (`install-shortcuts.sh`). They work whatever is on screen:

* Ctrl+R runs `reload.sh`: it starts the mirror, or restarts it if it is running. It is back about 25 seconds later.
* Ctrl+Q runs `shutdown.sh`: it stops the mirror and switches the computer off.

Esc quits the mirror, and the service starts it again straight away. To stop it and leave the computer on, run `systemctl stop transformirror`. `journalctl -fu transformirror` follows the log.

## Setup

Set up NVIDIA drivers:

```
sudo apt update
sudo apt upgrade
sudo apt autoremove
sudo apt autoclean
sudo add-apt-repository ppa:graphics-drivers/ppa
sudo apt update
sudo apt install nvidia-driver-550
sudo reboot now
```

Install CUDA:

```
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-ubuntu2204.pin
sudo mv cuda-ubuntu2204.pin /etc/apt/preferences.d/cuda-repository-pin-600
wget https://developer.download.nvidia.com/compute/cuda/12.6.2/local_installers/cuda-repo-ubuntu2204-12-6-local_12.6.2-560.35.03-1_amd64.deb
sudo dpkg -i cuda-repo-ubuntu2204-12-6-local_12.6.2-560.35.03-1_amd64.deb
sudo cp /var/cuda-repo-ubuntu2204-12-6-local/cuda-*-keyring.gpg /usr/share/keyrings/
sudo apt-get update
sudo apt-get -y install cuda-toolkit-12-6
```

Edit the ~/.bashrc to add:

```
export PATH=/usr/local/cuda/bin${PATH:+:${PATH}}
export LD_LIBRARY_PATH=/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
```

Get the code:

```
git clone https://github.com/kylemcdonald/transformirror-web.git
cd transformirror-web
```

Install dependencies:

```
sudo apt install -y python3 python3-pip git libturbojpeg libgl1-mesa-glx libglib2.0-0
pip3 install -r requirements.txt
```

Create self-signed SSL certificates using the IP address from eno1 interface:

```
IP_ADDRESS=$(ip -4 addr show eno1 | grep -oP '(?<=inet\s)\d+(\.\d+){3}')
openssl req -x509 -newkey rsa:4096 -keyout key.pem -out cert.pem -days 365 -nodes -subj "/C=US/ST=State/L=City/O=Organization/OU=OrganizationalUnit/CN=$IP_ADDRESS"
```

Run the server:

```
python3 server.py
```

The server will run on port 8443. Access the application by opening a web browser and navigating to `https://<your-ip-address>:8443`.

To update the prompt, you can use the `/set` endpoint:

```
http://localhost:8443/set?prompt=your new prompt here
```

Replace "your new prompt here" with the desired prompt text.

## RunPod

Create a pod from `runpod/pytorch:2.1.1-py3.10-cuda12.1.1-devel-ubuntu22.04` with HTTP port `8443` exposed, then:

```
cd /workspace
git clone https://github.com/kylemcdonald/transformirror-web.git
cd transformirror-web
./setup-runpod.sh
```

This installs the pinned packages from `requirements-runpod.txt` with uv while the models download in parallel (about a minute on a fast pod), then starts one worker per GPU plus the server in tmux sessions (logs in `logs/`) and waits for every GPU to finish warming up. RunPod's proxy provides HTTPS, so open `https://<pod-id>-8443.proxy.runpod.net/` (or `/buffered` for the jitter-buffered frontend). `/health` reports the number of connected clients and seconds since the last frame.

Pods launched by [transformirror-control](https://github.com/kylemcdonald/transformirror-control) run `runpod-bootstrap.sh` at container start, which clones this repo, runs `setup-runpod.sh`, and reports each stage back to the control app.
