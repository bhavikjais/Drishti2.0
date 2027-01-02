# Drishti on an Apple Silicon Mac

Needs macOS 14 or newer. Run everything from the repository folder.

| Part | Needed? | Download |
|---|---|---|
| Python packages (backend) | yes | several hundred MB |
| Frontend packages | to build the dashboard | about 150 MB on disk |
| ArcFace face model | optional, better face matching | about 280 MB, keeps 174 MB |
| CLIP search model | optional, appearance search | about 600 MB |
| YOLO11n-seg | optional, not used by the app yet | 6 MB |
| Cosmos-Reason2-2B | optional, not used by the app yet | 4.9 GB |

## 1. Check the Mac

```bash
sysctl -n machdep.cpu.brand_string
echo "$(($(sysctl -n hw.memsize) / 1073741824)) GB memory"
sw_vers -productVersion
df -h ~
```

Keep at least 15 GB free for everything, or 8 GB without Cosmos.

## 2. Tools

Install [Homebrew](https://brew.sh), then:

```bash
brew install python@3.11 node ffmpeg tesseract
```

Drishti itself does not call `ffmpeg`. `tesseract` is only the fallback
number-plate reader.

## 3. Backend

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip uninstall -y opencv-python-headless
python -m pip install --force-reinstall --no-deps opencv-python==4.10.0.84
```

`requirements.txt` picks the macOS builds of PyTorch and OpenVINO by itself.

## 4. Frontend

```bash
npm --prefix frontend ci
npm --prefix frontend run build
```

## 5. Models

```bash
python scripts/download_face_model.py
python scripts/download_search_model.py
python scripts/download_seg_model.py --check
```

The other weights are already in `models/`. Git ignores every downloaded one.

## 6. NVIDIA Cosmos-Reason2-2B

Read the [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license)
first. Then sign in to Hugging Face, open
<https://huggingface.co/nvidia/Cosmos-Reason2-2B> and accept the terms there.

It has its own environment, because it needs newer packages than Drishti.
These commands use NVIDIA's own weights, not a third-party conversion:

```bash
python3.11 -m venv .venv-cosmos
.venv-cosmos/bin/python -m pip install mlx-vlm==0.8.6
.venv-cosmos/bin/hf auth login
.venv-cosmos/bin/hf download nvidia/Cosmos-Reason2-2B --revision 9ce19a195e423419c349abfc86fd07178b230561 --local-dir models/cosmos-reason2-2b
```

Describe one image:

```bash
.venv-cosmos/bin/mlx_vlm.generate --model models/cosmos-reason2-2b --image PATH_TO_IMAGE --prompt "Describe this image." --max-tokens 200
```

On an 8 GB Mac, stop Drishti first. If memory still runs out, make a smaller
4-bit copy (about 1.5 GB) and pass its folder as `--model`:

```bash
.venv-cosmos/bin/mlx_vlm.convert --hf-path models/cosmos-reason2-2b --mlx-path models/cosmos-reason2-2b-4bit -q --q-bits 4
```

The 8B model is a 17.5 GB download; only consider it with 24 GB of memory.

## 7. Run

```bash
python scripts/make_dev_cert.py
python scripts/serve.py
```

Open <http://localhost:8000> and create the administrator account. The
detector uses the Apple GPU. For the CPU instead:

```bash
BORDERWATCH_DEVICE=cpu python scripts/serve.py
```

To stop, close the dashboard tab, then press Ctrl+C once.

## 8. Two USB webcams

Stop Drishti, connect both webcams, then:

```bash
python scripts/check_webcams.py --list
python scripts/check_webcams.py
```

The second command runs both for five minutes, prints the real fps, and then
asks you to unplug one and plug it back in.

To add them: Live Monitor, +, Webcam, and pick each by its picture.

- Only USB webcams are used. The built-in camera, an iPhone and virtual cameras
  are listed as "Not used" and never opened.
- A webcam is remembered by its id, not its number. The id belongs to the USB
  port, so plug it back into the same port; after moving it, remove the camera
  in Drishti and add it again.
- If the camera is blocked: System Settings > Privacy & Security > Camera, turn
  on Terminal, quit Terminal with Cmd+Q, and open it again.

## 9. Outlines instead of boxes

Choose Outline or Box above the picture in Live Monitor, or on the last step of
New Analysis. Box is the default. The target gets a glowing red outline, other
people a thinner blue one (orange in a zone, magenta for odd behaviour, yellow
while faces are being matched). Vehicles keep their boxes.

Outline needs `models/yolo11n-seg.pt` (section 5) and is slower. To measure both
on this Mac, in about a minute:

```bash
python scripts/benchmark_outlines.py
```

## 10. Scene AI: Cosmos inside Drishti

Needs section 6. It is off until you tick "describe alerts and answer
questions" under the picture in Live Monitor; Drishti remembers the choice.
While it is on it holds about 5 GB of memory. Unticking it gives that back.

- Every alarm that saved a snapshot gets a one or two sentence description.
- "Ask about this scene" is under the camera picture, on each alarm, and on
  each saved evidence snapshot.
- Every answer is marked "NVIDIA Cosmos Reason 2, AI description, verify" and
  is kept in the event log. It can be wrong: check the picture.
- It never touches alarms. It is told about an alarm after the siren decision,
  and its records are always plain information.

To keep the cameras fast it works one request at a time and only a fifth of
the time, so answers are slow on purpose. Set `DRISHTI_SCENE_SHARE=0.5` before
starting Drishti for quicker answers, or `DRISHTI_SCENE_DEVICE=cpu` to leave
the GPU to the cameras. If the model fails, Drishti restarts it by itself; the
reason is in `data/scene_ai.log`.

Stop Drishti, then check the answers on 10 pictures and the live speed with it
off and on:

```bash
python scripts/check_scene_ai.py answers
python scripts/check_scene_ai.py fps
```

## 11. Check

```bash
python scripts/benchmark_device.py
python -m pytest backend/tests -q
```

## What has been tried on a Mac

Everything above, on a MacBook Air (M5, 16 GB, macOS 27.2.1), 1 January 2027:

- Tests: 727 passed, 11 skipped, 0 failed (before Scene AI was added).
- Detector, median per frame: 14.6 ms on mps, 23.3 ms on the CPU.
- YOLO11n-seg: 18 masks in one frame; about 37 ms on mps, 55 ms on the CPU.
- Cosmos described a street scene and read its main sign correctly, but also
  named two stations that are not in the picture. Never treat its text as
  evidence without checking the image.

Not tried: Scene AI (section 10), the 4-bit Cosmos copy, and long runs on mps.

If the Cosmos download says "requires approval", accept the terms on the model
page with the account shown by `.venv-cosmos/bin/hf auth whoami`. If sign-in
says "Invalid user token", create a new token of type Read.
