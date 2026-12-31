<div align="center">

<h1>Hand Frame & Draw</h1>

<p><strong>Real-time hand tracking for camera framing and air drawing.</strong></p>

<p>
  A lightweight Windows desktop demo built with Python, MediaPipe, and OpenCV.
  Control the entire experience with hand gestures—no mouse or on-screen controls required.
</p>

<p>
  <img alt="Python 3.14" src="https://img.shields.io/badge/Python-3.14-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="MediaPipe 0.10.35" src="https://img.shields.io/badge/MediaPipe-0.10.35-00897B?style=flat-square&logo=google&logoColor=white">
  <img alt="OpenCV 5.0" src="https://img.shields.io/badge/OpenCV-5.0-5C3EE8?style=flat-square&logo=opencv&logoColor=white">
  <img alt="Windows" src="https://img.shields.io/badge/Windows-10%20%7C%2011-0078D4?style=flat-square&logo=windows11&logoColor=white">
</p>

<p>
  <a href="#overview">Overview</a> ·
  <a href="#gesture-controls">Gestures</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#testing">Testing</a>
</p>

</div>

---

## Overview

Hand Frame & Draw has two interaction modes:

| Mode | Purpose |
| --- | --- |
| **Frame** | Two L-shaped hand gestures define a monochrome region with a moving scanner line and corner-only viewfinder. |
| **Draw** | The index fingertip controls a persistent solid-line drawing canvas. An open palm changes the line color. |

The capture pipeline always keeps the newest camera frame, corrects gesture geometry for the camera aspect ratio, and tolerates brief detection loss. This keeps motion responsive without adding heavy smoothing.

## Gesture controls

| Gesture | Hold time | Result |
| --- | ---: | --- |
| Two hands forming **L + L** | — | Create and move the monochrome frame |
| Index finger only | 3 seconds | Run the `3 → 2 → 1` countdown and enter Draw mode |
| Move the index finger | — | Draw a line that follows the fingertip |
| One open palm / 5 fingers | 0.45 seconds | Change the drawing color |
| Two open palms / 10 fingers | 0.65 seconds | Clear the canvas and return to Frame mode |

Release an open-palm gesture briefly before repeating it. This prevents one hold from triggering multiple actions.

## Installation

Requirements:

- Windows 10 or Windows 11
- Python 3.14.4
- Internal or external webcam

Open PowerShell in the project directory, then run:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py
```

If PowerShell blocks virtual-environment activation, allow scripts only for the current terminal session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

> [!IMPORTANT]
> Do not install `opencv-python` alongside `opencv-contrib-python`. Both packages provide `cv2` and can conflict.

## Configuration

The default configuration uses camera `0`, resolution `640×480`, two hands, and a mirrored selfie view.

```powershell
python main.py --camera 0 --width 640 --height 480 --max-hands 2 --no-mirror
```

| Option | Default | Description |
| --- | ---: | --- |
| `--camera` | `0` | Camera device index |
| `--width` | `640` | Requested frame width |
| `--height` | `480` | Requested frame height |
| `--max-hands` | `2` | Maximum tracked hands; must be at least `2` |
| `--no-mirror` | off | Disable the mirrored selfie view |

Press `Q` or `Esc` to close the application.

## Architecture

```mermaid
flowchart LR
    Camera["Webcam"] --> Capture["Latest-frame capture"]
    Capture --> Tracker["MediaPipe Hand Landmarker"]
    Tracker --> Classifier["Gesture classifier"]
    Classifier --> Controller{"Interaction state"}
    Controller --> Frame["Frame mode"]
    Controller --> Draw["Draw mode"]
    Frame --> Window["OpenCV output"]
    Draw --> Window
```

| Component | Responsibility |
| --- | --- |
| `camera_stream.py` | Continuously drains the camera and exposes only the newest frame |
| `hand_tracker.py` | Loads MediaPipe and converts results into application value objects |
| `gestures.py` | Classifies finger states using aspect-ratio-aware hand geometry |
| `interaction.py` | Handles countdowns, gesture debounce, mode changes, and drawing state |
| `roi_filter.py` | Renders the grayscale ROI, scanner line, and corner frame |
| `main.py` | Connects capture, tracking, interaction, rendering, and cleanup |

Large camera frames are downscaled to a maximum inference edge of `640` pixels. Only the active ROI is converted to grayscale, while short dropout windows keep gestures and framing stable during fast movement.

## Model integrity

The bundled `models/hand_landmarker.task` file is validated before use. Expected SHA-256:

```text
FBC2A30080C3C557093B5DDFC334698132EB341044CCEE322CCF8BCF3607CDE1
```

Verify it in PowerShell:

```powershell
(Get-FileHash .\models\hand_landmarker.task -Algorithm SHA256).Hash
```

## Testing

Run the complete unit and model smoke-test suite:

```powershell
python -m unittest discover -s tests -v
```

The suite covers camera concurrency, landmark conversion, aspect-ratio-aware gestures, countdown timing, dropout tolerance, drawing persistence, ROI rendering, and resource cleanup. Manual webcam testing is still recommended because lighting, camera drivers, and backgrounds vary between systems.

## Troubleshooting

| Problem | Recommended action |
| --- | --- |
| Camera cannot be opened | Close other camera applications, check Windows camera permissions, or try `--camera 1`. |
| Tracking is unstable | Improve lighting, keep the full hand visible, avoid hand overlap, and use `640×480`. |
| `cv2` or `mediapipe` is missing | Activate `.venv`, then run `python -m pip install -r requirements.txt`. |
| Gestures do not trigger | Keep fingers clearly extended or folded and hold the gesture for the documented duration. |
| Model validation fails | Restore the bundled model and verify its SHA-256 checksum. |

## Privacy

Camera frames are processed in memory and are not recorded or transmitted by this project. MediaPipe may attempt its own diagnostic telemetry connection; that behavior comes from the third-party runtime and is separate from the application's frame-processing pipeline.
 