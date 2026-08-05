<p><strong>Real-time hand tracking for camera framing and air drawing.</strong></p>

<p>
  A lightweight Windows desktop demo built with Python, MediaPipe, and OpenCV.
  Control the entire experience with hand gestures—no mouse or on-screen controls required.
  A lightweight Windows desktop application built with Python, MediaPipe, and OpenCV.<br>
  Control the entire experience exclusively through hand gestures, eliminating the need for a mouse or on-screen interface.
</p>

<p>
@@ -17,145 +17,52 @@
</p>

<p>
  <a href="#overview">Overview</a> ·
  <a href="#gesture-controls">Gestures</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#overview">Overview</a> •
  <a href="#gesture-controls">Gestures</a> •
  <a href="#installation">Installation</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#testing">Testing</a>
</p>

</div>

---

## Overview
## <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#0969da" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"></path><circle cx="12" cy="12" r="3"></circle></svg> Overview

Hand Frame & Draw has two interaction modes:
Hand Frame & Draw operates via two distinct interaction modes:

| Mode | Purpose |
| --- | --- |
| **Frame** | Two L-shaped hand gestures define a monochrome region with a moving scanner line and corner-only viewfinder. |
| **Draw** | The index fingertip controls a persistent solid-line drawing canvas. An open palm changes the line color. |
| **Frame** | Two L-shaped hand gestures define a monochrome region featuring a moving scanner line and a corner-only viewfinder. |
| **Draw** | The index fingertip controls a persistent solid-line drawing canvas. An open palm gesture dynamically alters the line color. |

The capture pipeline always keeps the newest camera frame, corrects gesture geometry for the camera aspect ratio, and tolerates brief detection loss. This keeps motion responsive without adding heavy smoothing.
The capture pipeline ensures the most recent camera frame is always utilized, corrects gesture geometry to account for camera aspect ratios, and gracefully tolerates brief detection losses. This approach maintains responsive motion tracking while minimizing the need for aggressive data smoothing.

## Gesture controls
## <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#0969da" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M18 11V6a2 2 0 0 0-2-2a2 2 0 0 0-2 2"></path><path d="M14 10V4a2 2 0 0 0-2-2a2 2 0 0 0-2 2v2"></path><path d="M10 10.5V6a2 2 0 0 0-2-2a2 2 0 0 0-2 2v8"></path><path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.86-5.99-2.34l-3.6-3.6a2 2 0 0 1 2.83-2.82L7 15"></path></svg> Gesture Controls

| Gesture | Hold time | Result |
| Gesture | Hold Duration | Result |
| --- | ---: | --- |
| Two hands forming **L + L** | — | Create and move the monochrome frame |
| Index finger only | 3 seconds | Run the `3 → 2 → 1` countdown and enter Draw mode |
| Move the index finger | — | Draw a line that follows the fingertip |
| One open palm / 5 fingers | 0.45 seconds | Change the drawing color |
| Two open palms / 10 fingers | 0.65 seconds | Clear the canvas and return to Frame mode |
| Two hands forming **L + L** | — | Create and manipulate the monochrome frame. |
| Index finger only | 3.0 seconds | Initiate the `3 → 2 → 1` countdown and transition to Draw mode. |
| Move index finger | — | Render a continuous line tracking the fingertip's trajectory. |
| One open palm (5 fingers) | 0.45 seconds | Cycle the active drawing color. |
| Two open palms (10 fingers) | 0.65 seconds | Clear the drawing canvas and revert to Frame mode. |

Release an open-palm gesture briefly before repeating it. This prevents one hold from triggering multiple actions.
> **Note:** To prevent a single hold gesture from triggering multiple sequential actions, users must briefly release an open-palm gesture before repeating it.

## Installation

Requirements:
## <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#0969da" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path><polyline points="7 10 12 15 17 10"></polyline><line x1="12" y1="15" x2="12" y2="3"></line></svg> Installation

**System Requirements:**
- Windows 10 or Windows 11
- Python 3.14.4
- Internal or external webcam

Open PowerShell in the project directory, then run:
Open PowerShell within the project directory and execute the following commands:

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
