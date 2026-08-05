<div align="center">

<h1>Hand Frame & Draw</h1>

<p><strong>Real-time hand tracking for camera framing and air drawing.</strong></p>

<p>
  A lightweight Windows desktop application built with Python, MediaPipe, and OpenCV.<br>
  Control the entire experience exclusively through hand gestures, eliminating the need for a mouse or on-screen interface.
</p>

<p>
  <img alt="Python 3.14" src="https://img.shields.io/badge/Python-3.14-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="MediaPipe 0.10.35" src="https://img.shields.io/badge/MediaPipe-0.10.35-00897B?style=flat-square&logo=google&logoColor=white">
  <img alt="OpenCV 5.0" src="https://img.shields.io/badge/OpenCV-5.0-5C3EE8?style=flat-square&logo=opencv&logoColor=white">
  <img alt="Windows" src="https://img.shields.io/badge/Windows-10%20%7C%2011-0078D4?style=flat-square&logo=windows11&logoColor=white">
</p>

<p>
  <a href="#overview">Overview</a> •
  <a href="#gesture-controls">Gestures</a> •
  <a href="#installation">Installation</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#testing">Testing</a>
</p>

</div>

---

## <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#0969da" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"></path><circle cx="12" cy="12" r="3"></circle></svg> Overview

Hand Frame & Draw operates via two distinct interaction modes:

| Mode | Purpose |
| --- | --- |
| **Frame** | Two L-shaped hand gestures define a monochrome region featuring a moving scanner line and a corner-only viewfinder. |
| **Draw** | The index fingertip controls a persistent solid-line drawing canvas. An open palm gesture dynamically alters the line color. |

The capture pipeline ensures the most recent camera frame is always utilized, corrects gesture geometry to account for camera aspect ratios, and gracefully tolerates brief detection losses. This approach maintains responsive motion tracking while minimizing the need for aggressive data smoothing.

## <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#0969da" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M18 11V6a2 2 0 0 0-2-2a2 2 0 0 0-2 2"></path><path d="M14 10V4a2 2 0 0 0-2-2a2 2 0 0 0-2 2v2"></path><path d="M10 10.5V6a2 2 0 0 0-2-2a2 2 0 0 0-2 2v8"></path><path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.86-5.99-2.34l-3.6-3.6a2 2 0 0 1 2.83-2.82L7 15"></path></svg> Gesture Controls

| Gesture | Hold Duration | Result |
| --- | ---: | --- |
| Two hands forming **L + L** | — | Create and manipulate the monochrome frame. |
| Index finger only | 3.0 seconds | Initiate the `3 → 2 → 1` countdown and transition to Draw mode. |
| Move index finger | — | Render a continuous line tracking the fingertip's trajectory. |
| One open palm (5 fingers) | 0.45 seconds | Cycle the active drawing color. |
| Two open palms (10 fingers) | 0.65 seconds | Clear the drawing canvas and revert to Frame mode. |

> **Note:** To prevent a single hold gesture from triggering multiple sequential actions, users must briefly release an open-palm gesture before repeating it.

## <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#0969da" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path><polyline points="7 10 12 15 17 10"></polyline><line x1="12" y1="15" x2="12" y2="3"></line></svg> Installation

**System Requirements:**
- Windows 10 or Windows 11
- Python 3.14.4
- Internal or external webcam

Open PowerShell within the project directory and execute the following commands:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py
