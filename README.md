# Luffy Stretch 🫲
[![CI](https://github.com/JayantBansal900/luffy-stretch/actions/workflows/ci.yml/badge.svg)](https://github.com/JayantBansal900/luffy-stretch/actions/workflows/ci.yml)

A real-time computer-vision toy inspired by rubber-band stretching: **pinch your skin with your thumb and index finger, pull, and your own face stretches like rubber** through the webcam feed.

Nothing is drawn on top of your face: the picture itself is warped, so the stretched skin is always your real skin. It runs entirely on your laptop's CPU using **Google MediaPipe** face and hand landmark models and **OpenCV**.

![Python](https://img.shields.io/badge/Python-3.11%20|%203.12-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4%20|%205-5C3EE8?logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Tasks_API-0097A7?logo=google&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

> 📸 _Demo GIF coming soon: add `docs/demo.gif` here._

---

## Features

**The stretch**
- **Real skin stretch**: a fold-free image warp with an exact inverse map. The skin under your pinch follows your fingers and the skin around it is dragged along, so cheeks, beard and texture all stretch naturally.
- **Skin resists**: small pulls are followed closely; big pulls ease off toward a limit, like real skin, instead of tearing a hole in the face.
- **Snap-back**: let go and a damped spring pulls the skin back with a wobble.
- **Fingers stay sharp**: the hand is pasted back on top of the warped frame, so your fingers hold the stretched skin instead of being dragged with it.
- **Two-hand mode** (`H`): pull two different spots at once.

**Fun extras**
- **BOING!** comic burst and a synthesized cartoon-spring sound on a big snap-back (the sound is generated with NumPy, no audio file needed; Windows only).
- **Stretch meter** with your personal best, measured in face widths, plus a "New record" message.

**Tracking and responsiveness**
- **478-point face mesh** and **21-point hand tracking** on every frame, run in parallel on two threads.
- **Pinch detection with hysteresis** (separate on / off thresholds, and a few frames of grace) so the grab doesn't flicker.
- **One-Euro filter** removes landmark jitter without adding lag when you move fast.
- **Low-lag camera**: frames are read on a background thread that keeps only the newest one, because the Windows camera driver otherwise queues 3-4 stale frames.
- **Everything scales with your face**: stretch sizes are fractions of the face width (cheek to cheek), so it looks the same near or far from the camera.

**Tools**
- **Live tuning window** (`T`): sliders for every important value; changes apply instantly and are saved to `settings.json`.
- **Full screen** (`F`), screenshots (`S`) and MP4 recording (`R`) with the effect baked in.
- **Debug overlay** (`D`): face mesh that bends with the skin, hand points and pinch numbers.

## How it works

```mermaid
flowchart LR
    A[Webcam thread<br/>newest frame only] --> B[MediaPipe<br/>Face Landmarker]
    A --> C[MediaPipe<br/>Hand Landmarker]
    B --> D[One-Euro<br/>smoothing]
    C --> D
    D --> E{Pinch ratio<br/>per hand}
    E -- "close + on the face" --> F[Grab the nearest<br/>face landmark]
    F --> G[State machine<br/>IDLE → PINCHED → STRETCHING → SNAP_BACK]
    G --> H[Skin-pull warp<br/>inverse map + remap]
    H --> I[Paste hands back<br/>+ comic burst]
    I --> J[Scale to window<br/>+ HUD]
```

1. **Detect**: each frame goes through the face and hand landmarkers at the same time.
2. **Pinch**: the thumb-index gap divided by the hand size (wrist to middle-finger base) decides the grab, so it works at any distance. The grab only starts when the pinch is near the face.
3. **Anchor**: the face landmark closest to the pinch is locked as the anchor and follows the face when you move your head.
4. **Warp**: the skin at the anchor moves by `offset = limit(pull)` and the surrounding skin follows with falloff `w = (1 − r/R)^1.6`. The warp never folds as long as `R > 1.6 · |offset|`, so the radius grows with the stretch. The image is drawn with the exact inverse of that map (fixed-point iterations on a coarse grid, then upsampled), which keeps it fast (about 2-9 ms per frame).
5. **Snap-back**: after release, a damped spring (semi-implicit Euler) pulls the finger-to-anchor vector back to zero, so the skin wobbles back.

## Controls

| Action | What happens |
|---|---|
| Pinch thumb + index on your face | Grabs the skin there (pinching in the air does nothing until your fingers reach the face) |
| Move your hand while pinching | Stretches the skin; the skin around it follows |
| Open your fingers | Lets go: the skin snaps back with a wobble |
| `F` | Full screen on / off (the window can also be resized by dragging) |
| `T` | Open / close the Settings window with live sliders |
| `H` | Switch between 1-hand and 2-hand mode |
| `M` | Sound on / off (Windows only) |
| `S` | Save a screenshot to `captures/` |
| `R` | Start / stop recording an MP4 to `captures/` |
| `D` | Show / hide the debug overlay (off at start) |
| `Q` or `Esc` | Quit |

1-hand mode is the default because it is faster: with 2 hands allowed, MediaPipe keeps searching for a second hand every frame.

## Run it locally

**Prerequisites:** Python 3.11 or 3.12 and a webcam. Developed and tested on Windows 11 with Python 3.12, MediaPipe 1.2 and OpenCV 5.1; the CI runs on Linux.

```bash
git clone https://github.com/JayantBansal900/luffy-stretch.git
cd luffy-stretch

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
python main.py
```

The two MediaPipe model files are included in `models/`. If they are ever missing, download them from Google's MediaPipe docs:
[face_landmarker.task](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) and
[hand_landmarker.task](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker).

**Tips:** sit facing the light (a dark, back-lit face is tracked worse), keep your face fully in the frame, and keep your hand open between pinches.

## Tuning

### Live, while the app runs

Press **`T`** to open the Settings window next to the camera view. Every slider applies immediately, so you can tune the stretch on your own face and lighting. The panel under the sliders shows the real values (yellow = changed from the default).

- Closing the window (`T` again or its X button) saves the changed values to `settings.json`; they load automatically next time.
- Set **Reset** to 1 to go back to the defaults in `config.py`.
- Delete `settings.json` to forget your tuning. It is git-ignored because it is personal to your camera and face.

### Defaults in `config.py`

| Setting | Default | Meaning |
|---|---|---|
| `PINCH_ON` / `PINCH_OFF` | `0.35` / `0.55` | Thumb-index gap, as a fraction of hand size, that starts / releases a grab |
| `GRAB_RANGE` | `0.2` | How close to the face (fraction of face width) a pinch must be to grab |
| `WARP_RADIUS` | `0.35` | Least amount of skin dragged along (grows with the stretch) |
| `MAX_STRETCH` | `0.5` | How far the skin itself can move before it resists |
| `STRETCH_FOLLOW` | `1.0` | How closely the skin follows small pulls |
| `SPRING_STIFFNESS` / `SPRING_DAMPING` | `220` / `13` | Snap-back speed and wobble (lower damping = more wobble) |
| `SMOOTHING`, `SMOOTH_MIN_CUTOFF`, `SMOOTH_BETA` | `True`, `1.5`, `0.01` | Landmark jitter filter (One-Euro) |
| `MAX_HANDS` | `1` | 1 or 2 hands at start |
| `WINDOW_SCALE`, `START_FULLSCREEN` | `1.5`, `False` | Window size and full screen at start |
| `SOUND`, `COMIC_EFFECT`, `COMIC_MIN_STRETCH` | `True`, `True`, `0.5` | The snap-back extras |
| `FRAME_WIDTH` / `FRAME_HEIGHT`, `CAMERA_INDEX` | `640` / `480`, `0` | Camera settings |

## Project structure

```
luffy-stretch/
├── main.py                  # App loop: read frame → detect → update state → warp → HUD
├── config.py                # Every tunable number, in one place
├── core/
│   ├── stretch_state.py     # Grab state machine per hand + snap-back spring
│   ├── smoothing.py         # One-Euro filter for face and hand landmarks
│   ├── tuning.py            # Live-tunable settings: ranges, validation, save / load
│   ├── recorder.py          # Screenshots and MP4 recording
│   └── video.py             # Threaded low-lag camera, timestamps, FPS counter
├── detectors/
│   ├── tracker.py           # Runs face + hand landmarkers in parallel → numpy arrays
│   ├── face_detector.py     # MediaPipe face landmarker wrapper
│   └── hand_detector.py     # MediaPipe hand landmarker wrapper
├── effects/
│   ├── skin_pull.py         # The stretch: fold-free warp + keeping the hands sharp
│   ├── comic.py             # "BOING!" comic burst
│   ├── face_mesh.py         # Debug mesh that bends with the skin
│   ├── face_connections.py  # Face mesh edges
│   └── triangulation.py     # Delaunay helper (not used yet)
├── utils/                   # Pinch ratio, nearest landmark, HUD, window / full screen,
│                            # boing sound, Settings window, log silencing
├── tests/                   # pytest suite, runs without a webcam
└── models/                  # MediaPipe .task files
```

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The suite needs no webcam. It covers the pinch ratio, the state machine and snap-back spring, the warp (identity, grabbed point lands where expected, never folds, only the pulled area changes), landmark smoothing, the threaded camera, recording, live tuning and the HUD / extras. GitHub Actions runs it on every push together with a smoke test that loads the real models.

## Roadmap

- [x] Warp the actual face pixels instead of drawing an overlay
- [x] Snap-back animation when the pinch is released
- [x] Two-hand support
- [x] Record clips straight to MP4
- [x] Live tuning sliders, full screen, sound and comic effect
- [ ] Demo GIF in this README
- [ ] Export recordings as GIF
- [ ] Web version with MediaPipe JS

## Author

**Jayant Bansal** · [GitHub](https://github.com/JayantBansal900)

Released under the [MIT License](LICENSE). Face and hand tracking by [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/guide); image processing by [OpenCV](https://opencv.org/).
