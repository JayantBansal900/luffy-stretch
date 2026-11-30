"""All tunable settings in one place."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
FACE_MODEL_PATH = BASE_DIR / "models" / "face_landmarker.task"
HAND_MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"

# Camera
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
WINDOW_NAME = "Luffy Stretch"

# Pinch thresholds, as a fraction of hand size (wrist -> middle-finger base).
# Using a ratio instead of pixels makes the pinch work the same whether the
# hand is close to the camera or far away.
PINCH_ON = 0.35
PINCH_OFF = 0.55
PINCH_RELEASE_FRAMES = 8   # frames the fingers must stay open before release
HAND_LOST_FRAMES = 5       # frames without a hand before the grab is dropped

# Grab: the pinch must be this close to the face (fraction of face width).
GRAB_RANGE = 0.2

# Snap-back spring (after you let go). Lower damping = more wobble.
SPRING_STIFFNESS = 220.0
SPRING_DAMPING = 13.0
MAX_SPRING_DT = 0.05       # s, keeps the spring stable if a frame is slow

# Landmark smoothing (One-Euro filter)
SMOOTHING = True
SMOOTH_MIN_CUTOFF = 1.5    # Hz; lower = steadier when still, but more lag
SMOOTH_BETA = 0.01         # higher = less lag when moving fast

# Hands: 1 is faster; 2 lets you pull with both hands (press H to switch).
MAX_HANDS = 1

# The stretched skin: the picture itself is warped, so it is always the
# person's real skin. Sizes are fractions of the face width (cheek to cheek),
# so the effect looks the same near the camera or far away.
WARP_RADIUS = 0.35         # least skin dragged along (grows with the stretch)
MAX_STRETCH = 0.5          # how far the skin itself can move before it resists
STRETCH_FOLLOW = 1.0       # for small pulls, skin moves this much of the finger

# Window
WINDOW_SCALE = 1.5            # window size = camera frame * this (drag to resize)
START_FULLSCREEN = False      # F toggles full screen

# Fun extras
SOUND = True                  # 'boing' on a big snap-back (Windows); M toggles
COMIC_EFFECT = True           # 'BOING!' comic burst on a big snap-back
COMIC_MIN_STRETCH = 0.5       # in face widths: smaller stretches stay quiet

# Overlay
SHOW_DEBUG_ON_START = False   # D toggles the mesh / numbers overlay
TOAST_SECONDS = 1.5

# Screenshots (S) and recordings (R) are saved here.
CAPTURE_DIR = BASE_DIR / "captures"

# Values tuned in the Settings window (T) are saved here and override the
# numbers above. Delete the file (or use Reset) to go back to these defaults.
SETTINGS_PATH = BASE_DIR / "settings.json"
