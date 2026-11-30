"""Settings you can change live from the Settings window (press T).

Each Param maps an integer slider to a config value (value = slider * scale).
Changes are written straight into the `config` module, which the effects
read every frame, so they apply immediately. Tuned values are saved to
settings.json and loaded again on the next start.
"""

import json
import math
from dataclasses import dataclass

import config


@dataclass(frozen=True)
class Param:
    label: str     # slider name (keep short: the slider label is narrow)
    attr: str      # config attribute
    lo: int        # slider range
    hi: int
    scale: float   # config value = slider value * scale
    unit: str
    hint: str

    def to_slider(self, value):
        return int(round(min(max(value / self.scale, self.lo), self.hi)))

    def to_value(self, slider):
        slider = min(max(int(slider), self.lo), self.hi)
        value = slider * self.scale
        return int(value) if self.scale == 1 else round(value, 4)


PARAMS = [
    Param("Stretch max %", "MAX_STRETCH", 10, 150, 0.01, "", "how far skin moves (% of face width)"),
    Param("Follow %", "STRETCH_FOLLOW", 20, 100, 0.01, "", "how closely skin follows the fingers"),
    Param("Skin radius %", "WARP_RADIUS", 15, 100, 0.01, "", "skin dragged along (% of face width)"),
    Param("Grab range %", "GRAB_RANGE", 5, 60, 0.01, "", "how close to the face a pinch grabs"),
    Param("Spring stiff", "SPRING_STIFFNESS", 50, 600, 1, "", "snap-back speed"),
    Param("Spring damp", "SPRING_DAMPING", 2, 40, 1, "", "lower = more wobble"),
    Param("Pinch on %", "PINCH_ON", 10, 80, 0.01, "", "grab when the gap is below this"),
    Param("Pinch off %", "PINCH_OFF", 20, 120, 0.01, "", "let go when the gap is above this"),
    Param("Smoothing", "SMOOTHING", 0, 1, 1, "", "1 = filter landmark jitter"),
    Param("Smooth Hz x10", "SMOOTH_MIN_CUTOFF", 1, 50, 0.1, "Hz", "lower = steadier, more lag"),
    Param("Smooth fast", "SMOOTH_BETA", 0, 100, 0.001, "", "higher = less lag on fast moves"),
]

PINCH_GAP = 0.05  # PINCH_OFF is kept at least this far above PINCH_ON

# Values from config.py, captured before anything is loaded or changed.
DEFAULTS = {p.attr: getattr(config, p.attr) for p in PARAMS}


def current():
    return {p.attr: getattr(config, p.attr) for p in PARAMS}


def apply(values):
    """Write values (attr -> value) into config, clamped to each slider's
    range, with PINCH_OFF kept above PINCH_ON. Unknown keys are ignored.
    Returns the values actually applied."""
    by_attr = {p.attr: p for p in PARAMS}
    applied = {}
    for attr, value in values.items():
        p = by_attr.get(attr)
        if p is None or not isinstance(value, (int, float)) or not math.isfinite(value):
            continue
        if isinstance(value, bool) and attr != "SMOOTHING":
            continue
        applied[attr] = p.to_value(p.to_slider(value))
    merged = {**current(), **applied}
    if merged["PINCH_OFF"] < merged["PINCH_ON"] + PINCH_GAP:
        applied["PINCH_OFF"] = round(merged["PINCH_ON"] + PINCH_GAP, 4)
    for attr, value in applied.items():
        setattr(config, attr, bool(value) if attr == "SMOOTHING" else value)
    return applied


def reset():
    apply(DEFAULTS)


def save(path):
    """Save only the values that differ from config.py. Removes the file when
    everything is back to default."""
    changed = {k: v for k, v in current().items() if v != DEFAULTS[k]}
    if changed:
        path.write_text(json.dumps(changed, indent=2) + "\n", encoding="utf-8")
    elif path.exists():
        path.unlink()
    return changed


def load(path):
    """Apply saved values, if the file exists. Returns the applied values;
    a broken file is ignored (and reported) instead of crashing the app."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        print(f"Ignoring {path.name}: {err}")
        return {}
    if not isinstance(data, dict):
        print(f"Ignoring {path.name}: expected a JSON object")
        return {}
    return apply(data)
