"""Pull the person's own skin, like pulling a cheek.

The picture itself is warped (no strand or shape is drawn on top): the skin
under the pinch moves toward the fingers and the skin around it follows with
a smooth falloff, so the real face texture stretches, bulges and thins out.

Forward map:  p -> p + offset * w(|p - anchor| / radius),   w = (1 - t)^P
It never folds as long as radius > P * |offset|, so the radius grows with the
stretch (a bigger pull drags a bigger patch of skin, like real skin). The
image is drawn with the exact inverse of that map (fixed-point iteration on a
coarse grid, then upsampled), so the pixel at the anchor lands exactly where
the fingers are held.

The skin stops following the fingers after a while (a soft limit), like real
skin that resists being stretched too far.
"""

import cv2
import numpy as np

import config

P = 1.6                # falloff exponent: >1 gives a pinched, tent-like peak
FOLD_SAFETY = 1.9      # radius >= this * |offset| (P is the fold limit)
INVERSE_ITERATIONS = 24
GRID_STEP = 4          # px between solved points; the rest is interpolated


def skin_offset(pull, face_size):
    """How far the skin moves (px) for a finger pull vector (px).

    Small pulls: the skin follows the finger (STRETCH_FOLLOW). Big pulls: it
    eases toward MAX_STRETCH (a fraction of the face width) and the fingers
    slip ahead of it, instead of tearing a hole in the face."""
    pull = np.asarray(pull, dtype=float)
    length = float(np.hypot(*pull))
    if length == 0:
        return np.zeros(2)
    max_px = config.MAX_STRETCH * face_size
    reach = max_px * np.tanh(config.STRETCH_FOLLOW * length / max_px)
    return pull / length * reach


def warp_radius(offset, face_size):
    return max(config.WARP_RADIUS * face_size, FOLD_SAFETY * float(np.hypot(*offset)))


def falloff(distance, radius):
    """1 at the anchor, easing to 0 at `radius`."""
    t = np.clip(1.0 - np.asarray(distance, dtype=np.float32) / radius, 0.0, 1.0)
    return t ** P


def displace_points(points, anchor, offset, face_size):
    """Forward map for (N, 2) points, e.g. face landmarks for the debug mesh."""
    points = np.asarray(points, dtype=np.float32)
    r = warp_radius(offset, face_size)
    w = falloff(np.linalg.norm(points - np.asarray(anchor, np.float32), axis=1), r)
    return points + np.outer(w, offset).astype(np.float32)


def _resize_aligned(field, width, height):
    """Bilinear resize where the corner samples land exactly on the corner
    pixels (cv2.resize aligns pixel centers instead, which shifts the field)."""
    ch, cw = field.shape
    mx = np.linspace(0, cw - 1, width, dtype=np.float32)
    my = np.linspace(0, ch - 1, height, dtype=np.float32)
    return cv2.remap(field.astype(np.float32),
                     np.ascontiguousarray(np.broadcast_to(mx, (height, width))),
                     np.ascontiguousarray(np.broadcast_to(my[:, None], (height, width))),
                     cv2.INTER_LINEAR)


def apply_skin_pull(frame, anchor, pull, face_size):
    """Return a copy of `frame` with the skin at `anchor` pulled toward
    anchor + skin_offset(pull)."""
    offset = skin_offset(pull, face_size)
    ox, oy = float(offset[0]), float(offset[1])
    if abs(ox) < 0.05 and abs(oy) < 0.05:
        return frame
    ax, ay = float(anchor[0]), float(anchor[1])
    r = warp_radius((ox, oy), face_size)

    # Skin never leaves the disk of radius r around the anchor, so only that
    # square changes.
    h, w = frame.shape[:2]
    x0, x1 = max(0, int(ax - r) - 1), min(w, int(ax + r) + 2)
    y0, y1 = max(0, int(ay - r) - 1), min(h, int(ay + r) + 2)
    if x0 >= x1 or y0 >= y1:
        return frame

    rw, rh = x1 - x0, y1 - y0
    cw, ch = max(2, -(-rw // GRID_STEP) + 1), max(2, -(-rh // GRID_STEP) + 1)
    gy, gx = np.mgrid[0:ch, 0:cw].astype(np.float32)
    gx = x0 + gx * (rw - 1) / (cw - 1)
    gy = y0 + gy * (rh - 1) / (ch - 1)
    # Solve p + offset * w(|p - anchor|) = x for p.
    px, py = gx, gy
    for _ in range(INVERSE_ITERATIONS):
        wgt = falloff(np.hypot(px - ax, py - ay), r)
        px = gx - ox * wgt
        py = gy - oy * wgt

    fy, fx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    map_x = fx + _resize_aligned(px - gx, rw, rh)
    map_y = fy + _resize_aligned(py - gy, rw, rh)
    out = frame.copy()
    out[y0:y1, x0:x1] = cv2.remap(frame, map_x, map_y, interpolation=cv2.INTER_CUBIC,
                                  borderMode=cv2.BORDER_REPLICATE)
    return out


def hand_mask(shape, points, grow=0.07, feather=0.05):
    """Soft 0..1 mask of a hand from its 21 landmarks (a hull around them,
    grown a little). `grow` / `feather` are fractions of the hand size."""
    h, w = shape[:2]
    pts = np.round(np.asarray(points, dtype=np.float32)).astype(np.int32)
    size = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(pts), 255)
    g = int(round(grow * size))
    if g > 0:
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1, 2 * g + 1)))
    f = int(round(feather * size)) | 1
    return cv2.GaussianBlur(mask, (f, f), 0).astype(np.float32) / 255.0


def keep_hands(warped, original, hand_points_list):
    """Paste the hands from `original` over `warped`, so the fingers stay
    sharp and holding the stretched skin instead of being dragged with it."""
    if warped is original:
        return warped
    mask = np.zeros(original.shape[:2], np.float32)
    for pts in hand_points_list:
        mask = np.maximum(mask, hand_mask(original.shape, pts))
    ys, xs = np.nonzero(mask > 0.01)
    if ys.size == 0:
        return warped
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    m = mask[y0:y1, x0:x1, None]
    region = warped[y0:y1, x0:x1].astype(np.float32) * (1 - m) + original[y0:y1, x0:x1].astype(np.float32) * m
    out = warped.copy()
    out[y0:y1, x0:x1] = np.clip(region, 0, 255).astype(np.uint8)
    return out
