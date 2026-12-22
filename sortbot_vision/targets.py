"""Locate marked objects and a rolling ball in the pinch frame"""

import cv2
import numpy as np


def _dot_center(mask):
    """Return the center only if exactly one complete dot is visible"""
    height, width = mask.shape
    count, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    center = None

    # Component zero is the background
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if x == 0 or y == 0 or x + w >= width or y + h >= height:
            continue

        # Reject noise, elongated shapes and sparse reflections
        if area < 6 or min(w, h) < .4 * max(w, h) or area < .45 * w * h:
            continue
        if center is not None:
            return None
        center = centers[index]

    return center


def marker_pixels(rgb):
    """Find the red, green, blue and magenta dots in marker corner order"""
    # Signed channels keep negative color differences from wrapping around
    red, green, blue = cv2.split(rgb.astype(np.int16))
    scores = (
        red - 2 * np.maximum(green, blue),
        green - np.maximum(red, blue),
        blue - np.maximum(red, green),
        np.minimum(red, blue) - green
    )

    pixels = []
    for score in scores:
        mask = (score > 55).astype(np.uint8)
        center = _dot_center(mask)
        if center is None:
            return None
        pixels.append(center)

    return np.array(pixels)


def estimate_marker(frame, tcp_from_camera, side, height):
    """Return the object center in the pinch frame, or None"""
    pixels = marker_pixels(frame.rgb)
    if pixels is None:
        return None

    k = frame.intrinsics
    intrinsics = np.array([
        [k.fx, 0, k.cx],
        [0, k.fy, k.cy],
        [0, 0, 1]
    ])
    corners = side / 2 * np.array([
        [-1., -1, 0],
        [1, -1, 0],
        [1, 1, 0],
        [-1, 1, 0]
    ])

    ok, rotation, translation = cv2.solvePnP(
        corners,
        pixels,
        intrinsics,
        None,
        flags=cv2.SOLVEPNP_IPPE
    )
    if not ok or not np.isfinite(translation).all() or translation[2, 0] <= 0:
        return None

    projected, _ = cv2.projectPoints(
        corners,
        rotation,
        translation,
        intrinsics,
        None
    )
    residuals = pixels - projected[:, 0]
    error = np.sqrt(np.mean(np.sum(residuals ** 2, axis=1)))
    if not np.isfinite(error) or error >= 1.5:
        return None

    # The marker normal must point toward the camera
    orientation = cv2.Rodrigues(rotation)[0]
    position = translation[:, 0]
    if orientation[:, 2] @ position >= 0:
        return None

    center = position - orientation[:, 2] * (height + .0002)
    return tcp_from_camera[:3, :3] @ center + tcp_from_camera[:3, 3]


def estimate_ball(frame, tcp_from_camera, center_z):
    """Intersect the cyan ball sightline with its center plane on the tray"""
    red, green, blue = cv2.split(frame.rgb.astype(np.int16))
    mask = (np.minimum(green, blue) - red > 55).astype(np.uint8)
    center = _dot_center(mask)
    if center is None:
        return None

    k = frame.intrinsics
    u, v = center
    ray = np.array([(u - k.cx) / k.fx, (v - k.cy) / k.fy, 1])
    origin = tcp_from_camera[:3, 3]
    direction = tcp_from_camera[:3, :3] @ ray
    if abs(direction[2]) < 1e-8:
        return None
    distance = (center_z - origin[2]) / direction[2]
    return origin + distance * direction if distance > 0 else None
