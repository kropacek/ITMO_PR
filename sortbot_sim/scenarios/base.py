"""Shared geometry and motion primitives for the TidyBot workcells"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from xml.etree import ElementTree as ET

import numpy as np

from sortbot_motion.skills import top_down
from sortbot_sim import SortingSim
from sortbot_vision.types import RgbdFrame

LANE = .48
TABLE = .43
HOME = .72


@dataclass(frozen=True)
class Scenario:
    title: str
    target: str
    build: Callable[[ET.Element, ET.Element], None]
    demo: Callable[[SortingSim], Iterator[None]]
    estimate: Callable[[RgbdFrame, np.ndarray], np.ndarray | None]
    start_x: float = 0.


def numbers(values):
    return " ".join(map(str, values))


def arm_pose(sim, x, height, seed=None):
    """Keep the fingers perpendicular to the lane"""
    q, ok = sim.solve_ik([x, LANE, height], top_down(np.pi / 2), seed)
    if not ok:
        raise ValueError(f"Unreachable gripper target at x={x}, z={height}")
    return q


def wait(sim, seconds):
    for _ in range(round(seconds / sim.dt)):
        sim.step()
        yield


def move(sim, x, height, seconds):
    """Interpolate closely spaced IK waypoints to limit lateral drift"""
    start = sim.arm_target
    z = sim.data.site_xpos[sim.pinch_site, 2]
    segments = max(1, int(np.ceil(abs(height - z) / .02)))
    path = [start]
    for target in np.linspace(z, height, segments + 1)[1:]:
        path.append(arm_pose(sim, x, target, path[-1]))

    steps = round(seconds / sim.dt)
    for step in range(1, steps + 1):
        t = step / steps
        progress = t * t * (3 - 2 * t) * segments
        index = min(int(progress), segments - 1)
        fraction = progress - index
        sim.set_arm_target(path[index] + fraction * (path[index + 1] - path[index]))
        sim.step()
        yield


def box(parent, pos, half_size, color, **attrs):
    """Add a MuJoCo box using half-extents and an opaque RGB color"""
    ET.SubElement(
        parent,
        "geom",
        type="box",
        pos=numbers(pos),
        size=numbers(half_size),
        rgba=color + " 1",
        **attrs
    )


def add_marker(body, height, side):
    """Add four marker dots without changing mass or contact forces"""
    # Corner order must match the object points used by solvePnP
    colors = ("1 0 0", "0 1 0", "0 0 1", "1 0 1")
    corners = ((-1, -1), (1, -1), (1, 1), (-1, 1))
    for color, (x, y) in zip(colors, corners):
        ET.SubElement(
            body,
            "geom",
            type="cylinder",
            pos=numbers([x * side / 2, y * side / 2, height + .0001]),
            size=numbers([side * .15, .0001]),
            rgba=color + " 1",
            mass="0",
            contype="0",
            conaffinity="0"
        )
