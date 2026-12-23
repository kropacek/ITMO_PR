"""Carry a free ball on a wrist-mounted tray over a variable grade"""

from functools import partial
from xml.etree import ElementTree as ET

import numpy as np

from sortbot_vision.targets import estimate_ball
from .base import HOME, LANE, Scenario, box, numbers, wait

RADIUS = .012
OFFSET = .065
DROP = .058
GRADE = .055


def add_road(scene, robot, grade=GRADE):
    """Constrain base height and pitch to the parabolic road profile"""
    base = robot.find(".//body[@name='base_link']")
    constraints = robot.find("equality")
    for name, kind, axis, coefficients in (
        ("rise", "slide", "0 0 1", [0, 0, grade, 0, 0]),
        ("pitch", "hinge", "0 1 0", [0, -2 * grade, 0, 0, 0])
    ):
        ET.SubElement(base, "joint", name=name, type=kind, axis=axis)
        ET.SubElement(
            constraints,
            "joint",
            joint1=name,
            joint2="joint_x",
            polycoef=numbers(coefficients),
            solref=".005 1"
        )

    # Both extra base coordinates start at zero
    for key in robot.findall("keyframe/key"):
        q = key.get("qpos").split()
        key.set("qpos", " ".join(q[:3] + ["0", "0"] + q[3:]))

    world = scene.find("worldbody")
    world.remove(world.find("geom[@name='ground']"))
    for x in np.arange(-.55, 2., .1):
        box(
            world,
            [x, 0, grade * x**2 - .011],
            [.05, .65, .01],
            ".25 .30 .36",
            euler=numbers([0, -np.arctan(2 * grade * x), 0]),
            contype="0",
            conaffinity="0"
        )


def build(scene, robot, *, grade=GRADE, start_xy=(0., 0.)):
    add_road(scene, robot, grade)
    wrist = robot.find(".//body[@name='bracelet_link']")
    pinch = np.fromstring(wrist.find("site[@name='pinch_site']").get("pos"), sep=" ")
    tray = ET.SubElement(
        wrist,
        "body",
        name="tray",
        pos=numbers(pinch + [0, -OFFSET, -DROP])
    )
    color = ".72 .60 .4"
    box(tray, [0, 0, -.002], [.074, .06, .002], color, mass=".09")
    box(tray, [0, OFFSET, .006], [.009, .009, .012], color, mass=".012")
    for sign in (-1, 1):
        box(tray, [sign * .072, 0, .009], [.002, .06, .009], color, mass=".01")
        box(tray, [0, sign * .058, .009], [.07, .002, .009], color, mass=".01")

    ball = ET.SubElement(
        scene.find("worldbody"),
        "body",
        name="ball",
        pos=numbers([OFFSET + start_xy[0], LANE + start_xy[1], HOME - DROP + RADIUS])
    )
    ET.SubElement(ball, "freejoint")
    ET.SubElement(
        ball,
        "geom",
        type="sphere",
        size=str(RADIUS),
        mass=".012",
        rgba="0 1 1 1",
        condim="6",
        friction=".8 .0001 .00002"
    )


def demo(sim):
    """Accelerate, brake and reverse on the slope"""
    sim.set_gripper(True)
    yield from wait(sim, .8)
    for speed, seconds in ((.22, 3), (0, 1), (-.18, 2), (0, .5)):
        sim.set_cmd_vel(speed, 0, 0)
        yield from wait(sim, seconds)


def estimate(frame, transform):
    return estimate_ball(frame, transform, DROP - RADIUS)


def create_scenario(*, grade=GRADE, start_xy=(0., 0.)):
    """Start offset in metres along world X and Y, grade in inverse metres."""
    builder = partial(build, grade=grade, start_xy=start_xy)
    return Scenario("Ball on tray", "ball", builder, demo, estimate)
