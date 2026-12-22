from dataclasses import dataclass
from xml.etree import ElementTree as ET

import numpy as np

from sortbot_vision.targets import estimate_marker
from .base import HOME, LANE, TABLE, Scenario, add_marker, box, move, numbers, wait


@dataclass(frozen=True)
class Ramp:
    """Configure the roller ramp and its container"""
    # Incline angle in radians
    slope: float = .10
    # Distance along the incline in meters
    length: float = .64
    # Container mass in kilograms
    mass: float = .12
    # Initial container center measured uphill from the ramp origin, in meters
    start: float = .10
    # Distance between adjacent marker centers in meters
    marker_size: float = .022


def add_ramp(world, ramp):
    """Build the incline, passive rollers, side rails and guided container"""
    # Local X points uphill
    incline = ET.SubElement(
        world,
        "body",
        name="ramp",
        pos=numbers([0, LANE, TABLE]),
        euler=numbers([0, -ramp.slope, 0])
    )

    for x in np.arange(.01, ramp.length, .019):
        roller = ET.SubElement(
            incline,
            "body",
            pos=numbers([x, 0, 0])
        )
        ET.SubElement(
            roller,
            "joint",
            axis="0 1 0",
            damping=".00002"
        )
        ET.SubElement(
            roller,
            "geom",
            type="cylinder",
            size=".009 .044",
            mass=".006",
            euler="1.570796327 0 0",
            rgba=".42 .48 .56 1"
        )

    # The near rail prevents the chassis from pushing the container
    for side in (-1, 1):
        box(
            incline,
            [ramp.length / 2, side * .062, -.01],
            [ramp.length / 2, .003, .055],
            ".24 .32 .39",
            name="guard" if side == -1 else "rail"
        )
    box(incline, [-.004, 0, .008], [.004, .045, .008], ".3 .3 .3")
    ET.SubElement(
        incline,
        "site",
        name="target",
        type="box",
        size=".04 .044 .001",
        pos=numbers([ramp.length - .05, 0, .010]),
        rgba=".6 .6 .2 .5"
    )

    # Allow motion along the ramp and lift-off normal to its surface
    load = ET.SubElement(
        incline,
        "body",
        name="container",
        pos=numbers([ramp.start, 0, .035])
    )
    ET.SubElement(
        load,
        "joint",
        type="slide",
        axis="1 0 0",
        limited="true",
        range=numbers([.035 - ramp.start, ramp.length - .035 - ramp.start])
    )
    ET.SubElement(load, "joint", type="slide", axis="0 0 1")
    box(load, [0] * 3, [.035, .052, .025], ".85 .48 .08", mass=str(ramp.mass))
    return load


def create_scenario(ramp=Ramp()):
    """Push the container uphill with the fingers closed"""
    approach = -.065

    def build(scene, robot):
        world = scene.find("worldbody")
        load = add_ramp(world, ramp)
        add_marker(load, .025, ramp.marker_size)
        for x in (.04, ramp.length - .04):
            height = TABLE + x * np.sin(ramp.slope) - .026
            box(world, [x, LANE, height / 2], [.015, .065, height / 2], ".3 .35 .4")

    def demo(sim):
        sim.set_gripper(True)
        yield from wait(sim, .6)
        yield from move(sim, approach, TABLE + .080, 1.6)
        # Follow the grade as the base advances along the lane
        speed = .1
        sim.set_cmd_vel(speed, 0, 0)
        travel = ramp.length - .04
        duration = travel / (12 * speed)
        for distance in np.linspace(0, travel, 13)[1:]:
            height = TABLE + .080 + (distance + approach) * np.tan(ramp.slope)
            yield from move(sim, sim.base_pose[0] + approach, height, duration)
        sim.set_cmd_vel(0, 0, 0)
        yield from wait(sim, .5)
        # Back away with the rolling load in view
        sim.set_cmd_vel(-.09, 0, 0)
        yield from move(sim, sim.base_pose[0] + approach, HOME, 1.5)
        yield from wait(sim, 1.)
        sim.set_cmd_vel(0, 0, 0)

    def estimate(frame, transform):
        return estimate_marker(frame, transform, ramp.marker_size, .025)

    return Scenario("Container on rollers", "container", build, demo, estimate, start_x=approach)
