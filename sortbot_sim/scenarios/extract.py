from dataclasses import dataclass
from xml.etree import ElementTree as ET

from sortbot_vision.targets import estimate_marker
from .base import HOME, LANE, TABLE, Scenario, add_marker, box, move, numbers, wait


@dataclass(frozen=True)
class Conveyor:
    """Configure the moving socket and the part it carries"""
    # Carriage speed in meters per second
    speed: float = .08
    # Maximum carriage displacement along X, in meters
    travel: float = .95
    # Socket depth in meters
    depth: float = .036
    # Gap between the part and each socket wall, in meters
    clearance: float = .0015
    # Part mass in kilograms
    mass: float = .024
    # Distance between adjacent marker centers in meters
    marker_size: float = .012
    # Carriage floor mass in kilograms, excluding the walls and the part
    carriage_mass: float = .4

    def set_running(self, data, enabled):
        """Set the carriage speed or stop the drive"""
        data.actuator("belt").ctrl[0] = self.speed if enabled else 0.


def add_conveyor(root, config):
    """Build the sliding socket and place a free part inside it"""
    world = root.find("worldbody")
    bed = ET.SubElement(
        world,
        "body",
        name="socket",
        pos=numbers([0, LANE, TABLE + .01])
    )
    ET.SubElement(
        bed,
        "joint",
        name="belt",
        type="slide",
        axis="1 0 0",
        range=numbers([0, config.travel])
    )
    ET.SubElement(
        root.find("actuator"),
        "velocity",
        name="belt",
        joint="belt",
        kv="800",
        forcerange="-40 40"
    )

    # Leave the specified clearance on all four sides of the part
    grey = ".32 .4 .48"
    box(bed, [0, 0, -.005], [.045, .045, .005], grey,
        mass=str(config.carriage_mass), name="socket_floor")
    half_width = .009 + config.clearance
    half_length = .016 + config.clearance
    half_depth = config.depth / 2
    for side in (-1, 1):
        box(
            bed,
            [side * (half_width + .004), 0, half_depth],
            [.004, half_length + .008, half_depth],
            grey
        )
        box(
            bed,
            [0, side * (half_length + .004), half_depth],
            [half_width, .004, half_depth],
            grey
        )

    box(
        world,
        [config.travel / 2, LANE, TABLE - .012],
        [config.travel / 2 + .05, .05, .011],
        ".16 .21 .24"
    )

    # The part rests on the socket floor and protrudes 32 mm above the rim
    part = ET.SubElement(
        world,
        "body",
        name="part",
        pos=numbers([0, LANE, TABLE + .01 + half_depth + .016])
    )
    ET.SubElement(part, "freejoint")
    box(
        part,
        [0] * 3,
        [.009, .016, half_depth + .016],
        ".88 .52 .08",
        mass=str(config.mass)
    )
    return part


def create_scenario(conveyor=Conveyor()):
    """Lift from the socket, then move the unloaded carriage"""
    height = conveyor.depth / 2 + .016

    def build(scene, robot):
        # Aim at the narrow marker between the closed fingers
        wrist = robot.find(".//camera[@name='wrist']")
        del wrist.attrib["quat"]
        wrist.set("xyaxes", "1 0 0 0 .94 .34")
        part = add_conveyor(scene, conveyor)
        add_marker(part, height, conveyor.marker_size)
        for x in (0, conveyor.travel):
            z = TABLE - .023
            box(scene.find("worldbody"), [x, LANE, z / 2], [.025, .05, z / 2], ".3 .35 .4")

    def demo(sim):
        yield from wait(sim, .6)
        yield from move(sim, 0, TABLE + conveyor.depth + .061, 1.6)
        sim.set_gripper(True)
        yield from wait(sim, .6)
        yield from move(sim, 0, HOME, 1.6)
        conveyor.set_running(sim.data, True)
        yield from wait(sim, 2)
        conveyor.set_running(sim.data, False)
        yield from wait(sim, .5)

    def estimate(frame, transform):
        return estimate_marker(frame, transform, conveyor.marker_size, height)

    return Scenario("Moving socket", "part", build, demo, estimate)
