"""Build independent TidyBot workcells without modifying the stock robot"""

from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco

from ..sim import SortingSim
from . import extract, push, tray
from .base import HOME, arm_pose

ROOT = Path(__file__).resolve().parents[2]
SCENARIOS = {
    "push": push.create_scenario,
    "extract": extract.create_scenario,
    "tray": tray.create_scenario,
}


def create_sim(scenario):
    """Attach the instrumented arm and set the workcell home pose"""
    scene = ET.parse(ROOT / "scenes/locomanipulation.xml").getroot()
    folder = ROOT / "models/stanford_tidybot"
    robot = ET.parse(folder / "tidybot.xml").getroot()
    robot.find("compiler").set("meshdir", str(folder / "assets"))
    sensors = ET.SubElement(robot, "sensor")
    for kind in ("force", "torque"):
        ET.SubElement(sensors, kind, name=f"wrist_{kind}", site="pinch_site")

    scenario.build(scene, robot)
    workcell = mujoco.MjSpec.from_string(ET.tostring(scene, encoding="unicode"))
    tidybot = mujoco.MjSpec.from_string(ET.tostring(robot, encoding="unicode"))
    workcell.attach(tidybot, prefix="robot/", frame=workcell.worldbody.add_frame())
    sim = SortingSim(model=workcell.compile())
    q = arm_pose(sim, scenario.start_x, HOME)
    home = sim.model.key("robot/home")
    home.qpos[sim.arm_qadr] = q
    home.ctrl[sim.arm_act] = q
    sim.reset()
    return sim
