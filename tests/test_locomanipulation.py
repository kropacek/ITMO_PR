"""Integration checks for the three TidyBot workcells"""

import numpy as np
import pytest

from sortbot_sim.camera import SimCamera
from sortbot_sim.scenarios import SCENARIOS, create_sim
from sortbot_sim.scenarios.extract import Conveyor
from sortbot_sim.sensors import tcp_from_camera, tool_weight, wrist_wrench


def test_push_reaches_target_and_rolls_back():
    scenario = SCENARIOS["push"]()
    sim = create_sim(scenario)
    target = sim.data.site("target")
    start = sim.body_pos("container")
    peak = start.copy()
    for _ in scenario.demo(sim):
        pos = sim.body_pos("container")
        if pos[0] > peak[0]:
            peak = pos

    assert abs(peak[0] - target.xpos[0]) < sim.model.site("target").size[0]
    assert peak[2] > start[2] + .03
    assert sim.body_pos("container")[0] < peak[0] - .05


def test_extract_holds_part_after_carriage_moves():
    conveyor = Conveyor()
    scenario = SCENARIOS["extract"](conveyor)
    sim = create_sim(scenario)
    start = sim.body_pos("part")
    for _ in scenario.demo(sim):
        pass

    assert sim.body_pos("part")[2] > start[2] + conveyor.depth
    assert sim.body_pos("socket")[0] > start[0] + .1
    load = wrist_wrench(sim) - tool_weight(sim)
    assert np.linalg.norm(load[:3]) == pytest.approx(conveyor.mass * 9.81, abs=.005)


def test_tray_follows_grade_and_ball_rolls():
    scenario = SCENARIOS["tray"]()
    sim = create_sim(scenario)
    offsets = []
    for _ in scenario.demo(sim):
        tray = sim.data.body("robot/tray")
        offset = tray.xmat.reshape(3, 3).T @ (sim.body_pos("ball") - tray.xpos)
        offsets.append(offset)

    assert sim.data.joint("robot/pitch").qpos[0] < -.01
    assert np.ptp(np.array(offsets)[:, 1]) > .02
    assert abs(offset[0]) < .074 and abs(offset[1]) < .06
    assert offset[2] == pytest.approx(.012, abs=.002)


@pytest.mark.parametrize("name", SCENARIOS)
def test_wrist_position_during_motion(name):
    scenario = SCENARIOS[name]()
    sim = create_sim(scenario)
    camera = SimCamera(sim)
    try:
        transform = tcp_from_camera(sim, camera)
        for step, _ in enumerate(scenario.demo(sim), start=1):
            if step % round(1 / sim.dt):
                continue
            position = scenario.estimate(camera.capture(), transform)
            assert position is not None
            tcp = sim.data.site("robot/pinch_site")
            expected = tcp.xmat.reshape(3, 3).T @ (sim.body_pos(scenario.target) - tcp.xpos)
            assert np.linalg.norm(position - expected) < .005
    finally:
        camera.close()


def test_static_wrench_with_off_center_load():
    sim = create_sim(SCENARIOS["extract"]())
    for _ in range(round(1 / sim.dt)):
        sim.step()
    np.testing.assert_allclose(wrist_wrench(sim), tool_weight(sim), atol=1e-4)

    # MuJoCo applies the external wrench at the link center of mass in world axes
    link = sim.model.site_bodyid[sim.pinch_site]
    force = np.array([1., 2., -3.])
    torque = np.array([.01, .02, .03])
    sim.data.xfrc_applied[link] = np.r_[force, torque]
    for _ in range(round(1 / sim.dt)):
        sim.step()

    tcp = sim.data.site("robot/pinch_site")
    rotation = tcp.xmat.reshape(3, 3).T
    lever = sim.data.xipos[link] - tcp.xpos
    expected = np.r_[-rotation @ force, -rotation @ (torque + np.cross(lever, force))]
    np.testing.assert_allclose(wrist_wrench(sim) - tool_weight(sim), expected, atol=1e-4)
