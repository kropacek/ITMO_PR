"""Движение по одному маршруту с регулятором поддона и с зафиксированной рукой."""

import numpy as np
import pytest

from sortbot_sim.scenarios import tray_control
from sortbot_sim.scenarios.control import execute, finish, prepare


@pytest.mark.parametrize("perturbed", [False, True])
def test_ball_stays_near_center_through_reversal(perturbed):
    scenario, sim = prepare(tray_control, perturbed=perturbed)
    home = sim.arm_target
    passive = finish(tray_control.run(sim, None, stabilize=False))
    np.testing.assert_array_equal(sim.arm_target, home)
    assert passive["rms_offset_mm"] > 40

    sim.reset()
    motion = []

    def record():
        plate = sim.data.body("robot/tray")
        relative = plate.xmat.reshape(3, 3).T @ (sim.body_pos("ball") - plate.xpos)
        motion.append([*relative, sim.cmd_vel[0], sim.data.joint("robot/pitch").qpos[0]])

    active = execute(tray_control, scenario, sim, on_step=record)
    print("Fixed arm", passive)
    print("Stabilized", active)
    assert active["success"], active["reason"]
    assert active["valid_frames"] >= .95 * active["frames"] > 0
    assert active["furthest_x_m"] == pytest.approx(passive["furthest_x_m"], abs=.001)
    assert active["final_x_m"] == pytest.approx(passive["final_x_m"], abs=.001)
    x, y, z, speed, pitch = np.array(motion).T
    assert max(speed) > .2 and min(speed) < -.15
    assert np.ptp(pitch) > .06
    assert np.max(np.hypot(x, y)) < .04
    np.testing.assert_allclose(z, .012, atol=.004)
    assert active["rms_offset_mm"] == pytest.approx(1000 * np.sqrt(np.mean(x**2 + y**2)))
    assert active["rms_offset_mm"] < .2 * passive["rms_offset_mm"]
    np.testing.assert_array_equal(sim.cmd_vel, 0.)


@pytest.mark.parametrize("perturbed", [False, True])
def test_removing_visual_feedback_degrades_balance(perturbed):
    # С теми же командами разгона и торможения сообщаем регулятору,
    # что шарик всегда находится по центру. Физика шарика не меняется.
    _, sim = prepare(tray_control, perturbed=perturbed)
    blind = finish(tray_control.run(sim, lambda: tray_control.CENTER))
    print("Fixed observation", blind)
    assert not blind["success"]
    assert blind["rms_offset_mm"] > 10


def test_lost_ball_stops_moving_base():
    _, sim = prepare(tray_control)
    samples = iter([tray_control.CENTER] * 14 + [None, tray_control.CENTER, None, None])
    result = finish(tray_control.run(sim, lambda: next(samples)))
    assert not result["success"]
    assert "Камера" in result["reason"]
    assert sim.time == pytest.approx(1.9)
    assert sim.base_pose[0] > .01
    np.testing.assert_array_equal(sim.cmd_vel, 0.)
