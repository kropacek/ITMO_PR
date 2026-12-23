"""Проверки физического результата извлечения на ходу."""

import numpy as np
import pytest

from sortbot_sim.scenarios import extract_control as controller
from sortbot_sim.scenarios.control import execute, finish, prepare


@pytest.mark.parametrize("perturbed, speed", [(False, .24), (True, .28)])
def test_moving_extraction(perturbed, speed):
    scenario, sim = prepare(controller, perturbed)
    part = sim.data.body("part")
    socket = sim.data.body("socket")
    z0 = part.xpos[2]
    base_positions = []
    velocities = []

    def record():
        # Записываем движение каретки от захвата до конца подъёма.
        if controller.CLOSE_S <= sim.time < controller.STOP_S:
            velocities.append(sim.data.joint("belt").qvel[0])
            base_positions.append(sim.base_pose[0])

    result = execute(controller, scenario, sim, on_step=record)
    assert result["success"], result
    assert result["valid_frames"] >= 20
    assert result["estimated_speed_m_s"] == pytest.approx(speed, abs=.001)
    np.testing.assert_allclose(velocities, speed, atol=.002)
    assert controller.reach_diameter(sim) == pytest.approx(2.303, abs=.001)
    assert np.ptp(base_positions) > 2.303
    assert min(result["part_travel_m"], result["tip_travel_m"]) > 2.303
    assert result["peak_tilt_deg"] < 2
    assert result["peak_offset_mm"] < 3
    assert result["peak_correction_mm"] > .05
    assert part.xpos[2] - z0 > controller.NOMINAL.depth + .003
    assert socket.xpos[0] - part.xpos[0] > .1
    assert result["final_load_n"] == pytest.approx(controller.NOMINAL.mass * 9.81, abs=.005)
    np.testing.assert_allclose(sim.cmd_vel, 0)
    assert sim.data.actuator("belt").ctrl[0] == 0


def test_lost_marker_stops_before_grasp():
    _, sim = prepare(controller)
    result = finish(controller.run(sim, lambda: None))
    assert not result["success"]
    assert sim.time < controller.CLOSE_S
    assert sim.gripper_closure < .1
    np.testing.assert_allclose(sim.cmd_vel, 0)
    assert sim.data.actuator("belt").ctrl[0] == 0


def test_feedback_compensates_speed_bias(monkeypatch):
    # Изолируем силовую коррекцию. В обоих опытах у камеры одна и та же
    # искусственная погрешность скорости +1 мм/с, механика остаётся реальной.
    def trial():
        _, sim = prepare(controller, perturbed=True)
        tcp = sim.data.site("robot/pinch_site")

        def biased_marker():
            x = .281 * (sim.time - sim.dt)
            world = np.array([x, .48, .474])
            return tcp.xmat.reshape(3, 3).T @ (world - tcp.xpos)

        return finish(controller.run(sim, biased_marker))

    controlled = trial()
    monkeypatch.setattr(controller, "_compensate", lambda correction, *_: correction)
    baseline = trial()
    assert controlled["success"] and not baseline["success"]
    assert controlled["peak_tilt_deg"] < 1 and 2 < baseline["peak_tilt_deg"]
    assert controlled["peak_offset_mm"] < baseline["peak_offset_mm"]
    assert 0 < controlled["peak_wall_normal_force_n"] < baseline["peak_wall_normal_force_n"]
