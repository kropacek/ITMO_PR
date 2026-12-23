"""Проверки физического результата и защит активного толкания."""

import numpy as np
import pytest

from sortbot_sim.scenarios import push_control
from sortbot_sim.scenarios.control import execute, prepare


@pytest.mark.parametrize("perturbed", [False, True])
def test_push_with_wrist_feedback(perturbed):
    scenario, sim = prepare(push_control, perturbed=perturbed)
    ramp = sim.data.body("ramp")
    along = ramp.xmat.reshape(3, 3)[:, 0]
    target = sim.data.site("target")
    tcp = sim.data.site("robot/pinch_site")
    errors = []
    heights = []
    speeds = []

    def record():
        # Положение из физического движка доступно только проверке.
        pos = sim.body_pos("container")
        errors.append((pos - target.xpos) @ along)
        if sim.cmd_vel[0] > 0 and .10 <= (pos - ramp.xpos) @ along <= .50:
            heights.append(tcp.xpos[2] - pos[2])
            speeds.append(sim.cmd_vel[0])

    result = execute(push_control, scenario, sim, on_step=record)
    assert result["success"], result
    assert result["valid_frames"] > 30
    assert result["peak_contact_force_n"] > .05
    assert sim.base_pose[0] > .50
    assert result["hold_s"] == 2.
    assert max(np.abs(errors[-round(2 / sim.dt):])) < .010
    np.testing.assert_array_equal(sim.cmd_vel, 0)
    # На более крутом подъёме рука сохраняет рабочую высоту с точностью 3 мм,
    # а повышенное усилие приводит к снижению скорости на среднем участке.
    assert heights
    np.testing.assert_allclose(heights, .036, atol=.003)
    if perturbed:
        assert np.mean(speeds) < .090
    else:
        assert np.mean(speeds) > .095


def _run_fault(sim, observe):
    steps = push_control.run(sim, observe)
    for _ in range(round(10 / sim.dt)):
        try:
            next(steps)
        except StopIteration as done:
            assert not done.value["success"]
            np.testing.assert_array_equal(sim.cmd_vel, 0)
            return done.value["reason"]
    pytest.fail("Контроллер не остановился после отказа")


def _perfect_marker(sim):
    tcp = sim.data.site("robot/pinch_site")
    return tcp.xmat.reshape(3, 3).T @ (sim.body_pos("container") - tcp.xpos)


def test_push_stops_when_marker_disappears():
    _, sim = prepare(push_control)

    def interrupted_camera():
        return _perfect_marker(sim) if sim.time < 5 else None

    assert "метка" in _run_fault(sim, interrupted_camera)
    assert 5 < sim.time < 5.5


@pytest.mark.parametrize("channel", [0, 3])
def test_push_stops_on_force_or_torque_overload(monkeypatch, channel):
    _, sim = prepare(push_control)
    measure = push_control.wrist_wrench

    def overload(sim):
        wrench = measure(sim)
        if sim.time >= 5:
            wrench[channel] += 10
        return wrench

    monkeypatch.setattr(push_control, "wrist_wrench", overload)
    assert "Перегрузка" in _run_fault(sim, lambda: _perfect_marker(sim))
    assert 5 <= sim.time < 5.01


def test_push_needs_force_confirmation(monkeypatch):
    _, sim = prepare(push_control)
    monkeypatch.setattr(push_control, "wrist_wrench", push_control.tool_weight)
    assert "контакт" in _run_fault(sim, lambda: _perfect_marker(sim))
    assert sim.base_pose[0] < .11
