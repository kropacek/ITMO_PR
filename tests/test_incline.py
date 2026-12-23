"""Проверки подъёма, отката и нижней границы времени последовательной подачи."""
import runpy
from pathlib import Path

import numpy as np
import pytest

from sortbot_sim import SortingSim

demo = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/13_push_incline.py"))


@pytest.mark.parametrize("mode", demo["MODES"])
def test_feed(mode):
    sim = SortingSim(demo["SCENE"])
    assert demo["run"](sim, mode) == (mode == "sync")


def test_free_tray_slides_down():
    sim = SortingSim(demo["SCENE"])
    along = sim.data.body("ramp").xmat.reshape(3, 3)[:, 1].copy()
    top = sim.body_pos("tray") + along * demo["STROKE"]
    # Контрольный опыт: поддон наверху в покое, рука в исходной позе.
    joint = sim.model.body("tray").jntadr[0]
    offset = sim.model.jnt_qposadr[joint]
    sim.data.qpos[offset:offset + 3] = top
    for _ in range(round(1 / sim.dt)):
        sim.step()
    rollback = (top - sim.body_pos("tray")) @ along
    print(f"Откат без поддержки за 1 с: {rollback:.3f} м")
    assert rollback > 0.4


def test_sequential_lower_bound():
    # Проекция на 0.4Y + Z. База движется без поворота, суставы при этом
    # неподвижны. При движении только руки ограничена скорость кисти.
    sim = SortingSim(demo["SCENE"])
    along = sim.data.body("ramp").xmat.reshape(3, 3)[:, 1]
    weight = np.array([0, 0.4, 1])
    norm = np.linalg.norm(weight)
    required = weight @ along * demo["STROKE"] - norm * demo["TOLERANCE"]
    rate = max(0.4 * demo["BASE_LIMIT"], norm * demo["ARM_LIMIT"])
    print(f"Минимальное время при чередовании: ≥ {required/rate:.2f} с")
    assert required / rate > demo["DEADLINE"]
