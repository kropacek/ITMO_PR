"""Запуск через командную строку и независимая проверка записи измерений."""

import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "examples/09_locomanipulation.py"


def test_controlled_run_records_actual_motion(tmp_path):
    trace = tmp_path / "experiment" / "tray.csv"
    output = subprocess.check_output(
        [sys.executable, str(SCRIPT), "tray", "--perturbed", "--seed", "17",
         "--headless", "--json", "--trace", str(trace)],
        text=True, timeout=120,
    )
    result = json.loads(output)
    assert result["success"] and result["perturbed"]
    assert result["seed"] == 17 and result["mode"] == "feedback"
    with trace.open(newline="") as stream:
        samples = list(csv.DictReader(stream))
    assert len(samples) == round(result["time_s"] / .002)
    assert float(samples[0]["time_s"]) == 0
    assert float(samples[-1]["time_s"]) == pytest.approx(result["time_s"] - .002)
    radius2 = [float(s["relative_x_m"])**2 + float(s["relative_y_m"])**2 for s in samples]
    assert 1000 * np.sqrt(np.mean(radius2)) == pytest.approx(result["rms_offset_mm"])


def test_legacy_demo_is_not_a_measured_run():
    output = subprocess.check_output(
        [sys.executable, str(SCRIPT), "extract", "--demo", "--json", "--headless"],
        text=True, timeout=120,
    )
    result = json.loads(output)
    assert result["mode"] == "demo" and "success" not in result
