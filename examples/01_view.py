"""Шаг 1. Открыть сцену в интерактивном просмотрщике MuJoCo.

Запуск: python examples/01_view.py

Здесь нет нашего кода управления: просмотрщик сам крутит цикл физики.
Что попробовать:
  * мышь: левая кнопка вращает камеру, правая двигает, колесо приближает;
  * двойной клик по телу выбирает его, Ctrl + правая кнопка тянет его силой;
  * правая панель, раздел Control: ползунки приводов (база, рука, захват);
  * левая панель, раздел Simulation: пауза, сброс, выбор ключевого кадра (Key);
  * клавиши [ и ] переключают камеры, в том числе камеры на самом роботе.
"""
import argparse

import mujoco
import mujoco.viewer

from sortbot_sim import SortingSim
from sortbot_sim.sim import SCENE_PATH

parser = argparse.ArgumentParser()
parser.add_argument("--scene", default=SCENE_PATH, help="Путь к XML-файлу сцены MuJoCo")
sim = SortingSim(scene_path=parser.parse_args().scene)
mujoco.viewer.launch(sim.model, sim.data)
