import os
import sys

# MuJoCo выбирает графический контекст при импорте. Явный выбор пользователя сохраняем.
if sys.platform == "darwin":
    os.environ.setdefault("MUJOCO_GL", "cgl")
elif sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

from sortbot_sim.sim import SortingSim

__all__ = ["SortingSim"]
