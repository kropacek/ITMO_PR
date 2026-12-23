"""Стабилизация шарика по изображению с компенсацией ускорения базы."""

import numpy as np

from . import tray
from .base import HOME, LANE

# Центр шарика над серединой поддона в системе схвата. Его ось Z смотрит вниз.
CENTER = np.array([0., tray.OFFSET, tray.DROP - tray.RADIUS])
DURATION = 10.0
CONTROL_PERIOD = .02
CAMERA_PERIOD = .1


def create_scenario(perturbed=False):
    if perturbed:
        return tray.create_scenario(grade=.085, start_xy=(.015, -.015))
    return tray.create_scenario()


def _route(t):
    """Скорость и ускорение вдоль X. Подъём на 0,66 м по X и возврат на 0,36 м."""
    ramp = .8
    for start, speed, duration in ((1.2, .22, 3.8), (5.8, -.18, 2.8)):
        elapsed = t - start
        if 0 < elapsed < duration:
            edge = min(elapsed, duration - elapsed)
            if edge >= ramp:
                return speed, 0.
            phase = np.pi * edge / ramp
            sign = 1 if elapsed < ramp else -1
            return .5 * speed * (1 - np.cos(phase)), sign * .5 * speed * np.pi / ramp * np.sin(phase)
    return 0., 0.


def _arm_goal(sim, slope):
    """Поворот вокруг центра шарика, чтобы при наклоне сам поддон не толкал шарик."""
    normal = np.r_[slope, 1.]
    normal /= np.linalg.norm(normal)
    lateral = np.cross(normal, [1., 0., 0.])
    lateral /= np.linalg.norm(lateral)
    rotation = np.column_stack([lateral, np.cross(lateral, normal), -normal])
    x = sim.base_pose[0]
    center = [x + tray.OFFSET, LANE, HOME + tray.GRADE * x**2 - CENTER[2]]
    return sim.solve_ik(center - rotation @ CENTER, rotation, sim.arm_target)


class _Balance:
    """Регулятор в осях движения и поперёк него. Положение и скорость в единицах СИ."""

    def __init__(self, sim):
        # Измеряем прогиб под нагрузкой при остановленной базе. Ось Z схвата
        # противоположна нормали поддона, поэтому это уже поправка с нужным знаком.
        tcp = sim.data.site("robot/pinch_site")
        self.bias = tcp.xmat.reshape(3, 3)[:2, 2].copy()
        self.slope = np.zeros(2)
        self.position = np.zeros(2)
        self.velocity = np.zeros(2)
        self.last_seen = None

    def update(self, observation, t):
        if observation is None or not np.isfinite(observation).all():
            # Переживаем один потерянный кадр, не экстраполируя скорость бессрочно.
            self.velocity *= .3
            return self.last_seen is not None and t - self.last_seen < 1.5 * CAMERA_PERIOD

        # Схват X направлен вдоль Y мира, схват Y — вдоль X мира.
        position = (observation - CENTER)[[1, 0]]
        if self.last_seen is not None:
            measured = (position - self.position) / (t - self.last_seen)
            self.velocity = .7 * measured + .3 * self.velocity
        self.position = position
        self.last_seen = t
        return True

    def tilt(self, acceleration):
        # Для удержания на разгоне нормаль должна наклониться на a/g вперёд.
        # Отклонению и скорости шарика противодействуем по обеим осям.
        target = self.bias + [acceleration / 9.81, 0.] - 1.0 * self.position - .35 * self.velocity
        self.slope += .7 * (np.clip(target, -.1, .1) - self.slope)
        return self.slope


def _measure(sim):
    """Точное положение для итоговой оценки, независимо от камеры и регулятора."""
    plate = sim.data.body("robot/tray")
    x, y, z = plate.xmat.reshape(3, 3).T @ (sim.body_pos("ball") - plate.xpos)
    return np.hypot(x, y), abs(z - tray.RADIUS)


def run(sim, observe, *, stabilize=True):
    """С фиксированной рукой (stabilize=False) выполняется тот же маршрут для сравнения."""
    sim.set_gripper(True)
    period = round(CONTROL_PERIOD / sim.dt)
    frame = round(CAMERA_PERIOD / sim.dt)
    settle = round(.2 / sim.dt)
    balance = None
    radii = []
    peak_height_error = furthest = 0.
    failure = None
    try:
        for i in range(round(DURATION / sim.dt)):
            t = i * sim.dt
            speed, acceleration = _route(t)
            sim.set_cmd_vel(speed, 0, 0)
            if stabilize and i >= settle:
                if balance is None:
                    balance = _Balance(sim)
                tick = i - settle
                if tick % frame == 0 and not balance.update(observe(), t):
                    failure = "Камера потеряла шарик"
                    break
                if tick % period == 0:
                    start = sim.arm_target
                    goal, ok = _arm_goal(sim, balance.tilt(acceleration))
                    if not ok:
                        failure = "Требуемый наклон поддона недостижим"
                        break
                fraction = (tick % period + 1) / period
                sim.set_arm_target(start + fraction * (goal - start))
            sim.step()
            radius, height_error = _measure(sim)
            radii.append(radius)
            peak_height_error = max(peak_height_error, height_error)
            furthest = max(furthest, sim.base_pose[0])
            yield
    finally:
        sim.set_cmd_vel(0, 0, 0)

    rms = np.sqrt(np.mean(np.square(radii)))
    if not failure:
        if abs(furthest - .66) > .01 or abs(sim.base_pose[0] - .30) > .01:
            failure = "База не прошла заданный маршрут"
        elif not (peak_height_error < .004 and max(radii) < .040):
            failure = "Шарик вышел из допустимой области поддона"
        elif rms > .010 or radii[-1] > .005:
            failure = "Не достигнута точность стабилизации"
    return {
        "success": failure is None,
        "reason": failure or "База прошла маршрут, шарик удержан у центра",
        "rms_offset_mm": float(1000 * rms),
        "max_offset_mm": float(1000 * max(radii)),
        "final_offset_mm": float(1000 * radii[-1]),
        "max_height_error_mm": float(1000 * peak_height_error),
        "furthest_x_m": float(furthest),
        "final_x_m": float(sim.base_pose[0]),
    }
