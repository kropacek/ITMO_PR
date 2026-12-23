"""Извлечение детали из гнезда на движущейся каретке."""

from dataclasses import dataclass, field, replace

import mujoco
import numpy as np

from sortbot_motion.skills import top_down
from sortbot_sim.ik import solve_ik
from sortbot_sim.sensors import tool_weight, wrist_wrench
from . import extract
from .base import HOME, LANE, TABLE

# Скорость каретки известна контроллеру только приблизительно.
NOMINAL = extract.Conveyor(speed=.24, travel=5.5, carriage_mass=3.2)
CLOSE_S = 2.8
COMPLIANCE_S = CLOSE_S + .5
LIFT_S = 3.46
LIFT_SPEED = .003
LIFT_HEIGHT = NOMINAL.depth + .006
BRAKE_S = .5
HOLD_S = .5
STOP_S = LIFT_S + LIFT_HEIGHT / LIFT_SPEED


def create_scenario(perturbed=False):
    """Геометрия неизменна. Скорость задаётся при подготовке эксперимента."""
    return extract.create_scenario(NOMINAL)


def setup(sim, perturbed=False):
    """Начинаем со сцены, где лента и груз уже движутся с общей скоростью."""
    conveyor = replace(NOMINAL, speed=.28) if perturbed else NOMINAL
    conveyor.set_running(sim.data, True)
    sim.data.joint("belt").qvel[0] = conveyor.speed
    free_joint = sim.model.body("part").jntadr[0]
    sim.data.qvel[sim.model.jnt_dofadr[free_joint]] = conveyor.speed
    mujoco.mj_forward(sim.model, sim.data)


@dataclass
class Tracker:
    """До захвата деталь движется вместе с кареткой. После него их пути расходятся."""

    samples: list = field(default_factory=list)
    speed: float = NOMINAL.speed

    def update(self, time, tcp, offset):
        if offset is None or not np.isfinite(offset).all():
            return
        position = tcp.xpos + tcp.xmat.reshape(3, 3) @ offset
        self.samples.append((time, position[0]))
        if len(self.samples) >= 4:
            # Оцениваем скорость по свежим кадрам, снятым с меньшего расстояния.
            times, positions = np.array(self.samples[-18:]).T
            v, _ = np.polyfit(times, positions, 1)
            self.speed = float(np.clip(v, .15, .32))

    def error(self, time, tcp):
        if not self.samples:
            return 0.
        stamp, x = self.samples[-1]
        return x + (time - stamp) * self.speed - tcp.xpos[0]


def _load(sim):
    """Усилия руки на инструмент в мировых осях за вычетом веса инструмента."""
    rotation = sim.data.site_xmat[sim.pinch_site].reshape(3, 3)
    wrench = wrist_wrench(sim) - tool_weight(sim)
    return np.r_[rotation @ wrench[:3], rotation @ wrench[3:]]


def _compensate(correction, filtered, period):
    # Результирующая боковая сила приложена ниже запястья. При положительной Fx
    # момент My отрицателен. Возвращаем руку в сторону, где нагрузка уменьшается.
    fx, fy, _, mx, my, _ = filtered
    lateral = np.array([fx - 5 * my, fy + 5 * mx])
    step = np.clip(-.015 * period * lateral, -.0002, .0002)
    return np.clip(correction + step, -.015, .015)


def _control(sim, observe):
    """Принимает только данные камеры, датчиков запястья и состояния робота."""
    tracker = Tracker()
    tcp = sim.data.site("robot/pinch_site")
    orientation = top_down(np.pi / 2)
    q = sim.arm_target
    correction = np.zeros(2)
    filtered = np.zeros(6)
    peak_force = peak_torque = peak_correction = 0.
    ticks = round(.02 / sim.dt)
    period = ticks * sim.dt
    failure = ""

    for j in range(round((STOP_S + BRAKE_S + HOLD_S) / period)):
        t = j * period
        if t < CLOSE_S:
            if j % 5 == 0:
                tracker.update(t, tcp, observe())
            last = tracker.samples[-1][0] if tracker.samples else 0.
            if t - last >= .3:
                failure = "Камера потеряла метку до захвата"
                break
            dx = tracker.error(t, tcp)
            if (j + 1) * period >= CLOSE_S and (len(tracker.samples) < 4 or abs(dx) > .002):
                failure = "Не удалось совместить схват с деталью"
                break
            speed = np.clip(tracker.speed + 4 * dx, 0, .35)
        else:
            sim.set_gripper(min(1., (t - CLOSE_S) / .45))
            speed = tracker.speed * np.clip(1 - (t - STOP_S) / BRAKE_S, 0, 1)
        sim.set_cmd_vel(speed, 0, 0)

        if t >= LIFT_S and not .55 <= sim.gripper_closure <= .78:
            failure = "Деталь не удерживается пальцами"
            break
        if COMPLIANCE_S <= t < STOP_S:
            if np.linalg.norm(filtered[:3]) > 4:
                failure = "Превышено усилие при извлечении"
                break
            correction = _compensate(correction, filtered, period)
            peak_correction = max(peak_correction, np.linalg.norm(correction))

        # Кисть приближается плавно. После смыкания пальцев подъём равномерный.
        progress = np.clip((t + period - .6) / 1.7, 0, 1)
        grasp_z = TABLE + NOMINAL.depth + .065
        z = HOME + (grasp_z - HOME) * progress**2 * (3 - 2 * progress)
        z += np.clip((t + period - LIFT_S) * LIFT_SPEED, 0., LIFT_HEIGHT)
        # 2 мм компенсируют статическое отклонение руки под весом схвата.
        goal = np.array([sim.base_pose[0], LANE + .002, z])
        goal[:2] += correction
        target, ok = solve_ik(sim, goal, orientation, q, tol=1e-6)
        if not ok:
            failure = "Не удалось найти достижимую позу руки"
            break

        total = np.zeros(6)
        for k in range(1, ticks + 1):
            sim.set_arm_target(q + (target - q) * (k / ticks))
            sim.step()
            if CLOSE_S <= t < STOP_S:
                load = _load(sim)
                total += load
                peak_force = max(peak_force, np.linalg.norm(load[:3]))
                peak_torque = max(peak_torque, np.linalg.norm(load[3:]))
            yield
        q = target
        filtered = .6 * filtered + .4 * total / ticks

    return dict(reason=failure, estimated_speed_m_s=tracker.speed,
                peak_wrist_force_n=peak_force, peak_wrist_torque_nm=peak_torque,
                peak_correction_mm=1000 * peak_correction)


def _clearance(part, socket):
    """Высота самой нижней точки повёрнутой детали над кромкой гнезда."""
    half_size = [.009, .016, NOMINAL.depth / 2 + .016]
    vertical_extent = np.abs(part.xmat.reshape(3, 3)[2]) @ half_size
    return part.xpos[2] - vertical_extent - (socket.xpos[2] + NOMINAL.depth)


def reach_diameter(sim):
    """Верхняя граница хода кисти между двумя точками при неподвижном плече."""
    model = sim.model
    radius = np.linalg.norm(model.site_pos[sim.pinch_site])
    body = model.site_bodyid[sim.pinch_site]
    shoulder = model.body("robot/shoulder_link").id
    while body != shoulder:
        if body == 0:
            raise ValueError("Плечо не входит в кинематическую цепь схвата")
        radius += np.linalg.norm(model.body_pos[body])
        body = model.body_parentid[body]
    return 2 * radius


def _wall_load(sim, floor, part_id, socket_id):
    """Суммарное сжатие детали стенками. Противоположные контакты не гасят друг друга."""
    total = 0.
    force = np.empty(6)
    for i, (a, b) in enumerate(sim.data.contact.geom):
        if a == floor or b == floor:
            continue
        bodies = sim.model.geom_bodyid
        if ((bodies[a] == part_id and bodies[b] == socket_id) or
                (bodies[b] == part_id and bodies[a] == socket_id)):
            mujoco.mj_contactForce(sim.model, sim.data, i, force)
            total += force[0]
    return total


def run(sim, observe):
    """Истинное движение объекта используется только для оценки результата."""
    part, socket = sim.data.body("part"), sim.data.body("socket")
    floor = sim.model.geom("socket_floor").id
    peak_tilt = peak_offset = peak_wall = 0.
    travel = tip_travel = 0.
    tcp = sim.data.site("robot/pinch_site")
    start = None
    steps = _control(sim, observe)
    try:
        while True:
            try:
                next(steps)
            except StopIteration as done:
                result = done.value
                break
            if sim.time >= LIFT_S and not travel:
                if start is None:
                    start = part.xpos[0], tcp.xpos[0]
                peak_wall = max(peak_wall, _wall_load(sim, floor, part.id, socket.id))
                tilt = np.degrees(np.arccos(np.clip(part.xmat[8], -1, 1)))
                peak_tilt = max(peak_tilt, tilt)
                peak_offset = max(peak_offset, np.linalg.norm(part.xpos[:2] - socket.xpos[:2]))
                if _clearance(part, socket) > 0:
                    travel = part.xpos[0] - start[0]
                    tip_travel = tcp.xpos[0] - start[1]
            yield
    finally:
        steps.close()
        sim.set_cmd_vel(0, 0, 0)
        sim.data.actuator("belt").ctrl[0] = 0.

    gap = _clearance(part, socket)
    load = _load(sim)[2]
    failure = result["reason"]
    if not failure:
        if gap < .003 or not travel or abs(load - NOMINAL.mass * 9.81) > .03:
            failure = "Деталь не извлечена или потеряна при остановке"
        elif min(tip_travel, travel) <= reach_diameter(sim):
            failure = "Горизонтальный ход не превысил диаметр рабочей зоны руки"
        elif peak_tilt > 2. or peak_offset > .003:
            failure = "Превышен допустимый перекос или боковой сдвиг"
    result.update(success=not failure, reason=failure or "Деталь извлечена и удерживается после остановки",
                  peak_wall_normal_force_n=peak_wall,
                  part_travel_m=travel, tip_travel_m=tip_travel,
                  peak_tilt_deg=peak_tilt, peak_offset_mm=1000 * peak_offset,
                  clearance_mm=1000 * gap, final_load_n=load)
    return result
