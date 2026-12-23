"""Толкание на роликах с наведением по RGB и коррекцией подачи по силе."""
from dataclasses import replace

import mujoco
import numpy as np

from sortbot_motion.skills import top_down
from sortbot_sim.sensors import tool_weight, wrist_wrench
from . import push
from .base import LANE, TABLE, move, wait

NOMINAL = push.Ramp()
TARGET = NOMINAL.length - .05      # координата центра вдоль роликов, м
CONTACT_HEIGHT = .036              # TCP над центром груза, м
FEED_FORCE = .25                   # уставка для движения, Н
HOLD_TIME = 2.
TOLERANCE = .010


def create_scenario(perturbed=False):
    """Условия опыта. Эти параметры недоступны регулятору."""
    actual = push.Ramp(slope=.15, mass=.20) if perturbed else NOMINAL
    return replace(push.create_scenario(actual), start_x=-.050)


def _observe(tcp, observe):
    center = observe()
    if center is None or not np.isfinite(center).all():
        return None
    return tcp.xpos + tcp.xmat.reshape(3, 3) @ center


def _distance(center):
    # Длина гипотенузы от начала рампы и известная высота центра над ней.
    return np.sqrt(max(center[0]**2 + (center[2] - TABLE)**2 - .034**2, 0.))


class _StopPush(Exception):
    """Условия безопасного прекращения подачи."""


def _feed(sim, observe):
    tcp = sim.data.site("robot/pinch_site")
    sim.set_gripper(True)
    yield from wait(sim, .7)
    center = _observe(tcp, observe)
    if (center is None or abs(center[1] - LANE) > .02
            or not 0 < center[0] < .15 or not .02 < center[2] - TABLE < .07):
        raise _StopPush("Контейнер не найден на направляющей")
    height = center[2] + CONTACT_HEIGHT
    offset = tcp.xpos[0] - sim.base_pose[0]
    yield from move(sim, tcp.xpos[0], height, 1.6)
    yield from wait(sim, .3)

    # Состояние двух контуров. База выполняет длинный ход, рука подстраивает
    # высоту и немного уступает вдоль оси подачи при возрастании сопротивления.
    speed = shift = force = 0.
    pushing = False
    last_contact = last_seen = sim.time
    ticks = round(.04 / sim.dt)
    dt = ticks * sim.dt
    for cycle in range(round(20 / dt)):
        if cycle % 3 == 0:
            center = _observe(tcp, observe)
            if center is not None:
                last_seen = sim.time
                gap = center[0] - tcp.xpos[0]
                remaining = TARGET - _distance(center)
                dz = center[2] + CONTACT_HEIGHT - tcp.xpos[2]
                if abs(dz) > .015 or abs(center[1] - LANE) > .02:
                    raise _StopPush("Контейнер вне рабочей зоны")
                correction = .6 * dz / (3 * dt)
                if pushing and gap > .058:
                    raise _StopPush("Схват потерял контакт с контейнером")
                if pushing and remaining < .002:
                    return
            elif cycle == 0 or sim.time - last_seen > .35:
                raise _StopPush("Потеряна метка контейнера")

        if force > .04 and gap < .055:
            pushing = True
            last_contact = sim.time
        if not pushing:
            if cycle * dt > 4:
                raise _StopPush("Не удалось установить контакт")
            requested = .024
        else:
            if sim.time - last_contact > .45:
                raise _StopPush("Исчезло усилие на запястье")
            error = FEED_FORCE - force
            # Более тяжёлый груз замедляет базу. У цели тормозим по камере.
            requested = min(np.clip(.10 + .15 * error, .04, .115), 2.5 * remaining)
            # Упругая податливость кисти вдоль X, ограничение 8 мм.
            shift = np.clip(shift + dt * (.04 * error - 3 * shift), -.008, .008)

        speed += np.clip(requested - speed, -.32 * dt, .20 * dt)
        height += dt * (correction + (speed * np.tan(NOMINAL.slope) if pushing else 0))
        goal = [sim.base_pose[0] + offset + shift, LANE, height]
        q0 = sim.arm_target
        q1, ok = sim.solve_ik(goal, top_down(np.pi / 2), q0)
        if not ok:
            raise _StopPush("Положение кисти недостижимо")
        sim.set_cmd_vel(speed, 0, 0)
        for k in range(1, ticks + 1):
            sim.set_arm_target(q0 + (q1 - q0) * (k / ticks))
            sim.step()
            yield
            wrench = wrist_wrench(sim) - tool_weight(sim)
            if np.linalg.norm(wrench[:3]) > 6 or np.linalg.norm(wrench[3:]) > .6:
                raise _StopPush("Перегрузка запястья")
            fx = tcp.xmat.reshape(3, 3)[0] @ wrench[:3]
            force += sim.dt / (.07 + sim.dt) * (fx - force)
    raise _StopPush("Истекло время подачи")


def _contact_force(sim, pads, container):
    """Результирующая сила пальцев на контейнер по контактам MuJoCo, Н."""
    resultant = np.zeros(3)
    wrench = np.empty(6)
    for i, (a, b) in enumerate(sim.data.contact.geom):
        if a in pads and sim.model.geom_bodyid[b] == container:
            sign = 1
        elif b in pads and sim.model.geom_bodyid[a] == container:
            sign = -1
        else:
            continue
        mujoco.mj_contactForce(sim.model, sim.data, i, wrench)
        frame = sim.data.contact[i].frame.reshape(3, 3)
        resultant += sign * (frame.T @ wrench[:3])
    return float(np.linalg.norm(resultant))


def run(sim, observe):
    """Выполнить операцию и независимо проверить результат по данным стенда."""
    container = sim.model.body("container").id
    pads = {sim.model.geom(f"robot/{side}_pad{i}").id
            for side in ("left", "right") for i in (1, 2)}
    peak = 0.
    try:
        for _ in _feed(sim, observe):
            peak = max(peak, _contact_force(sim, pads, container))
            yield
    except _StopPush as failure:
        return {"success": False, "reason": str(failure), "peak_contact_force_n": peak}
    finally:
        sim.set_cmd_vel(0, 0, 0)

    # Команда удержания фиксирована. Истина симулятора только для оценки.
    ramp = sim.data.body("ramp")
    along = ramp.xmat.reshape(3, 3)[:, 0]
    hold_error = 0.
    for _ in wait(sim, HOLD_TIME):
        position = (sim.body_pos("container") - ramp.xpos) @ along
        error = abs(TARGET - position)
        hold_error = max(hold_error, error)
        peak = max(peak, _contact_force(sim, pads, container))
        yield
    ok = hold_error <= TOLERANCE and peak > 0
    return {
        "success": bool(ok),
        "reason": "Контейнер удержан на цели" if ok else "Не удалось удержать груз на цели",
        "hold_s": HOLD_TIME,
        "error_mm": float(1000 * error),
        "max_hold_error_mm": float(1000 * hold_error),
        "peak_contact_force_n": peak,
    }
