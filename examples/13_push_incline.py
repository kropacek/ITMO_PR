"""Подача поддона вверх по рампе с ограничением времени рабочего хода."""
import argparse
from pathlib import Path

import numpy as np

from sortbot_sim import SortingSim
from sortbot_sim.window import Window
from sortbot_motion import Skills, tilted_down

SCENE = Path(__file__).resolve().parents[1] / "scenes" / "incline.xml"
MODES = ("sync", "base-first", "arm-first")
SIDE_SEED = np.array([0.48, 1.24, 2.76, -1.53, -1.11, -1.4, 4.21])
# Условия опыта для рабочего хода, а не паспортные ограничения TidyBot.
BASE_LIMIT = 0.16  # м/с
ARM_LIMIT = 0.06   # м/с, скорость точки pinch_site относительно базы
DEADLINE = 8.0
STROKE = 1.0
TOLERANCE = 0.01


def profile(t, duration):
    """Доля пути при трапецеидальной скорости с разгоном и торможением по 1 с."""
    t = min(max(t, 0), duration)
    if t < 1:
        return 0.5 * t**2 / (duration - 1)
    if t > duration - 1:
        return 1 - 0.5 * (duration - t)**2 / (duration - 1)
    return (t - 0.5) / (duration - 1)


def run(sim, mode, on_step=None):
    skills = Skills(sim, on_step=on_step)
    skills.config.position_tolerance = 0.0005
    ramp = sim.data.body("ramp")
    rotation = ramp.xmat.reshape(3, 3).copy()
    tangent = rotation[:, 1]
    normal = rotation[:, 2]
    dy, dz = STROKE * tangent[1:]
    angle = np.arctan2(dz, dy)
    orientation = tilted_down(np.pi / 2 + angle, np.pi / 2)
    # Кисть параллельна рампе, накладки касаются задней стенки между упорами.
    start = ramp.xpos - 0.027 * tangent + 0.08 * normal
    base_y = start[1] - 0.16
    if not skills.drive_to(0.43, base_y - 0.15, 0):
        raise RuntimeError("Не удалось подъехать к рампе")
    skills.move_tool(start + [0, -0.15, 0.19], orientation, q_init=SIDE_SEED)
    skills.move_tool(start - [0, 0.15, 0], orientation)
    skills.config.max_speed = 0.09
    if not skills.drive_to(0.43, base_y, 0):
        raise RuntimeError("Не удалось подвести пальцы")

    # При совместной подаче синхронизируем длительность хода базы и руки.
    base_time, arm_time = 7.6, 6.0
    base_delay = arm_time + 0.3 if mode == "arm-first" else 0
    arm_delay = base_time + 0.3 if mode == "base-first" else 0
    if mode == "sync":
        arm_time = base_time
    ticks = round(0.02 / sim.dt)
    period = ticks * sim.dt
    base0 = sim.base_pose[:2]
    tip0 = sim.data.site_xpos[sim.pinch_site].copy()
    tray0 = sim.body_pos("tray")
    q = sim.arm_target
    previous = 0.0
    max_base = max_arm = 0.0
    lost = 0.0
    reason = ""
    begin = sim.time
    face = sim.model.geom("push_face").id
    pads = {sim.model.geom(f"robot/{side}_pad{i}").id for side in ("left", "right") for i in (1, 2)}
    print(f"{mode}: подача по рампе {np.degrees(angle):.0f}°", flush=True)
    for i in range(1, round(DEADLINE / period) + 1):
        t = i * period
        base = profile(t - base_delay, base_time)
        arm = profile(t - arm_delay, arm_time)
        # Когда работает только база, углы руки не корректируем.
        goal = q
        if arm_delay < t <= arm_delay + arm_time:
            target = start + [0, 0, dz * arm]
            target[:2] += sim.base_pose[:2] - base0
            goal, ok = sim.solve_ik(target, orientation, q)
            if not ok:
                raise RuntimeError("Кисть вышла из рабочей области")
        sim.set_cmd_vel(0, dy * (base - previous) / period, 0)
        for k in range(1, ticks + 1):
            sim.set_arm_target(q + (goal - q) * (k / ticks))
            old_base = sim.base_pose[:2]
            old_tip = sim.data.site_xpos[sim.pinch_site].copy()
            skills.tick()
            delta = sim.base_pose[:2] - old_base
            tip = sim.data.site_xpos[sim.pinch_site]
            max_base = max(max_base, np.linalg.norm(delta) / sim.dt)
            max_arm = max(max_arm, np.linalg.norm(tip - old_tip - [*delta, 0]) / sim.dt)
            contact = any(face in pair and pads.intersection(pair) for pair in sim.data.contact.geom)
            lost = 0 if contact else lost + sim.dt
        previous, q = base, goal
        if lost >= 0.10:
            reason = "потерян контакт с поддоном"
            break
        if abs((tip - tip0) @ normal) > 0.04:
            reason = "кисть вышла из рабочей полосы ±40 мм на борту"
            break
    sim.set_cmd_vel(0, 0, 0)
    elapsed = sim.time - begin
    travel = (sim.body_pos("tray") - tray0) @ tangent
    error = np.linalg.norm(sim.data.site_xpos[sim.pinch_site] - tip0 - STROKE * tangent)
    if not reason and (max_base > BASE_LIMIT or max_arm > ARM_LIMIT):
        reason = "превышение скорости"
    if not reason and (error > TOLERANCE or abs(travel - STROKE) > TOLERANCE):
        reason = "истекло время подачи"
    skills.wait(2)
    hold = (sim.body_pos("tray") - tray0) @ tangent
    if not reason and abs(hold - STROKE) > TOLERANCE:
        reason = "не удалось удержать поддон"
    print(f"Ход {elapsed:.2f} с, путь поддона {travel:.3f} м, после выдержки {hold:.3f} м")
    print(f"Пиковая скорость базы {max_base:.3f} м/с, кисти относительно базы {max_arm:.3f} м/с")
    print(reason or "Цель достигнута, поддон удерживается")
    return not reason


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--mode", choices=(*MODES, "compare"), default="sync")
    args = parser.parse_args()
    sim = SortingSim(SCENE)
    window = Window(sim, args.headless)
    try:
        for mode in (MODES if args.mode == "compare" else [args.mode]):
            sim.reset()
            window.next_sync_time = 0
            ok = run(sim, mode, window.on_step)
            if mode == "sync" and not ok:
                raise RuntimeError("Совместная подача не удалась")
        window.hold_open()
    finally:
        window.close()


if __name__ == "__main__":
    main()
