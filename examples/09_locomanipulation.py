"""Локоманипуляция с коррекцией по датчикам запястья в MuJoCo."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

from sortbot_sim.scenarios import SCENARIOS, create_sim, extract_control, push_control, tray_control
from sortbot_sim.scenarios.control import execute, prepare
from sortbot_sim.scenarios.trace import Trace
from sortbot_sim.window import Window

CONTROLLERS = {"push": push_control, "extract": extract_control, "tray": tray_control}


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=CONTROLLERS)
    parser.add_argument("--headless", action="store_true", help="выполнить один опыт без окна")
    parser.add_argument("--demo", action="store_true", help="исходная демонстрация по заданной траектории")
    parser.add_argument("--perturbed", action="store_true", help="изменить физические условия сцены")
    parser.add_argument("--seed", type=int, default=0, help="начальное значение генератора шума RGB")
    parser.add_argument("--json", action="store_true", help="вывести результат в формате JSON")
    parser.add_argument("--trace", type=Path, help="записать измерения каждого шага физики в CSV")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed должен быть неотрицательным")
    if args.demo and (args.perturbed or args.seed):
        parser.error("--perturbed и --seed относятся к опыту с обратной связью")
    return args


def main():
    args = options()
    controller = CONTROLLERS[args.scenario]
    if args.demo:
        scenario = SCENARIOS[args.scenario]()
        sim = create_sim(scenario)
    else:
        scenario, sim = prepare(controller, perturbed=args.perturbed)

    with ExitStack() as stack:
        trace = None
        if args.trace:
            args.trace.parent.mkdir(parents=True, exist_ok=True)
            stream = stack.enter_context(args.trace.open("w", newline="", encoding="utf-8"))
            trace = Trace(stream, sim, scenario)
        window = Window(sim, headless=args.headless)
        stack.callback(window.close)
        if args.scenario == "extract" and not args.demo:
            window.follow_base()
        window.show_camera(max_depth=.6)

        def on_step():
            if trace:
                trace.record()
            window.on_step()

        if args.demo:
            for _ in scenario.demo(sim):
                on_step()
            result = {"mode": "demo", "time_s": sim.time, "reason": "Демонстрация завершена"}
        else:
            result = execute(controller, scenario, sim, seed=args.seed, on_step=on_step)
            result.update(mode="feedback", perturbed=args.perturbed, seed=args.seed)
        if trace:
            stream.flush()
        if args.json:
            print(json.dumps({"scenario": args.scenario, **result}, ensure_ascii=False, allow_nan=False))
        else:
            print(f"{result['reason']}. Модельное время {sim.time:.2f} с.")
            if not args.demo:
                print(f"Цель видна на {result['valid_frames']} из {result['frames']} кадров.")
                for key, value in result.items():
                    if key not in {"mode", "perturbed", "seed", "time_s", "frames", "valid_frames",
                                   "success", "reason"}:
                        print(f"{key} = {value:.5g}")
        window.hold_open(paused=not args.demo)
        return 0 if args.demo or result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
