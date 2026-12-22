"""Compare wrist estimates to simulation truth over a complete demo"""

import argparse

import numpy as np

from sortbot_sim.camera import SimCamera
from sortbot_sim.scenarios import SCENARIOS, create_sim
from sortbot_sim.sensors import tcp_from_camera, tool_weight, wrist_wrench


def validate(scenario, period):
    sim = create_sim(scenario)
    camera = SimCamera(sim)
    try:
        transform = tcp_from_camera(sim, camera)
        interval = max(1, round(period / sim.dt))
        errors = []
        frames = 0
        for step, _ in enumerate(scenario.demo(sim), start=1):
            if step % interval:
                continue
            frames += 1
            estimate = scenario.estimate(camera.capture(), transform)
            if estimate is None:
                continue

            # Ground truth is used only after image processing
            tcp = sim.data.site("robot/pinch_site")
            offset = sim.body_pos(scenario.target) - tcp.xpos
            reference = tcp.xmat.reshape(3, 3).T @ offset
            errors.append(1000 * np.linalg.norm(estimate - reference))

        if not errors:
            raise RuntimeError(f"No valid measurements for {scenario.title}")
        load = wrist_wrench(sim) - tool_weight(sim)
        print(f"{scenario.title}: {len(errors)}/{frames} frames")
        print(f"Mean error {np.mean(errors):.3f} mm, max {max(errors):.3f} mm")
        print(f"Final force [N] {load[:3].round(4)}, torque [Nm] {load[3:].round(5)}")
    finally:
        camera.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=[*SCENARIOS, "all"], default="all", nargs="?")
    parser.add_argument("--period", type=float, default=.2, help="Seconds between frames")
    args = parser.parse_args()
    if args.period <= 0:
        parser.error("Period must be positive")
    names = SCENARIOS if args.scenario == "all" else [args.scenario]
    for name in names:
        validate(SCENARIOS[name](), args.period)


if __name__ == "__main__":
    main()
