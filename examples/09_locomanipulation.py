"""Play a TidyBot workcell with an optional wrist camera overlay"""

import argparse

from sortbot_sim.scenarios import SCENARIOS, create_sim
from sortbot_sim.window import Window


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=SCENARIOS)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()

    scenario = SCENARIOS[args.scenario]()
    sim = create_sim(scenario)
    window = Window(sim, headless=args.headless)
    try:
        window.show_camera(max_depth=.6)
        for _ in scenario.demo(sim):
            window.on_step()
        print(f"{scenario.title}: {sim.time:.2f} s")
        window.hold_open()
    finally:
        window.close()


if __name__ == "__main__":
    main()
