"""Запуск сценариев с обратной связью. Вариант среды выбирается до пуска регулятора."""

from contextlib import closing

from sortbot_sim.camera import SimCamera
from sortbot_sim.sensors import tcp_from_camera
from . import create_sim


def prepare(controller, perturbed=False):
    """Физическую сцену и привод конвейера настраивает экспериментатор."""
    scenario = controller.create_scenario(perturbed=perturbed)
    sim = create_sim(scenario)
    if hasattr(controller, "setup"):
        controller.setup(sim, perturbed=perturbed)
    return scenario, sim


def finish(steps, on_step=None):
    """Обработать каждый шаг физики и вернуть итог генератора, в том числе при отказе."""
    with closing(steps):
        while True:
            try:
                next(steps)
            except StopIteration as done:
                return done.value
            if on_step is not None:
                on_step()


def execute(controller, scenario, sim, *, seed=0, on_step=None):
    """Возвращает результат контроллера и число измерений с запястья за один опыт."""
    frames = valid = 0
    with closing(SimCamera(sim, seed=seed)) as camera:
        transform = tcp_from_camera(sim, camera)

        def observe():
            nonlocal frames, valid
            frames += 1
            position = scenario.estimate(camera.capture(with_depth=False), transform)
            if position is not None:
                valid += 1
            return position

        result = finish(controller.run(sim, observe), on_step)
    return {**result, "time_s": round(sim.time, 9), "frames": frames, "valid_frames": valid}
