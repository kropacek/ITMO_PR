"""Независимая запись координат стенда и измерений запястья для анализа опыта."""

import csv

from sortbot_sim.sensors import tool_weight, wrist_wrench


class Trace:
    """Записывает один отсчёт на шаг физики, не передавая его в регулятор."""

    def __init__(self, stream, sim, scenario):
        self.sim = sim
        self.base = sim.data.body("robot/base_link")
        self.target = sim.data.body(scenario.target)
        reference = {"container": "ramp", "part": "socket", "ball": "robot/tray"}
        self.reference = sim.data.body(reference[scenario.target])
        self.tcp = sim.data.site("robot/pinch_site")
        self.writer = csv.writer(stream)
        self.writer.writerow([
            "time_s", "base_x_m", "base_y_m", "tcp_x_m", "tcp_y_m", "tcp_z_m",
            "object_x_m", "object_y_m", "object_z_m",
            "relative_x_m", "relative_y_m", "relative_z_m",
            "fx_N", "fy_N", "fz_N", "tx_Nm", "ty_Nm", "tz_Nm",
        ])

    def record(self):
        ref = self.reference
        relative = ref.xmat.reshape(3, 3).T @ (self.target.xpos - ref.xpos)
        load = wrist_wrench(self.sim) - tool_weight(self.sim)
        # После mj_step позы тел, контакты и датчики относятся к началу шага,
        # а время и обобщённые координаты уже продвинуты на dt.
        self.writer.writerow([
            round(self.sim.time - self.sim.dt, 9), *self.base.xpos[:2], *self.tcp.xpos,
            *self.target.xpos, *relative, *load,
        ])
