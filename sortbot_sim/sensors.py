"""Wrist measurements in the TidyBot pinch frame"""

import numpy as np


def wrist_wrench(sim):
    """Return parent-on-tool force and torque at the pinch site"""
    return np.concatenate([
        sim.data.sensor("robot/wrist_force").data,
        sim.data.sensor("robot/wrist_torque").data
    ])


def tool_weight(sim):
    """Static support wrench for the wrist, fingers and attached fixtures"""
    data, model = sim.data, sim.model
    link = model.site_bodyid[sim.pinch_site]
    rotation = data.site_xmat[sim.pinch_site].reshape(3, 3)
    force = -model.body_subtreemass[link] * model.opt.gravity
    lever = data.subtree_com[link] - data.site_xpos[sim.pinch_site]
    return np.r_[rotation.T @ force, rotation.T @ np.cross(lever, force)]


def tcp_from_camera(sim, camera):
    """Calibrate the rigid camera mount relative to the pinch site"""
    pose = np.eye(4)
    pose[:3, :3] = sim.data.site_xmat[sim.pinch_site].reshape(3, 3)
    pose[:3, 3] = sim.data.site_xpos[sim.pinch_site]
    return np.linalg.solve(pose, camera.pose())
