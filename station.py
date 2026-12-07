"""Two-station MuJoCo task; no robot communication or hardware imports."""

import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

SIM = Path(os.environ["GO2_SIM"]).resolve()
sys.path.insert(0, str(SIM))
from sim.native.controller import Go2Controller

COLORS = ("red", "blue")
MAX_SPEED = np.array([0.22, 0.45])
STEP = 0.1


class Station:
    def __init__(self):
        source = SIM / "assets/robots/go2/go2.xml"
        xml = ET.parse(source)
        xml.find("compiler").set("meshdir", str(source.parent / "assets"))
        world = xml.find("worldbody")
        ET.SubElement(world, "light", pos="1 0 3", directional="true", dir="0 0 -1")
        ET.SubElement(
            world,
            "geom",
            name="floor",
            type="plane",
            size="5 5 .1",
            rgba=".63 .62 .60 1",
            group="1",
        )
        for name, rgba in zip(COLORS, [".9 .04 .04 1", ".03 .08 .9 1"]):
            panel = ET.SubElement(world, "body", name=name, mocap="true", pos="2 0 .26")
            ET.SubElement(
                panel,
                "geom",
                name=name,
                type="box",
                size=".05 .17 .26",
                pos="0 0 0",
                rgba=rgba,
                group="3",
            )
        self.model = mujoco.MjModel.from_xml_string(
            ET.tostring(xml.getroot(), encoding="unicode")
        )
        self.data = mujoco.MjData(self.model)
        self.control = Go2Controller(
            self.model, self.data, clock=lambda: self.data.time
        )
        self.renderer = None
        self.ids = [self.model.geom(c).id for c in COLORS]

    def reset(self, seed, color, *, recovery=False, near_goal=False, stop_practice=False):
        rng = np.random.default_rng(seed)
        positions = np.column_stack(
            [
                rng.uniform(1.55, 1.95, 2),
                [rng.uniform(0.40, 0.58), -rng.uniform(0.40, 0.58)],
            ]
        )
        if rng.random() < 0.5:
            positions = positions[::-1]

        self.goal = positions[COLORS.index(color)] - [0.70, 0.0]
        self.color = color
        self.data.time = 0.0
        self.control.reset()
        if stop_practice:
            self.data.qpos[:2] = self.goal + [rng.uniform(-0.13, -0.08), rng.uniform(-0.04, 0.04)]
        elif near_goal:
            self.data.qpos[:2] = self.goal + [rng.uniform(-0.34, -0.18),
                                             rng.uniform(-0.12, 0.12)]
        elif recovery:
            self.data.qpos[:2] += [rng.uniform(0.0, 0.22), rng.uniform(-0.18, 0.18)]
            yaw = rng.uniform(-0.45, 0.45)
            self.data.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        for i, name in enumerate(COLORS):
            self.data.mocap_pos[self.model.body(name).mocapid[0], :2] = positions[i]
        mujoco.mj_forward(self.model, self.data)
        self.action = np.zeros(2)
        self.ticks = self.hold = 0
        for _ in range(round(0.6 / self.model.opt.timestep)):
            self.control.step()
            mujoco.mj_step(self.model, self.data)
        return self.observe()

    def observe(self):
        base = self.data.body("base_link")
        yaw = np.arctan2(base.xmat[3], base.xmat[0])
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, s], [-s, c]])
        self.relative = rotation @ (self.goal - base.xpos[:2])
        spatial = np.zeros(6)
        mujoco.mj_objectVelocity(
            self.model,
            self.data,
            mujoco.mjtObj.mjOBJ_BODY,
            self.control.base,
            spatial,
            0,
        )
        self.velocity = np.r_[rotation @ spatial[3:5], spatial[2]]
        origin = self.data.site("mid360_lidar_site").xpos.copy()
        sectors = np.arange(36) * np.deg2rad(10) + yaw
        group = np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8)
        ranges = []
        for angle in sectors:
            direction = np.array([np.cos(angle), np.sin(angle), 0.0])
            distance = mujoco.mj_ray(
                self.model,
                self.data,
                origin,
                direction,
                group,
                True,
                -1,
                np.zeros(1, np.int32),
            )
            ranges.append(4.0 if distance < 0 else min(4.0, distance))
        return np.r_[
            np.array(ranges) / 4.0, self.relative / 4.0, self.velocity, self.action
        ].astype(np.float32)

    def expert(self):
        dist = np.linalg.norm(self.relative)
        yaw = np.arctan2(self.relative[1], self.relative[0])
        if dist <= 0.16:
            return np.zeros(2, np.float32)
        return np.clip(
            [min(1.0, 3 * dist) * max(0.0, 1 - abs(yaw)), 2.5 * yaw], [0, -1], [1, 1]
        )

    def step(self, action, *, shape_stop=False):
        action = np.asarray(action)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError("Expected two finite commands")
        prev = np.linalg.norm(self.relative)
        self.action = np.clip(action, [0, -1], [1, 1])
        vx, wz = self.action * MAX_SPEED
        assert self.control.command(dict(type="cmd_vel", linearX=vx, angularZ=wz))
        hit = False
        for _ in range(round(STEP / self.model.opt.timestep)):
            self.control.step()
            mujoco.mj_step(self.model, self.data)
            for contact in self.data.contact:
                if any(g in self.ids for g in contact.geom):
                    hit = True
        obs = self.observe()
        dist = np.linalg.norm(self.relative)
        previous_hold = self.hold
        self.hold = (
            self.hold + 1
            if dist <= 0.16 and np.linalg.norm(self.velocity[:2]) < 0.07 and vx < 0.01
            else 0
        )
        self.ticks += 1
        reason = (
            "collision"
            if hit
            else "fall"
            if self.data.body("base_link").xmat[8] < 0.65
            else "arrival"
            if self.hold >= 3
            else "timeout"
            if self.ticks >= 200
            else ""
        )
        reward = (
            5 * (prev - dist)
            - 0.005
            + (
                2
                if reason == "arrival"
                else -2
                if reason in ("collision", "fall")
                else 0
            )
        )
        if shape_stop:
            # Give a graded slowing signal before the strict arrival gate.
            proximity = max(0.0, 1.0 - dist / 0.24)
            reward -= 0.05 * proximity * self.action[0]
            reward += 0.1 * (self.hold - previous_hold)
        return obs, np.float32(reward), reason

    def rgb(self):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=96, width=160)
        opt = mujoco.MjvOption()
        opt.geomgroup[3] = 1
        self.renderer.update_scene(
            self.data, camera="front_rgbd_camera", scene_option=opt
        )
        return self.renderer.render().copy()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
