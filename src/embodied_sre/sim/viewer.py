from __future__ import annotations

import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "assets" / "mjcf" / "three_link_arm.xml"
)


def launch_viewer(
    model_path: Path = DEFAULT_MODEL_PATH,
    kp: tuple[float, float, float] = (50.0, 45.0, 30.0),
    kd: tuple[float, float, float] = (8.0, 7.0, 4.5),
) -> None:
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)

    kp_arr = np.array(kp, dtype=np.float64)
    kd_arr = np.array(kd, dtype=np.float64)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.perf_counter()

            t = data.time
            target = np.array(
                [
                    0.6 * math.sin(1.5 * t),   # joint1_waist
                    0.4 * math.sin(2.0 * t),   # joint2_shoulder
                    0.35 * math.cos(2.0 * t),  # joint3_elbow
                ],
                dtype=np.float64,
            )

            err = target - data.qpos
            data.ctrl[:] = kp_arr * err - kd_arr * data.qvel

            mujoco.mj_step(model, data)
            viewer.sync()

            sleep_time = model.opt.timestep - (time.perf_counter() - step_start)
            if sleep_time > 0:
                time.sleep(sleep_time)


if __name__ == "__main__":
    launch_viewer()
