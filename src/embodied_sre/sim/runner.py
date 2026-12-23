# Allows using modern type-hint syntax (like `str | None`) across Python versions.
from __future__ import annotations

# Standard library math functions (sin, cos) for generating smooth joint target waves.
import math
# Standard library timer for measuring high-resolution wall-clock loop latency.
import time
# Object-oriented filesystem path handling (works cleanly on Windows/Linux/macOS).
from pathlib import Path
# Used to define the function signature type for the optional `chaos_hook` callback.
from typing import Callable

# The MuJoCo physics engine Python bindings.
import mujoco
# Numerical array library used for vectorized PD control math and error statistics.
import numpy as np

# Our Pydantic data contract that validates and serializes each simulation tick to JSON.
from embodied_sre.telemetry.schema import TelemetryFrame

# Resolve the absolute path to three_link_arm.xml relative to this script's location.
# parent -> sim/, parent.parent -> embodied_sre/, then assets/mjcf/three_link_arm.xml.
# This ensures the file is found regardless of which directory you run Python from.
DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "assets" / "mjcf" / "three_link_arm.xml"
)

# Type alias for an optional fault-injection function.
# It takes: (step_index, qpos_array, qvel_array, torque_array)
# It returns: (modified_torque_array, fault_name_or_None)
ChaosHook = Callable[[int, np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, str | None]]


def run_simulation(
    # Number of physics ticks to simulate (1000 ticks * 0.002s = 2.0 seconds of sim time).
    steps: int = 1000,
    # Path to the MuJoCo MJCF XML model file.
    model_path: Path = DEFAULT_MODEL_PATH,
    # Destination JSONL file where per-tick telemetry frames will be written.
    output_path: Path = Path("artifacts/telemetry/baseline.jsonl"),
    # Proportional gains (virtual spring stiffness) for [waist, shoulder, elbow].
    kp: tuple[float, float, float] = (50.0, 45.0, 30.0),
    # Derivative gains (virtual damping/shock absorber) for [waist, shoulder, elbow].
    kd: tuple[float, float, float] = (8.0, 7.0, 4.5),
    # Optional callback for injecting faults in Mini-Project 3 (None = clean baseline).
    chaos_hook: ChaosHook | None = None,
) -> tuple[Path, dict[str, object]]:
    # Compile the static robot blueprint (masses, joints, limits, gravity) from the XML.
    model = mujoco.MjModel.from_xml_path(str(model_path))
    # Allocate the mutable runtime physics state (live angles, velocities, torques, clock).
    data = mujoco.MjData(model)

    # Convert gain tuples into float64 NumPy arrays so we can multiply them element-wise.
    kp_arr = np.array(kp, dtype=np.float64)
    kd_arr = np.array(kd, dtype=np.float64)

    # Lists to collect per-tick latency and tracking error for end-of-run summary stats.
    latencies_ms: list[float] = []
    errors: list[np.ndarray] = []

    # Create parent directories (e.g., artifacts/telemetry/) if they don't already exist.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Open the output file for writing UTF-8 text (one JSON object per line).
    with output_path.open("w", encoding="utf-8") as f:
        # Execute the closed-loop control cycle `steps` times.
        for step in range(steps):
            # Start the wall-clock stopwatch for this single control tick.
            t0 = time.perf_counter()

            # Read the current simulated clock time in seconds (advances by 0.002s each step).
            t = data.time
            # Compute the desired (reference) joint angles in radians using smooth sine/cosine waves.
            target = np.array(
                [
                    0.6 * math.sin(1.5 * t),   # joint1_waist (yaw around Z-axis)
                    0.4 * math.sin(2.0 * t),   # joint2_shoulder (pitch around Y-axis)
                    0.35 * math.cos(2.0 * t),  # joint3_elbow (pitch around Y-axis)
                ],
                dtype=np.float64,
            )

            # Copy current joint angles (radians) so later physics updates don't mutate our log.
            qpos = data.qpos.copy()
            # Copy current joint angular velocities (rad/s).
            qvel = data.qvel.copy()
            # Calculate position tracking error: how far each joint is from its target.
            err = target - qpos

            # Compute motor torque using the PD control law: tau = Kp * e - Kd * qdot.
            tau = kp_arr * err - kd_arr * qvel

            # Default fault label is None (healthy baseline tick).
            fault_active = None
            # If a chaos injector is plugged in, let it inspect/corrupt torque and tag the fault.
            if chaos_hook is not None:
                tau, fault_active = chaos_hook(step, qpos, qvel, tau)

            # Send the commanded torques to MuJoCo's virtual motors (auto-clipped to XML ctrlrange).
            data.ctrl[:] = tau
            # Advance the rigid-body physics engine by one timestep (0.002s).
            mujoco.mj_step(model, data)

            # Stop the stopwatch and convert elapsed seconds to milliseconds.
            latency_ms = (time.perf_counter() - t0) * 1000.0
            # Store latency and error for the final summary calculation.
            latencies_ms.append(latency_ms)
            errors.append(err)

            # Build and validate a structured TelemetryFrame for this tick.
            frame = TelemetryFrame(
                step=step,                                     # Tick index (0 to steps-1)
                sim_time_s=round(float(data.time), 6),         # Simulated clock time in seconds
                step_latency_ms=round(latency_ms, 4),          # CPU wall-clock time for this tick
                qpos=qpos.round(5).tolist(),                   # Measured joint angles [w, s, e]
                qvel=qvel.round(5).tolist(),                   # Measured joint velocities [w, s, e]
                target_qpos=target.round(5).tolist(),          # Desired target angles [w, s, e]
                ctrl_error=err.round(5).tolist(),              # Tracking error (target - qpos)
                torque_nm=data.ctrl.copy().round(5).tolist(),  # Actual torque applied after clipping
                fault_active=fault_active,                     # Ground-truth fault label (or None)
            )
            # Serialize the frame to a compact JSON string and write it as one line.
            f.write(frame.model_dump_json() + "\n")

    # Convert collected lists to NumPy arrays for fast aggregate math.
    lat_arr = np.array(latencies_ms, dtype=np.float64)
    err_arr = np.array(errors, dtype=np.float64)
    # Compute Root Mean Square Error (RMSE) per joint across all simulation ticks.
    rmse = np.sqrt(np.mean(err_arr ** 2, axis=0))

    # Package run-level summary metrics into a dictionary.
    summary = {
        "steps": steps,
        "sim_time_s": round(float(data.time), 3),
        "latency_mean_ms": round(float(np.mean(lat_arr)), 4),
        "latency_p99_ms": round(float(np.percentile(lat_arr, 99)), 4),
        "rmse_waist_rad": round(float(rmse[0]), 5),
        "rmse_shoulder_rad": round(float(rmse[1]), 5),
        "rmse_elbow_rad": round(float(rmse[2]), 5),
    }
    # Return both the log file path and the summary dictionary.
    return output_path, summary


# Only execute the simulation automatically when run as a script (`python -m embodied_sre.sim.runner`).
if __name__ == "__main__":
    out, stats = run_simulation()
    print(f"Wrote baseline telemetry to {out}")
    print(
        f"Summary: {stats['steps']} steps ({stats['sim_time_s']}s sim) | "
        f"latency mean={stats['latency_mean_ms']}ms p99={stats['latency_p99_ms']}ms | "
        f"RMSE waist={stats['rmse_waist_rad']}, shoulder={stats['rmse_shoulder_rad']}, "
        f"elbow={stats['rmse_elbow_rad']} rad"
    )