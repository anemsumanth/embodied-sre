from __future__ import annotations

from pydantic import BaseModel, Field


class TelemetryFrame(BaseModel):
    step: int = Field(..., ge=0, description="Monotonic control-loop tick index")
    sim_time_s: float = Field(..., ge=0.0, description="Simulated MuJoCo clock time in seconds")
    step_latency_ms: float = Field(..., ge=0.0, description="Wall-clock execution time for this tick (ms)")
    qpos: list[float] = Field(..., description="Measured joint positions in radians")
    qvel: list[float] = Field(..., description="Measured joint angular velocities in rad/s")
    target_qpos: list[float] = Field(..., description="Desired reference joint positions in radians")
    ctrl_error: list[float] = Field(..., description="Tracking error (target_qpos - qpos) in radians")
    torque_nm: list[float] = Field(..., description="Applied actuator torque after motor clipping (Nm)")
    fault_active: str | None = Field(default=None, description="Ground-truth chaos fault label, if active")
