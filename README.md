@'
# EmbodiedSRE

**Real-Time Edge Telemetry, Physics Chaos Injection & Local GraphRAG Root-Cause Engine for Autonomous Robotics**

EmbodiedSRE treats a simulated robotic system (a MuJoCo 2 link manipulator manipulator) as an observable, fault-tolerant production fleet. It bridges **Site Reliability Engineering (SRE) & Observability** with **Robotics & AI Infrastructure** by instrumenting physics control loops with OpenTelemetry, injecting deterministic hardware/sensor chaos faults, and diagnosing root causes automatically using a local causal knowledge graph and Ollama LLM agent.

---

## 🎯 Project Goals

* **Treat Robotics Like Production Infrastructure:** Capture structured per-tick telemetry (`step_latency_ms`, joint states, tracking error, actuator torque, and active fault flags) instead of relying on ad-hoc console logs.
* **Deterministic Chaos Engineering for Physical Systems:** Inject reproducible failures—actuator torque clipping, encoder noise, latency jitter, and friction spikes—mid-trajectory to test control-loop resilience.
* **Automated Root-Cause Analysis (RCA):** Link robot topology (`Joints → Actuators → Control Loops`) to OpenTelemetry symptoms and remediation runbooks using a local GraphRAG agent, separating root causes from downstream symptoms.
* **Zero-Cloud Local First:** Designed to run end-to-end on consumer hardware without cloud GPU costs, while keeping OTLP/Docker-ready interfaces for production portability.

---

## 🏗️ Architecture & Modular Mini-Projects

The repository is organized into 5 standalone, sequential mini-projects:

| Phase | Module | Description | Core Stack | Status |
| :--- | :--- | :--- | :--- | :--- |
| **1** | `src/embodied_sre/sim/` | Headless MuJoCo two-link arm simulation with PD control law (`tau = Kp * e - Kd * qdot`), sinusoidal trajectory tracking, and pluggable `chaos_hook`. | `mujoco`, `numpy`, `pydantic` | ✅ Ready |
| **2** | `src/embodied_sre/telemetry/` | Structured `TelemetryFrame` schema (JSONL sink) + OpenTelemetry spans, histograms, and latency profilers for control ticks and policy inference. | `opentelemetry-api`, `opentelemetry-sdk` | 🚧 Next |
| **3** | `src/embodied_sre/chaos/` | Configurable fault injectors driven by `configs/chaos_scenarios.yaml` (torque saturation, encoder noise, step-latency jitter). | `pyyaml`, `numpy` | ⏳ Planned |
| **4** | `src/embodied_sre/graph/` | Causal dependency graph mapping **Robot Topology → Control Loops → OTel Symptoms → Remediation Runbooks**. | `networkx`, `configs/robot_topology.yaml` | ⏳ Planned |
| **5** | `src/embodied_sre/agent/` | Autonomous RCA agent that queries the causal graph when alerts fire and generates structured Markdown incident reports. | Local **Ollama** (`llama3.1:8b` / `qwen2.5-coder:1.5b-base`) | ⏳ Planned |

---

## 📂 Repository Layout

```text
embodied-sre/
├── pyproject.toml                  # Project metadata & dependencies (managed via uv)
├── README.md                       # Project documentation
├── .gitignore
├── configs/
│   ├── robot_topology.yaml         # MJCF joint, actuator, and torque-limit metadata
│   └── chaos_scenarios.yaml        # Fault injection schedules & parameters
├── src/
│   └── embodied_sre/
│       ├── __init__.py
│       ├── sim/                    # Mini-Project 1: MuJoCo runner & PD control loop
│       │   └── runner.py
│       ├── telemetry/              # Mini-Project 2: TelemetryFrame schema & OTel harness
│       │   └── schema.py
│       ├── chaos/                  # Mini-Project 3: Physics & sensor fault injectors
│       ├── graph/                  # Mini-Project 4: Causal topology & runbook GraphRAG
│       └── agent/                  # Mini-Project 5: Local LLM RCA report generator
├── artifacts/
│   ├── telemetry/                  # Generated *.jsonl / *.parquet simulation logs (gitignored)
│   └── rca_reports/                # Generated *.md incident reports (gitignored)
├── benchmarks/                     # Latency, detection MTTD & RCA accuracy benchmarks
└── tests/                          # Deterministic fault-to-diagnosis pytest suite