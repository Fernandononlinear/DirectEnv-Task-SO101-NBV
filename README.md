# Next-Best-View Exploration of Plants — Isaac Lab → Real SO-ARM (Sim2Real)

<p align="center">
  <img src="https://img.shields.io/badge/IsaacLab-2.0-blue" alt="IsaacLab 2.0">
  <img src="https://img.shields.io/badge/ROS2-Jazzy-orange" alt="ROS2 Jazzy">
  <img src="https://img.shields.io/badge/Semantic_OcTree-SSMI-green" alt="Semantic OcTree">
  <img src="https://img.shields.io/badge/PTv3-Segmentation-red" alt="Point Transformer v3">
  <img src="https://img.shields.io/badge/skrl-PPO%20%7C%20DDPG%20%7C%20DDQN-purple" alt="skrl">
</p>

> Autonomous **Next-Best-View (NBV)** policy that learns *where to look next* to reconstruct a 3D plant with the fewest views. Trained in **Isaac Lab** with deep RL over a **semantic 3D octree**, and deployed to a **real SO-ARM** robot through ROS 2.

---

## Overview

The agent controls a LiDAR-equipped robotic arm that orbits a corn plant on a discrete cylinder of candidate viewpoints. At each step it observes a **semantic occupancy octree** (built online from segmented LiDAR scans) and chooses the next viewpoint that maximizes surface coverage. The same policy trained in simulation is exported to ONNX and driven on a physical **SO-ARM100** arm via MoveIt 2.

### What makes this project interesting

- **Semantic 3D mapping ported to ROS 2 Jazzy.** The perception backend was migrated from `nvblox` to an **SSMI Semantic OcTree** (C++ ROS 2 nodes), with a custom **`GetRLE` service** that returns per-viewpoint semantic histograms — the observation the RL agent consumes.
- **Multi-runtime architecture.** Isaac Lab (Python 3.11) talks to ROS 2 Jazzy (Python 3.12) and a PTv3 segmentation model (conda, Python 3.8) through subprocess bridges with a binary stdin/stdout protocol — sidestepping ABI conflicts between three incompatible Python runtimes.
- **Three RL algorithms compared** (PPO / DDPG / DDQN) on the same discrete-viewpoint task, with an architectural analysis of why a stochastic policy (PPO) succeeds where deterministic-actor + argmax (DDPG) gets trapped.
- **Sim2Real deployment.** A runtime-light controller (`onnxruntime` only) maps policy decisions to reachable arm configurations and executes them with MoveIt 2 on real hardware.

---

## Architecture

```
                         ┌──────────────────────── Isaac Lab (Python 3.11) ───────────────────────┐
                         │                                                                          │
                         │   SO-ARM + RayCaster LiDAR (70 ch, ±45° V, 0.625° H)                     │
                         │              │                                                           │
                         │              ▼  LiDAR hits                                               │
                         │   ┌──────────────────────┐      stdin/stdout (binary)                   │
                         │   │ semantic_seg_proxy.py │◀───────────────────────────┐                │
                         │   └──────────┬───────────┘                             │                │
                         │              │ PointCloud2 (segmented)         ┌────────┴──────────┐     │
                         │              ▼  /nbv/semantic_pointcloud_i     │  PTv3 (conda 3.8) │     │
                         └──────────────┼──────────────────────────────  └───────────────────┘     │
                                        │  (CycloneDDS)                                             
              ┌─────────────────────────▼───────────────────────────────── ROS 2 Jazzy (Py 3.12) ──┐
              │   semantic_octomap_ros2  ── builds Semantic OcTree per env                           │
              │            │  service /semantic_octomap_i/query_rle                                  │
              │            ▼                                                                          │
              │   ┌──────────────────┐   stdin/stdout (binary)   ┌───────────────────────────────┐  │
              │   │  GetRLE service  │◀──────────────────────────│ getrle_proxy.py (Py 3.12)     │  │
              │   └──────────────────┘                           └──────────────┬────────────────┘  │
              └──────────────────────────────────────────────────────────────── │ ──────────────────┘
                                                                                 ▼  obs (N_cand × 7 + visited)
                                                              ┌──────────────────────────────────┐
                                                              │  RL Agent (skrl: PPO/DDPG/DDQN)   │
                                                              │  action = next viewpoint index    │
                                                              └──────────────────────────────────┘
```

### Pipeline (per step)

1. **RayCaster LiDAR** hits the plant mesh → raw point cloud.
2. **PTv3** segments each point into 6 classes (Soil, Stem, Leaf, Tassel, Corn, Pot) via the conda proxy.
3. **Semantic OcTree** (`semantic_octomap_ros2`) integrates the segmented cloud into a probabilistic 3D map, one independent octree per parallel env.
4. **GetRLE service** ray-casts each of the 432 candidate viewpoints through the octree and returns a semantic run-length histogram.
5. **Observation** = `432 candidates × 7 channels + 432 visited mask` → the agent picks the next viewpoint.
6. **Reward** = Δcoverage vs a ground-truth point cloud (+ milestones, efficiency, revisit penalty).

---

## Repository layout

```
source/NBV_PPO/NBV_PPO/tasks/direct/nbv_ppo/
├── nbv_ppo_env.py          # DirectRLEnv: LiDAR, ROS2 publishers, coverage, rewards
├── nbv_ppo_env_cfg.py      # Cylinder grid, spaces, reward scales (PPO/DDQN cfg)
├── getrle_proxy.py         # Py3.12 bridge → SemanticOcTree GetRLE service
├── semantic_seg_proxy.py   # conda Py3.8 bridge → PTv3 segmentation
├── agents/                 # skrl configs: PPO, DDPG, DDQN
└── configs/                # baseline_v1/v2/v3.yaml — versioned hyperparameters

scripts/
├── skrl/train.py           # training entrypoint
├── train_nbv.sh            # wrapper: ./train_nbv.sh [PPO|DDPG|DDQN]
├── diagnose_max_coverage.py# theoretical max-coverage analysis (no Isaac Sim)
├── generate_gt_cloud.py    # densify the ground-truth cloud
└── deploy/                 # ── Sim2Real deployment ──
    ├── cylinder_grid.py    #   432-viewpoint grid (numpy-only, no Isaac Lab)
    ├── export_policy.py    #   PPO checkpoint → ONNX + scaler
    ├── nbv_controller.py   #   real-robot NBV loop (ONNX → MoveIt2 → SO-ARM100)
    └── launch_real_robot.sh#   orchestrates octree + MoveIt2 + controller
```

> The ROS 2 perception stack (`semantic_octomap_ros2`, `semantic_octomap_interfaces`, `ptv3_segmentation_ros2`) lives in a separate colcon workspace.

---

## Quick start

### Prerequisites

- NVIDIA GPU (12 GB+ VRAM), Isaac Lab 2.0, ROS 2 Jazzy with **CycloneDDS**
- Semantic OcTree workspace built (`semantic_octomap_ros2` + `semantic_octomap_interfaces`)
- conda env `pointcept` with PTv3 for segmentation

### 1. Install the task package

```bash
python -m pip install -e source/NBV_PPO
```

### 2. Launch the Semantic OcTree (one octree per env)

```bash
source /opt/ros/jazzy/setup.bash
source <octree_ws>/install/setup.bash
ros2 launch semantic_octomap_ros2 semantic_mapping.launch.py num_envs:=4 rviz:=false
```

### 3. Train

```bash
./scripts/train_nbv.sh PPO  --headless --enable_cameras   # or DDPG / DDQN
# monitor:  tensorboard --logdir logs/skrl
```

The env auto-spawns `getrle_proxy.py` and `semantic_seg_proxy.py` as subprocesses.

---

## Sim2Real deployment (SO-ARM100)

```bash
# 0. export the trained policy (once, in the Isaac Lab env)
python scripts/deploy/export_policy.py            # → data/deploy/policy.onnx + scaler.npz

# 1. real arm hardware (keep running)
ros2 launch so_arm_100_bringup hardware.launch.py \
    use_fake_hardware:=false serial_port:=/dev/ttyACM0 servo_speed:=300 rviz:=false

# 2. NBV controller (ONNX policy → MoveIt2 → arm)
python3 scripts/deploy/nbv_controller.py --plant_pos 0.5 0.0 0.0 --max_steps 25 --scan_wait 2.0
```

The controller maps each policy viewpoint to the **nearest reachable joint configuration** (FK grid) and executes a joint-space goal — robust to the arm's limited workspace. Runtime needs only `onnxruntime` (no torch/Isaac).

---

## Coverage metric & algorithm comparison

Coverage is measured against a ground-truth point cloud: a GT point is *covered* if any LiDAR hit lands within `δ = 0.02 m`. An episode succeeds at ≥ 97 % coverage.

| Algorithm | Type | Best coverage (sim) | Notes |
|---|---|---|---|
| **PPO** | on-policy, stochastic | **~98 %** | Stochastic policy naturally explores all viewpoints |
| DDQN | off-policy, value-based | ~75 % | Correct for discrete actions; converges to a local optimum |
| DDPG | off-policy, deterministic | ~80 % (unstable) | Continuous actor + `argmax` is architecturally mismatched (non-differentiable selection) |

The DDPG failure mode is analyzed in detail: the critic learns `Q(s, a_continuous)` while the reward depends only on `argmax(a)`, so the policy gradient never sees how to change the winning index.

---

## Key engineering problems solved

| Problem | Solution |
|---|---|
| Isaac (Py3.11) ↔ ROS2 Jazzy (Py3.12) ABI conflict | Subprocess bridges with binary stdin/stdout protocol (`getrle_proxy.py`) |
| FastDDS corrupts `geometry_msgs/Point[]` on Jazzy | Force `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp` |
| `argmax` over policy output breaks DDPG learning | Documented; PPO/DDQN used instead |
| CUDA OOM when obs grew to 3456 | Replay buffer reduced 50k → 15k |
| Sim cylinder (R=2 m) vs real arm reach (R≈0.45 m) | Nearest-reachable-config mapper; wide-FOV LiDAR tolerates the gap |

---

## License

BSD-3-Clause

## References

- [Isaac Lab](https://isaac-sim.github.io/IsaacLab/main/) · [skrl](https://skrl.readthedocs.io/)
- [Point Transformer V3](https://arxiv.org/abs/2312.10035)
- [SSMI — Semantic OcTree Mapping](https://github.com/UTS-CAS/ssmi) (semantic octomap basis)
- Seyond Hummingbird D1-R LiDAR (real-robot sensor)
