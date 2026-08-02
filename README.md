# Next-Best-View Exploration of Plants — Isaac Lab → Real SO-ARM (Sim2Real)

<p align="center">
  <img src="https://img.shields.io/badge/IsaacLab-2.0-blue" alt="IsaacLab 2.0">
  <img src="https://img.shields.io/badge/ROS2-Jazzy-orange" alt="ROS2 Jazzy">
  <img src="https://img.shields.io/badge/Semantic_OcTree-SSMI-green" alt="Semantic OcTree">
  <img src="https://img.shields.io/badge/PTv3-Segmentation-red" alt="Point Transformer v3">
  <img src="https://img.shields.io/badge/skrl-PPO%20%7C%20DDPG%20%7C%20DDQN-purple" alt="skrl">
  <img src="https://img.shields.io/badge/license-BSD--3--Clause-lightgrey" alt="BSD-3-Clause">
</p>

> Autonomous **Next-Best-View (NBV)** policy that learns *where to look next* to reconstruct a 3D plant with the fewest views. Trained in **Isaac Lab** with deep RL over a **semantic 3D octree**, and deployed to a **physical SO-ARM100** through ROS 2.

<p align="center">
  <img src="docs/images/hardware-montaje-experimento.jpg" width="85%" alt="Real experimental setup: SO-ARM100 with a Seyond D1-R LiDAR on the end effector, scanning a plant">
  <br>
  <em>Real setup: SO-ARM100 with the Seyond Hummingbird D1-R LiDAR mounted on the end effector, scanning a plant. The same policy trained in simulation drives this arm.</em>
</p>

This repository contains **everything needed to reproduce both the simulation and the real-robot experiments**: the Isaac Lab task, the ROS 2 perception stack (as a submodule), the trained policies (ONNX), the ground-truth clouds, the evaluation scripts and the launchers. See [Reproducing the experiments](#reproducing-the-experiments).

---

## Table of contents

- [Overview](#overview)
- [Method](#method)
- [Architecture](#architecture)
- [Results](#results)
- [Repository layout](#repository-layout)
- [Reproducing the experiments](#reproducing-the-experiments)
  - [0. Prerequisites](#0-prerequisites)
  - [1. Clone and install](#1-clone-and-install)
  - [2. Assets not in the repo](#2-assets-not-in-the-repo)
  - [3. Simulation: training](#3-simulation-training)
  - [4. Simulation: evaluation](#4-simulation-evaluation)
  - [5. Real robot: deployment](#5-real-robot-deployment)
- [Configuration reference](#configuration-reference)
- [Key engineering problems solved](#key-engineering-problems-solved)
- [Citation](#citation)
- [License and credits](#license-and-credits)

---

## Overview

The agent controls a LiDAR-equipped robotic arm that orbits a plant on a discrete cylinder of candidate viewpoints. At each step it observes a **semantic occupancy octree** (built online from segmented LiDAR scans) and chooses the next viewpoint that maximizes surface coverage. The policy trained in simulation is exported to ONNX and executed on a physical **SO-ARM100** arm via MoveIt 2.

### What makes this project interesting

- **Semantic 3D mapping ported to ROS 2 Jazzy.** The perception backend was migrated from `nvblox` to an **SSMI Semantic OcTree** (C++ ROS 2 nodes), with a custom **`GetRLE` service** that returns per-viewpoint semantic histograms — the observation the RL agent consumes.
- **Multi-runtime architecture.** Isaac Lab (Python 3.11) talks to ROS 2 Jazzy (Python 3.12) and a PTv3 segmentation model (conda, Python 3.8) through subprocess bridges with a binary stdin/stdout protocol — sidestepping ABI conflicts between three incompatible Python runtimes.
- **Learned policies benchmarked against fixed trajectories.** PPO and DDQN are compared head to head and against a random picker plus three predefined geometric paths (sweep, spiral, rings) — the baselines a practitioner would actually reach for. Both reach 80 % coverage over 1.9× faster than any of them.
- **Sim2Real deployment.** A runtime-light controller (`onnxruntime` only) maps policy decisions to reachable arm configurations and executes them with MoveIt 2 on real hardware.

---

## Method

### Candidate viewpoint space

The action space is a discrete cylinder of **432 viewpoints** (36 azimuths × 12 heights) around the plant. The agent picks one index per step; the arm moves there and takes a scan.

<p align="center">
  <img src="docs/images/cilindro-vistas-candidatas.png" width="80%" alt="Cylinder of 432 candidate viewpoints around a maize plant, colored by height">
  <br>
  <em>Candidate space in simulation: 432 viewpoints (36 azimuths × 12 heights), R = 2 m. In deployment the cylinder shrinks to a 40° frontal arc of R = 0.50 m to fit the SO-ARM100 workspace — the grid generator (<code>scripts/deploy/cylinder_grid.py</code>) supports both.</em>
</p>

### Semantic segmentation of the scan

Each LiDAR scan is segmented into 6 classes (Soil, Stem, Leaf, Tassel, Corn, Pot) by a **Point Transformer v3** model trained on Crops3D-Maize. PTv3 was chosen over PointNet after an ablation on held-out clouds:

<p align="center">
  <img src="docs/images/segmentacion-ptv3-vs-pointnet.png" width="80%" alt="Visual comparison of ground truth vs PTv3 vs PointNet segmentation on three maize clouds">
  <br>
  <em>GT vs PTv3 vs PointNet on three Crops3D-Maize test clouds. PointNet leaks Soil/Pot labels into the lower leaves; PTv3 keeps the leaf/stem boundary clean.</em>
</p>

### Semantic octree

<p align="center">
  <img src="docs/images/nube-lidar-semantica.png" width="45%" alt="LiDAR scan colored by predicted semantic class">
  <br>
  <em>A single LiDAR scan after PTv3, colored by predicted class — this is what gets integrated into the octree.</em>
</p>

The segmented cloud is integrated into a probabilistic **Semantic OcTree** (one independent octree per parallel environment). The agent's observation is derived from this map, not from raw points.

<p align="center">
  <img src="docs/images/octree-semantico-rviz.png" width="42%" alt="Semantic octree of a maize plant rendered in RViz, leaves in green and stem in brown">
  <br>
  <em>Semantic octree built online from segmented scans, rendered in RViz. Each voxel carries a class distribution in log-odds, not just occupancy.</em>
</p>

### Reward: coverage against a ground truth

A GT point counts as *covered* if any LiDAR hit lands within **δ = 0.02 m**. The reward is Δcoverage plus milestones, an efficiency term and a revisit penalty. An episode succeeds at ≥ 97 % coverage.

<p align="center">
  <img src="docs/images/maiz-modelo-vs-gt.png" width="80%" alt="Maize USD model next to its ground-truth point cloud">
  <br>
  <em>Reference plant model and its ground-truth cloud (<code>data/ground_truth_cloud.npy</code>, versioned in this repo).</em>
</p>

### Domain randomization

To avoid overfitting a single plant, training can sample from 100 procedurally generated maize variants (morphology, LiDAR jitter, yaw).

<p align="center">
  <img src="docs/images/domain-randomization.png" width="80%" alt="Four procedurally generated maize plant variants with different morphologies">
  <br>
  <em>Procedural morphological variants used for domain randomization (<code>--domain-randomization</code>).</em>
</p>

---

## Architecture

The NBV loop, at the conceptual level: the sensor captures a cloud, semantic segmentation labels it, volumetric mapping accumulates it, the DRL agent reads that state and emits the next target pose, and the motion planner takes the arm there — closing the cycle.

<p align="center">
  <img src="docs/images/arquitectura-nbv-drl.png" width="92%" alt="NBV loop: 3D sensor to semantic segmentation to volumetric mapping to DRL agent to motion planner to robotic manipulator, and back to the sensor">
</p>

And the same loop as implemented here, across the three Python runtimes:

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
                                                              │  RL Agent (skrl: PPO/DDQN/DDPG)   │
                                                              │  action = next viewpoint index    │
                                                              └──────────────────────────────────┘
```

### Pipeline (per step)

1. **RayCaster LiDAR** hits the plant mesh → raw point cloud.
2. **PTv3** segments each point into 6 classes via the conda proxy.
3. **Semantic OcTree** (`semantic_octomap_ros2`) integrates the segmented cloud, one octree per parallel env.
4. **GetRLE service** ray-casts each of the 432 candidate viewpoints through the octree and returns a semantic run-length histogram.
5. **Observation** = `432 candidates × 7 channels + 432 visited mask` → the agent picks the next viewpoint.
6. **Reward** = Δcoverage vs the ground-truth cloud (+ milestones, efficiency, revisit penalty).

---

## Results

### Learned NBV vs fixed geometric trajectories

The question that matters for the application: does a learned policy beat simply moving the camera along a predefined path? The learned policies (PPO, DDQN) are compared against a random viewpoint picker and three fixed geometric trajectories — **sweep**, **spiral** and **rings**.

<p align="center">
  <img src="docs/images/resultados-vs-baselines-fijos.png" width="95%" alt="Four bar charts comparing PPO and DDQN against random, sweep, spiral and ring baselines on views-to-80%, coverage at view 3, coverage at view 5 and coverage AUC">
</p>

| Strategy | Views to 80 % coverage ↓ | Coverage @ view 3 ↑ | Coverage @ view 5 ↑ | Coverage AUC ↑ |
|---|---|---|---|---|
| **DDQN** (greedy) | **4.8** | **66 %** | **83 %** | **79 %** |
| **PPO @100k** (sampling) | 5.4 | 63 % | 81 % | 78 % |
| Random | 6.8 | 56 % | 73 % | 73 % |
| Rings | 10.1 | 37 % | 44 % | 57 % |
| Spiral | 10.8 | 41 % | 48 % | 55 % |
| Sweep | 12.0 | 45 % | 58 % | 58 % |

<sub>Mean ± std over episodes and seeds, semantic octree active. The dotted line in the figure separates learned policies + random from the fixed trajectories.</sub>

Both learned policies reach 80 % coverage **more than 1.9× faster than any fixed trajectory** (4.8–5.4 views vs 10–12). The gap is widest in the early views, which is exactly where an NBV planner earns its keep: by view 3 the learned policies are already ~20 points above the best fixed sweep.

<p align="center">
  <img src="docs/images/resultados-cobertura-por-vista.png" width="82%" alt="Accumulated coverage per view: PPO and DDQN rise much faster than random, sweep, spiral and ring baselines">
  <br>
  <em>Accumulated coverage as a function of the view index. The learned curves saturate near 95 % by view 8; the fixed trajectories are still climbing at view 11.</em>
</p>

### Multi-seed evaluation

To rule out a lucky seed, the best checkpoints were re-evaluated over 3 seeds (42, 123, 7) in native deployment mode:

<p align="center">
  <img src="docs/images/resultados-multiseed.png" width="82%" alt="Multi-seed evaluation: views to 80% coverage and coverage at view 5 for PPO, DDQN and random, with error bars">
  <br>
  <em>Mean ± std over 3 seeds. DDQN (greedy) — the policy actually deployed — needs 4.85 views to 80 % vs 6.81 for random, and both learned policies stay clearly ahead.</em>
</p>

### PPO vs DDQN

<p align="center">
  <img src="docs/images/resultados-ppo-vs-ddqn.png" width="95%" alt="Bar charts comparing PPO and DDQN on coverage at episode end, mean coverage and total return">
</p>

| Algorithm | Type | Coverage at episode end | Mean coverage | Mean return |
|---|---|---|---|---|
| **PPO** (categorical, PPOv9) | on-policy, stochastic | **97.5 %** | **78.7 %** | **+17.1** |
| DDQN (DDQNv3) | off-policy, value-based | 91.4 % | 74.4 % | −2.3 |

<sub>Average over the last 5 % of training steps, both at 500 k steps.</sub>

PPO ends the episode with higher coverage and a clearly better return, while DDQN is marginally more efficient in the **early** views — which is why DDQN is the policy exported for the real robot, where the budget is a handful of moves, not 25.

<p align="center">
  <img src="docs/images/entrenamiento-cobertura-at-k.png" width="88%" alt="Coverage at views 1, 3 and 5 and coverage AUC over training steps, PPO vs DDQN">
  <br>
  <em>Early-view coverage during training. At view 1 both are identical (the first viewpoint carries no information yet); the policies separate from view 3 onwards.</em>
</p>

### Training curves — PPO vs DDQN

<p align="center">
  <img src="docs/images/entrenamiento-retorno.png" width="80%" alt="Accumulated return per episode over 500k steps, PPO versus DDQN">
  <br>
  <em>Return per episode. PPO converges to ≈ +17 around 100 k steps and holds; DDQN stays well below and drifts negative in the second half of training.</em>
</p>

<p align="center">
  <img src="docs/images/entrenamiento-cobertura.png" width="80%" alt="Volumetric coverage during training, PPO versus DDQN, solid line mean coverage and dashed line coverage at termination">
  <br>
  <em>Volumetric coverage during training. Solid = mean coverage over the episode, dashed = coverage at termination. Both stay above the 90 % line at termination, but PPO locks in at ≈ 97.5 % from 100 k steps onwards while DDQN peaks near 95 % and decays after ~300 k. On mean coverage the two are far closer (≈ 79 % vs ≈ 76 %) than the return curve suggests.</em>
</p>

<p align="center">
  <img src="docs/images/entrenamiento-vistas-necesarias.png" width="72%" alt="Views needed to reach 80% and 90% coverage and ratio of redundant views over training, PPO versus DDQN">
  <br>
  <em>What the agent is actually optimizing: views needed to hit 80 % and 90 % coverage, and the fraction of redundant views. PPO settles at ≈ 4.5 / 6.8 views with a near-zero redundancy ratio; DDQN plateaus around ≈ 5.0 / 7.8 and then regresses from ~380 k steps onwards. Because of that late regression the evaluation campaign selects checkpoints by score (<code>best_agent.pt</code> / <code>agent_100000.pt</code>) rather than taking the final one — see <code>eval_sweep.sh</code>.</em>
</p>

### Reconstruction quality

<p align="center">
  <img src="docs/images/resultados-acumulacion-nubes.png" width="78%" alt="Point cloud accumulation over the best episode for PPO and DDQN, each view in a different color">
  <br>
  <em>Point-cloud accumulation over the best episode, 11 views per model, shared palette (view <em>k</em> has the same color in both). Each color is one scan, so a well-distributed mix of colors over the plant means the policy chose complementary viewpoints instead of re-scanning the same face.</em>
</p>

### Real robot

<p align="center">
  <img src="docs/images/hardware-lidar-efector.jpg" width="60%" alt="Close-up of the Seyond D1-R LiDAR mounted on the SO-ARM100 end effector with a 3D-printed bracket">
  <br>
  <em>Seyond Hummingbird D1-R mounted on the end effector with a printed bracket. The extrinsic lives in the URDF shared with the digital twin, so no static transform is needed.</em>
</p>

<p align="center">
  <img src="docs/images/resultados-real-vs-baselines.png" width="95%" alt="Real reconstruction by NBV-DDQN vs random and fixed-sweep baselines against ground truth">
  <br>
  <em>Real reconstruction: the deployed NBV-DDQN policy vs a random baseline and a fixed sweep, against an independently scanned ground truth. Same coverage metric as in simulation (<code>scripts/evaluate_coverage.py</code>).</em>
</p>

<p align="center">
  <img src="docs/images/hardware-gt-independiente.png" width="45%" alt="Independent colored voxel scan of the real plant used as ground truth">
  <br>
  <em>Independent high-density scan of the physical plant, used as the real-world ground truth. It is captured outside the NBV loop so the metric never scores a run against its own data.</em>
</p>

---

## Repository layout

```
source/NBV_PPO/NBV_PPO/tasks/direct/nbv_ppo/
├── nbv_ppo_env.py          # DirectRLEnv: LiDAR, ROS2 publishers, coverage, rewards
├── nbv_ppo_env_cfg.py      # Cylinder grid, spaces, reward scales, configurable paths
├── getrle_proxy.py         # Py3.12 bridge → SemanticOcTree GetRLE service
├── semantic_seg_proxy.py   # conda Py3.8 bridge → PTv3 segmentation
├── agents/                 # skrl configs: PPO (v3…v9), DDPG, DDQN (v2, v3)
└── configs/                # baseline_v1/v2/v3.yaml — versioned hyperparameters

scripts/
├── skrl/train.py           # training entrypoint
├── skrl/play.py            # replay a checkpoint
├── skrl/eval_greedy_ddqn.py# deterministic/greedy evaluation, multi-seed
├── train_nbv.sh            # wrapper: ./train_nbv.sh [PPO|DDPG|DDQN]
├── evaluate_coverage.py    # coverage / precision / F1 of a real scan vs GT
├── diagnose_max_coverage.py# theoretical max-coverage analysis (no Isaac Sim)
├── generate_gt_cloud.py    # densify the ground-truth cloud
├── viz/plot_trajectories.py
└── deploy/                 # ── Sim2Real deployment ──
    ├── cylinder_grid.py    #   viewpoint grid, full cylinder or frontal arc (numpy only)
    ├── export_policy.py    #   skrl checkpoint (PPO or DDQN) → ONNX + scaler
    ├── nbv_controller.py   #   real NBV loop (ONNX → MoveItPy → SO-ARM100)
    ├── lidar_bridge.py     #   raw LiDAR → cropped cloud in base_link
    ├── lidar_extrinsic.py  #   LiDAR↔end-effector extrinsic from the URDF
    ├── hardware_lidar.launch.py  # ros2_control + robot_state_publisher (real arm)
    ├── launch_real_stack.sh#   one-shot tmux launcher for the real experiment
    ├── launch_nbv_stack.sh #   same pipeline on the Isaac Sim digital twin
    ├── extract_run.py / view_cloud.py / replay_run.sh   # offline analysis
    └── BRINGUP_REAL_TWIN.md#   step-by-step real bring-up runbook

data/
├── ground_truth_cloud.npy/.ply       # GT cloud used by the coverage metric
├── ground_truth_cloud_v2.npy/.ply    # densified GT (20 k points)
├── deploy/policy.onnx + scaler.npz   # DDQNv3 policy running on the real arm
└── deploy_ppo_backup_20260713/       # PPO v9 policy (best coverage in sim)

external/active-vision/     # submodule: ROS 2 semantic octree + GetRLE + PTv3 node
scripts/Poinnet-Definitivo/ # submodule: PointNet baseline for the segmentation ablation
docs/images/                # figures from the thesis
documentacion/              # design notes and change log (Spanish)
```

---

## Reproducing the experiments

### 0. Prerequisites

| Component | Version / note |
|---|---|
| GPU | NVIDIA, 12 GB+ VRAM (RTX 4080 used for the reported runs) |
| Isaac Sim / Isaac Lab | 2.0 |
| ROS 2 | Jazzy, **with CycloneDDS** (`rmw_cyclonedds_cpp`) |
| conda env `env_isaaclab` | Python 3.11 — Isaac Lab + skrl |
| conda env `pointcept` | Python 3.8 — PTv3 inference |
| Real robot (optional) | SO-ARM100 + Seyond Hummingbird D1-R LiDAR + MoveIt 2 |

> Simulation training and evaluation do **not** need the physical robot. The deployment section does.

### 1. Clone and install

```bash
git clone --recursive https://github.com/Fernando129821093/DirectEnv-Task-SO101-NBV.git
cd DirectEnv-Task-SO101-NBV

# if you forgot --recursive:
git submodule update --init --recursive

# the Isaac Lab task package
python -m pip install -e source/NBV_PPO
```

Build the ROS 2 perception workspace (the `external/active-vision` submodule):

```bash
source /opt/ros/jazzy/setup.bash
cd external/active-vision
colcon build --symlink-install \
    --packages-select semantic_octomap_interfaces semantic_octomap_ros2 ptv3_segmentation_ros2
cd -
export NBV_OCTREE_WS="$PWD/external/active-vision"
```

### 2. Assets not in the repo

Three things are too large or not ours to redistribute. Everything else is versioned here.

| Asset | Env var | How to obtain |
|---|---|---|
| Maize plant USD | `NBV_MAIZE_USD` | Any maize USD works. Regenerate its GT cloud with `python scripts/generate_gt_cloud.py --n_points 20000`. |
| 100 procedural plants (domain randomization) | `NBV_MAIZE_DATASET` | Folder with `maize_XXXX.usd` + `maize_XXXX_gt.npy`. Only needed with `--domain-randomization`. |
| PTv3 weights | `NBV_POINTCEPT_DIR` | Train Point Transformer v3 on [Crops3D](https://github.com/liuchenyang0515/Crops3D)-Maize with [Pointcept](https://github.com/Pointcept/Pointcept); the proxy expects `exp/crops3d_maize/semseg-pt-v3-4c-xyz-nbv-w2/`. |

The **ground-truth clouds and the trained policies are included** (`data/`), so the coverage metric and the real deployment work straight out of a clone.

### 3. Simulation: training

Terminal A — the semantic octree (one octree per parallel env):

```bash
source /opt/ros/jazzy/setup.bash
source "$NBV_OCTREE_WS/install/setup.bash"
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
ros2 launch semantic_octomap_ros2 semantic_mapping.launch.py num_envs:=4 rviz:=false
```

Terminal B — training:

```bash
conda activate env_isaaclab
source ./setup_ros_env.sh

./scripts/train_nbv.sh PPO  --headless --num_envs 4     # or DDQN / DDPG
# with domain randomization:
./scripts/train_nbv.sh PPO  --headless --num_envs 4 --domain-randomization
```

The env auto-spawns `getrle_proxy.py` and `semantic_seg_proxy.py` as subprocesses. Monitor with `tensorboard --logdir logs/skrl`.

Registered tasks: `Template-Nbv-Ppo-Direct-v0`, `Template-Nbv-PpoCat-Direct-v0` (categorical policy, PPO v9), `Template-Nbv-Ddqn-Direct-v0`, `Template-Nbv-Ddpg-Direct-v0`.

### 4. Simulation: evaluation

The reported numbers come from a two-phase campaign, both scripts driven from the repo root with the octree running (`./run_octomap_supervised.sh`):

```bash
./eval_sweep.sh      # Phase A — checkpoint sweep (1 seed), picks the best PPO/DDQN checkpoint
./phase_b_eval.sh    # Phase B — final multi-seed eval (42/123/7) of the best checkpoints
                     #            + random / sweep / spiral / rings baselines
```

Single run of one checkpoint:

```bash
"${ISAACLAB_PATH:-$HOME/IsaacLab}/isaaclab.sh" -p scripts/skrl/eval_greedy_ddqn.py \
    --task Template-Nbv-Ddqn-Direct-v0 --headless --enable_cameras --num_envs 4 \
    --checkpoint logs/skrl/<run>/checkpoints/best_agent.pt
```

### 5. Real robot: deployment

Export a checkpoint to ONNX (only if you retrained — `data/deploy/policy.onnx` is already the deployed one):

```bash
conda activate env_isaaclab
python scripts/deploy/export_policy.py       # → data/deploy/policy.onnx + scaler.npz
```

Then bring up the whole real stack. Read **`scripts/deploy/BRINGUP_REAL_TWIN.md`** first — it documents the two steps that need the hardware in front of you (verifying the LiDAR extrinsic in RViz, and measuring the plant position).

```bash
# edit PLANT_POS / SERIAL_PORT / LIDAR_IP at the top of the script, then:
./scripts/deploy/launch_real_stack.sh 0 -0.35 0     # plant x y z in base_link [m]
```

This opens a tmux session with 8 windows (`arm · extrinsic · lidar · bridge · ptv3 · octree · marker · rviz · nbv`). The NBV command is pre-typed **without Enter** in the last window so you can verify every stage first.

Deployment parameters used in the reported experiment:

```
--radius 0.50  --arc 0.6981317 (40°)  --arc_center 1.5707963 (π/2, +Y)
--wrist_roll 1.591  --zmin 0.02  --height_max 0.25
--plant_collision_radius 0.10  --plant_collision_height 0.42
--home_pose 1.2 0.4 -0.4 0 1.591   --scan_wait 3
```

Radius 0.50 m exceeds the arm's ~0.45 m reach on purpose: `nearest_so100_config` maps every viewpoint to the closest reachable joint configuration, so the cylinder stays "virtual" for the policy. Runtime needs only `onnxruntime` — no torch, no Isaac.

The same pipeline runs against the Isaac Sim digital twin with `./scripts/deploy/launch_nbv_stack.sh`, which is how sim and real were compared under identical parameters.

Scoring a real scan against the ground truth:

```bash
python scripts/evaluate_coverage.py --scan scan_NBV_rep1.ply --gt data/ground_truth_cloud.npy
```

---

## Configuration reference

Every path is resolved from an environment variable, with the layout of the original experiments as the default. Nothing needs editing inside the source files.

| Variable | Default | What it points to |
|---|---|---|
| `NBV_ROOT` | script location | This repository |
| `ISAACLAB_PATH` | `~/IsaacLab` | Isaac Lab installation |
| `ISAACSIM_PATH` | `~/isaacsim` | Isaac Sim (for the ROS 2 bridge libs) |
| `CONDA_ROOT` | `~/anaconda3` | conda installation |
| `NBV_OCTREE_WS` | `~/workspaces/octree/active-vision` | colcon workspace of the semantic octree |
| `NBV_ARM_WS` | `~/ros2_ws` | colcon workspace of the SO-ARM100 bringup |
| `NBV_POINTCEPT_DIR` | `~/Documents/pointtransform/Pointcept` | Pointcept clone with the trained PTv3 experiment |
| `NBV_POINTCEPT_ENV` | `~/anaconda3/envs/pointcept` | conda env with PTv3 (Python 3.8) |
| `NBV_MAIZE_USD` | `~/Documents/Modelos_isaaclab/maize_corn_plant.usd` | Reference plant USD |
| `NBV_MAIZE_DATASET` | `~/maize_dataset_100` | 100 procedural plants (domain randomization) |
| `NBV_GT_CLOUD` | `data/ground_truth_cloud.npy` | Ground-truth cloud for the coverage metric |
| `NBV_PLANT_MESH` | `~/planta_imprimible.stl` | Printed plant mesh (RViz marker only) |
| `RMW_IMPLEMENTATION` | — | **must** be `rmw_cyclonedds_cpp` |

---

## Key engineering problems solved

| Problem | Solution |
|---|---|
| Isaac (Py3.11) ↔ ROS2 Jazzy (Py3.12) ABI conflict | Subprocess bridges with a binary stdin/stdout protocol (`getrle_proxy.py`) |
| FastDDS corrupts `geometry_msgs/Point[]` on Jazzy | Force `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp` |
| A continuous deterministic actor cannot learn a discrete viewpoint index | The reward depends only on `argmax(a)`, which is non-differentiable, so the gradient never reaches the winning index — the reported policies are PPO (categorical) and DDQN (value-based). A DDPG task is still registered for reference. |
| CUDA OOM when the observation grew to 3456 | Replay buffer reduced 50 k → 15 k |
| Sim cylinder (R = 2 m) vs real arm reach (R ≈ 0.45 m) | Nearest-reachable-config mapper; wide-FOV LiDAR tolerates the gap |
| Octree freeze during long runs | Padded `rgb_f32`; `MultiThreadedExecutor` with separate callback groups |
| Sim/real divergence in the perception stack | The real bring-up reuses the *same* URDF, bridge, PTv3 and octree as the digital twin — only the source of `/joint_states` and the cloud changes |

---

## Citation

This code accompanies an undergraduate thesis (*memoria de título*) on deep-RL Next-Best-View planning for plant phenotyping, Universidad de los Andes, Chile.

```bibtex
@mastersthesis{nbv_so101,
  title  = {Next-Best-View planning with deep reinforcement learning over a
            semantic octree for 3D plant reconstruction},
  author = {Fernando Ayala Sarria},
  school = {Universidad de los Andes, Chile},
  year   = {2026}
}
```

## License and credits

Code: **BSD-3-Clause**.

- [Isaac Lab](https://isaac-sim.github.io/IsaacLab/main/) · [skrl](https://skrl.readthedocs.io/)
- [Point Transformer V3](https://arxiv.org/abs/2312.10035) · [Pointcept](https://github.com/Pointcept/Pointcept)
- [SSMI — Semantic OcTree Mapping](https://github.com/UTS-CAS/ssmi) — basis of the semantic octree
- [AIRLab-POLIMI/active-vision](https://github.com/AIRLab-POLIMI/active-vision) — upstream of the ROS 2 perception workspace (see `external/active-vision`)
- [Crops3D](https://github.com/liuchenyang0515/Crops3D) — maize dataset used to train PTv3
- Seyond Hummingbird D1-R LiDAR · [SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100)

Figures in `docs/images/` are taken from the thesis and are the authors' own work.
