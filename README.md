# SO-ARM101 Next-Best-View Exploration with Isaac Lab

<p align="center">
  <img src="https://img.shields.io/badge/IsaacLab-2.0-blue" alt="IsaacLab 2.0">
  <img src="https://img.shields.io/badge/ROS2-Jazzy-orange" alt="ROS2 Jazzy">
  <img src="https://img.shields.io/badge/nvblox-ESDF-green" alt="nvblox ESDF">
  <img src="https://img.shields.io/badge/PointNet-Segmentation-red" alt="PointNet Segmentation">
</p>

> **Next-Best-View (NBV)**: Autonomous 3D scanning of a target plant using a SO-ARM101 robot arm, LiDAR RayCaster, PointNet segmentation, and nvblox for real-time 3D reconstruction.

---

## Overview

This project integrates **Isaac Lab** (simulation + RL) with **ROS 2** (rviz2 + nvblox) to train and deploy a Next-Best-View policy for scanning a corn plant. The system uses a trained **PointNet** model to segment LiDAR point clouds into plant parts, and **nvblox** builds a 3D ESDF map in real time.

### Key Features

| Component | Technology |
|---|---|
| Simulation | NVIDIA Isaac Lab 2.0 (Isaac Sim) |
| Robot | SO-ARM101 (6-DOF robotic arm with gripper) |
| Sensor | RayCaster LiDAR (70 channels, 192 rays, +/- 45 deg elevation) |
| Segmentation | PointNet (11 classes: stem, leaves, etc.) |
| 3D Mapping | NVIDIA nvblox (TSDF + ESDF on GPU) |
| RL Training | skrl with PPO |
| ROS Bridge | ROS 2 Jazzy -- rviz2, TF, PointCloud2 |

---

## Architecture

```
+-------------------+          ROS 2 Topics           +----------------------+
|   Isaac Lab       | ------------------------------> |   ROS 2 Stack        |
|                   |                                 |                      |
|  +-------------+  |  /nbv/plant_pointcloud (PC2)    |  +----------------+  |
|  | SO-ARM101   |--+-------------------------------->|  | nvblox_node    |  |
|  |             |  |  /joint_states (JointState)     |  | (TSDF + ESDF)  |  |
|  +------+------+  |                                 |  +-------+--------+  |
|         |         |  /nbv/pose_lidar (PoseStamped)  |          |           |
|         v         |                                 |          v           |
|  +-------------+  |  /tf (world->base_link->...)    |  +----------------+  |
|  | RayCaster   |--+-------------------------------->|  | rviz2          |  |
|  | LiDAR       |  |                                 |  | (Visualization)|  |
|  +------+------+  |  /tf_static (world->plant_frame)|  +----------------+  |
|         |         |                                 |                      |
|         v         |                                 +----------------------+
|  +-------------+  |
|  | PointNet    |  |
|  | Segmentation|  |
|  +------+------+  |
|         |         |
|         v         |
|  +-------------+  |
|  | PPO Agent   |  |
|  | (skrl)      |  |
|  +-------------+  |
|                   |
+-------------------+
```

### Data Flow

1. **RayCaster** emits 13,440 rays from `gripper_link` and records hits on the corn mesh
2. **PointNet** classifies each hit point into one of 11 semantic classes (stem, leaf, etc.)
3. **ROS 2 Bridge** publishes the organized point cloud as `PointCloud2` with `gripper_link` frame
4. **nvblox** integrates the LiDAR data into a GPU-accelerated TSDF + ESDF representation
5. **rviz2** visualizes the reconstructed mesh, ESDF slice, and robot state
6. **PPO Agent** decides the next best view position (theta, z on a cylinder around the plant)

---

## Quick Start

### Prerequisites

- NVIDIA GPU with CUDA support (12 GB+ VRAM recommended)
- Isaac Lab 2.0 installed (see [Isaac Lab installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html))
- ROS 2 Jazzy with nvblox_ros installed in the `isaac_ros-dev` workspace
- PointNet weights file: `best_model.pth`

### 1. Install the NBV_PPO package

```bash
cd /home/fondecyt/NBV/NBV_PPO
python -m pip install -e source/NBV_PPO
```

### 2. Start the ROS 2 stack (in a separate terminal)

```bash
source /opt/ros/jazzy/setup.bash
cd /home/fondecyt/workspaces/isaac_ros-dev
source install/setup.bash
ros2 launch nbv_ros2_bridge nbv_full_stack.launch.py
```

This launches:
- `robot_state_publisher` (SO-ARM101 URDF)
- `tf_from_pose` (TF relay from Isaac Lab)
- `nvblox_node` (3D mapping)
- `rviz2` (visualization with `plant_frame` as Fixed Frame)

### 3. Train the PPO agent

```bash
cd /home/fondecyt/NBV/NBV_PPO
python scripts/skrl/train.py --task=nbv_ppo
```

### 4. Play a trained checkpoint

```bash
python scripts/skrl/play.py --task=nbv_ppo --checkpoint=<path_to_checkpoint>
```

---

## Configuration

### RayCaster Sensor (`nbv_ppo_env_cfg.py`)

| Parameter | Value | Description |
|---|---|---|
| `channels` | 70 | Vertical scan lines |
| `horizontal_fov_range` | (-60, 60) deg | Horizontal field of view |
| `vertical_fov_range` | (-45, 45) deg | Vertical field of view |
| `horizontal_res` | 0.625 deg | Angular resolution |
| `max_distance` | 10.0 m | Maximum ray distance |

### nvblox Parameters (`lidar_isaac.yaml`)

| Parameter | Value | Description |
|---|---|---|
| `voxel_size` | 0.05 m | TSDF voxel resolution |
| `lidar_max_valid_range_m` | 2.0 | Max integration range (saves GPU memory) |
| `max_back_projection_distance` | 2.0 | Limits GPU hash capacity |
| `min/max_angle_elevation` | +/- 50 deg | FOV margin over RayCaster's +/- 45 deg |

---

## Frame Hierarchy

```
world
  |-- base_link          (robot base, published via TF relay)
  |     |-- shoulder_link
  |           |-- upper_arm_link
  |                 |-- lower_arm_link
  |                       |-- wrist_link
  |                             |-- gripper_link    (LiDAR origin, PointCloud2 frame)
  |-- plant_frame        (static TF at corn plant position)
```

### Key Frames

- **`world`**: Global reference frame
- **`base_link`**: Robot base (fixed position at origin)
- **`gripper_link`**: End effector -- sensor origin for PointCloud2
- **`plant_frame`**: Static frame at the corn plant center -- use as RViz Fixed Frame

---

## Troubleshooting

### CUDA Out of Memory

**Symptoms**: `cudaMallocAsync ... out of memory` or `Unable to allocate memory for mGpuContactPairsDev`

**Solutions**:
1. Kill zombie Isaac Sim processes: `nvidia-smi` then `kill -9 <PID>`
2. Reduce `lidar_max_valid_range_m` to 2.0 (already configured)
3. Disable collisions on the corn plant: set `collision_enabled=False`
4. Reduce `num_envs` from 6 to 1 for debugging

### nvblox Rejection: "LiDAR intrinsics inconsistent"

**Symptoms**: `[ERROR] LiDAR intrinsics are inconsistent with the received pointcloud`

**Cause**: Isaac Lab RayCaster frame (+Z forward) differs from nvblox REP-103 (+X forward).

**Fix**: Already applied in `_publish_organized_pointcloud`:
```python
pts = np.stack([pts[:, 2], pts[:, 1], -pts[:, 0]], axis=1)
```

### RViz Shows No Mesh

**Check**:
1. nvblox_node is running: `ros2 node list`
2. PointCloud2 is published: `ros2 topic echo /nbv/plant_pointcloud --once`
3. TF tree is complete: `ros2 run tf2_tools view_frames` and open `frames.pdf`
4. Fixed Frame is set to `plant_frame` in RViz

---

## Suggested Screenshots to Add

| Image | Description | Suggested Filename |
|---|---|---|
| RViz view of the reconstructed mesh on the plant | Shows nvblox mesh + robot model in rviz2 | `docs/images/rviz_mesh.png` |
| PointNet segmentation visualization | Color-coded point cloud from Open3D viewer | `docs/images/segmentation.png` |
| Isaac Sim viewport with the arm and plant | Full simulation view with RayCaster debug rays | `docs/images/isaac_sim_viewport.png` |
| TF tree diagram | Generated by `ros2 run tf2_tools view_frames` | `docs/images/tf_tree.png` |
| Training reward curve | Plot from tensorboard/skrl logs | `docs/images/training_curve.png` |
| System architecture diagram | The ASCII diagram above rendered as a proper figure | `docs/images/architecture.png` |

---

## License

BSD-3-Clause

---

## References

- [Isaac Lab Documentation](https://isaac-sim.github.io/IsaacLab/main/)
- [nvblox Documentation](https://nvblox.readthedocs.io/)
- [PointNet: Deep Learning on Point Sets](https://arxiv.org/abs/1612.00593)
- [skrl: Scikit-RL for Isaac Lab](https://skrl.readthedocs.io/)
