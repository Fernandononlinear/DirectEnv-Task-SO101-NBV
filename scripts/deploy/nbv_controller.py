#!/usr/bin/env python3
"""
NBV Controller — Nodo de deployment para robot real SO-101.

Ejecuta el loop de Next-Best-View en el robot físico:
  1. Construye observación: GetRLE (semántico) + visited_mask
  2. Aplica RunningStandardScaler
  3. Inferencia ONNX → índice de vista (0-431)
  4. Convierte índice → pose cartesiana → envía goal a MoveIt2
  5. Espera movimiento → repite

Prerequisitos (terminal con ROS2 + workspace):
    source /opt/ros/jazzy/setup.bash
    source ~/workspaces/octree/active-vision/install/setup.bash
    source ~/ros2_ws/install/setup.bash

Modo simulación (prueba sin LiDAR físico):
    python3 scripts/deploy/nbv_controller.py --sim

Modo real:
    python3 scripts/deploy/nbv_controller.py \
        --plant_pos 0.5 0.0 0.0 \
        --max_steps 25

⚠️  CALIBRACIÓN REQUERIDA antes del primer uso real:
    1. Medir posición de la planta en frame base del robot → --plant_pos x y z
    2. Verificar que el LiDAR publica en /nbv/plant_pointcloud (o ajustar LIDAR_TOPIC)
    3. Confirmar que los 432 candidatos son alcanzables por el brazo (radio/altura)
       Los parámetros de entrenamiento (R=2.0m) probablemente no coinciden con
       el workspace del SO-101 (R≈0.35m). Ajustar con --radius y --height_max.
"""

import argparse
import os
import sys
import struct
import time
import threading
import subprocess
import numpy as np

# ── Importaciones condicionales ─────────────────────────────────────────────
try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    print("[AVISO] onnxruntime no disponible. Instalar: pip install onnxruntime")

try:
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import PoseStamped
    from std_msgs.msg import Int32, Float32, String
    ROS_AVAILABLE = True
except ImportError:
    ROS_AVAILABLE = False
    print("[AVISO] rclpy no disponible.")

try:
    from moveit.planning import MoveItPy, MultiPipelinePlanRequestParameters
    from moveit.core.robot_state import RobotState
    from moveit_configs_utils import MoveItConfigsBuilder
    from ament_index_python.packages import get_package_share_directory
    MOVEIT_AVAILABLE = True
except ImportError:
    MOVEIT_AVAILABLE = False
    print("[AVISO] MoveItPy no disponible.")

# Agregar scripts/deploy al path para cylinder_grid
sys.path.insert(0, os.path.dirname(__file__))
from cylinder_grid import (
    generate_cylinder_positions,
    viewpoint_to_pose,
    print_grid_summary,
)


# ── FK SO-100 (idéntica a so100_sweep.py) ────────────────────────────────────

def _Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])

def _Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]])

def _Rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1,0,0],[0,c,-s],[0,s,c]])

def _rpy(r, p, y):
    return _Rz(y) @ _Ry(p) @ _Rx(r)

def _T(xyz, rpy):
    m = np.eye(4); m[:3,:3] = _rpy(*rpy); m[:3,3] = xyz; return m

def fk_so100(q):
    """FK SO-100: q=[Shoulder_Rotation, Shoulder_Pitch, Elbow, Wrist_Pitch, Wrist_Roll]
    Retorna posición XYZ del End_Effector en frame base_link."""
    def _J(R, qi): m = np.eye(4); m[:3,:3] = R(qi); return m
    T = (
        _T([0,-0.0452,0.0165],[np.pi/2,0,0]) @ _J(_Ry,-q[0])
        @ _T([0,0.1025,0.0306],[0,0,0])       @ _J(_Rx, q[1])
        @ _T([0,0.11257,0.028],[0,0,0])        @ _J(_Rx, q[2])
        @ _T([0,0.0052,0.1349],[-np.pi/2,0,0])@ _J(_Rx, q[3])
        @ _T([0,-0.0601,0],[0,np.pi/2,0])     @ _J(_Ry, q[4])
        @ _T([0,-0.09,0],[0,0,0])
    )
    return T[:3,3]


def build_so100_joint_grid(n_rotations: int = 36, n_pitches: int = 12):
    """
    Pre-computa grilla de configuraciones de juntas alcanzables por el SO-100.
    Retorna lista de (xyz_base_link, q_joints) para n_rotations × n_pitches puntos.
    El SO-100 cubre ±75° de rotación (no 360°) y z=0.086–0.21m.
    """
    rots   = np.linspace(np.radians(-75), np.radians(75), n_rotations)
    pitches = np.linspace(np.radians(15), np.radians(85), n_pitches)
    configs = []
    for sp in pitches:
        for rot in rots:
            elbow = float(np.clip(-sp, *SO100_JOINT_LIMITS["Elbow"]))
            q = [float(rot), float(sp), elbow, 0.0, 0.0]
            xyz = fk_so100(q)
            configs.append((xyz.copy(), q))
    return configs


def nearest_so100_config(target_xyz: np.ndarray, so100_configs: list) -> tuple:
    """Retorna la config de juntas SO-100 cuyo EE está más cerca de target_xyz."""
    best_dist = float("inf")
    best_q = so100_configs[0][1]
    for xyz, q in so100_configs:
        d = np.linalg.norm(xyz - target_xyz)
        if d < best_dist:
            best_dist, best_q = d, q
    return best_q, best_dist

# ── Configuración por defecto ────────────────────────────────────────────────
DEFAULT_POLICY_ONNX  = "data/deploy/policy.onnx"
DEFAULT_SCALER_NPZ   = "data/deploy/scaler.npz"
DEFAULT_GETRLE_PROXY = os.path.join(
    os.path.dirname(__file__), "../../source/NBV_PPO/NBV_PPO/tasks/direct/nbv_ppo/getrle_proxy.py"
)

NUM_CANDIDATES  = 432
NUM_CHANNELS    = 7     # 6 clases PTv3 + others
SEMANTIC_DIM    = NUM_CANDIDATES * NUM_CHANNELS   # 3024
OBS_DIM         = SEMANTIC_DIM + NUM_CANDIDATES   # 3456 = 3024 + 432 visited_mask

PLANNING_GROUP    = "arm"
EE_LINK           = "End_Effector"
POSE_FRAME        = "base_link"
MOVE_TIMEOUT      = 15.0   # segundos para ejecutar cada movimiento

# SO-100 joint names y límites (del URDF)
SO100_JOINT_NAMES  = ["Shoulder_Rotation", "Shoulder_Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll"]
SO100_JOINT_LIMITS = {
    "Shoulder_Rotation": (-1.96,  1.96),
    "Shoulder_Pitch":    (-1.745, 1.745),
    "Elbow":             (-1.5,   1.5),
    "Wrist_Pitch":       (-1.658, 1.658),
    "Wrist_Roll":        (-2.75,  2.75),
}


# ── Clase principal ──────────────────────────────────────────────────────────

class NBVController:
    """Controlador NBV para robot real."""

    def __init__(self, args):
        self.args         = args
        self.visited      = set()
        self.step         = 0
        self.coverage_est = 0.0

        # Grilla cilíndrica (misma que entrenamiento, excepto si se ajusta)
        self.plant_pos_world = np.array(args.plant_pos, dtype=np.float64)
        self.cylinder_positions = generate_cylinder_positions(
            radius=args.radius,
            height_max=args.height_max,
            n_heights=args.n_heights,
            n_positions=NUM_CANDIDATES,
            plant_offset=np.zeros(3),   # offset=0 aquí; se suma plant_pos_world en viewpoint_to_pose
        )
        print_grid_summary(self.cylinder_positions)

        # Política ONNX + scaler
        self.session = None
        self.scaler_mean = np.zeros(OBS_DIM, dtype=np.float32)
        self.scaler_std  = np.ones(OBS_DIM, dtype=np.float32)
        self._load_policy()

        # GetRLE proxy subprocess
        self._getrle_proc   = None
        self._getrle_lock   = threading.Lock()
        self._getrle_ready  = False
        self._start_getrle_proxy(args.num_envs)

        # Grilla de juntas alcanzables del SO-100 (para mapear policy → joints)
        self._so100_configs = build_so100_joint_grid(n_rotations=36, n_pitches=12)
        print(f"[SO-100] Grilla de juntas: {len(self._so100_configs)} configs reachables")

        # MoveIt2
        self._moveit = None
        self._arm = None
        self._plan_params = None
        if not args.sim and MOVEIT_AVAILABLE:
            self._init_moveit()

        # ROS2 publishers (estado y diagnóstico)
        self._ros_node = None
        self._pub_viewpoint  = None
        self._pub_coverage   = None
        self._pub_status     = None
        if ROS_AVAILABLE and not args.no_ros:
            self._init_ros()

    # ── Política ──────────────────────────────────────────────────────────── #

    def _load_policy(self):
        if not ONNX_AVAILABLE:
            print("[PolicyLoad] onnxruntime no disponible — inferencia desactivada")
            return
        if not os.path.exists(self.args.policy):
            print(f"[PolicyLoad] No encontrado: {self.args.policy}")
            print("  Ejecutar primero: python scripts/deploy/export_policy.py")
            return

        self.session = ort.InferenceSession(
            self.args.policy,
            providers=["CPUExecutionProvider"],
        )
        # Detectar dimensión real del input del modelo exportado
        self._policy_input_dim = self.session.get_inputs()[0].shape[1]
        print(f"[PolicyLoad] Política cargada: {self.args.policy}")
        print(f"  Input:  {self.session.get_inputs()[0].shape}  (obs_dim={self._policy_input_dim})")
        print(f"  Output: {self.session.get_outputs()[0].shape}")
        if self._policy_input_dim != OBS_DIM:
            print(f"  [INFO] Modelo v2 (sin visited_mask). Se usarán solo los primeros "
                  f"{self._policy_input_dim} dims de la obs.")

        if os.path.exists(self.args.scaler):
            data = np.load(self.args.scaler)
            self.scaler_mean = data["mean"].astype(np.float32)
            self.scaler_std  = data["std"].astype(np.float32)
            print(f"[PolicyLoad] Scaler cargado: {self.args.scaler} "
                  f"(dim={self.scaler_mean.shape[0]})")

    def _infer(self, obs: np.ndarray) -> int:
        """
        Corre un forward pass de la política y retorna el índice de vista.
        Si la política no está disponible, retorna acción aleatoria.
        Maneja automáticamente modelos v2 (obs_dim=3024) y v3 (obs_dim=3456).
        """
        if self.session is None:
            return int(np.random.randint(0, NUM_CANDIDATES))

        # Recortar obs al tamaño que espera el modelo (v2: 3024, v3: 3456)
        obs_in = obs[:self._policy_input_dim]
        mean_in = self.scaler_mean[:self._policy_input_dim]
        std_in  = self.scaler_std[:self._policy_input_dim]

        # Normalizar con RunningStandardScaler
        obs_norm = (obs_in - mean_in) / (std_in + 1e-8)
        obs_norm = obs_norm.astype(np.float32).reshape(1, -1)

        # Inferencia ONNX (devuelve logits/media de la Gaussiana)
        output = self.session.run(None, {"observations": obs_norm})[0]  # (1, 432)
        return int(np.argmax(output[0]))

    # ── GetRLE proxy ──────────────────────────────────────────────────────── #

    def _start_getrle_proxy(self, num_envs: int):
        proxy_path = os.path.abspath(self.args.getrle_proxy)
        if not os.path.exists(proxy_path):
            print(f"[GetRLE] Proxy no encontrado: {proxy_path}")
            return

        ws_lib  = ("/home/fondecyt/workspaces/octree/active-vision/install"
                   "/semantic_octomap_interfaces/lib")
        ws_site = ws_lib + "/python3.12/site-packages"
        env = os.environ.copy()
        env["RMW_IMPLEMENTATION"] = "rmw_cyclonedds_cpp"
        ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{ws_lib}:{ld}:/opt/ros/jazzy/lib"
        pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{ws_site}:{pp}:/opt/ros/jazzy/lib/python3.12/site-packages"

        self._getrle_proc = subprocess.Popen(
            ["/usr/bin/python3", proxy_path, str(num_envs)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=env,
        )

        def _pipe_stderr(proc):
            for line in proc.stderr:
                msg = line.decode(errors="replace").rstrip()
                if "ready" in msg:
                    self._getrle_ready = True
                print(f"[getrle-proxy] {msg}")

        threading.Thread(target=_pipe_stderr, args=(self._getrle_proc,), daemon=True).start()

        print("[GetRLE] Esperando proxy (semantic_octomap debe estar corriendo)...")
        for _ in range(45):
            if self._getrle_ready:
                print("[GetRLE] Proxy listo")
                return
            time.sleep(1.0)
        print("[GetRLE] Timeout esperando proxy — continuando sin octree semántico")

    def _query_getrle(self, lidar_pos: np.ndarray) -> np.ndarray:
        """
        Consulta el octree semántico para la posición actual del LiDAR.
        Retorna array (NUM_CANDIDATES × NUM_CHANNELS,) = 3024 floats.
        """
        zeros = np.zeros(SEMANTIC_DIM, dtype=np.float32)

        if self._getrle_proc is None or not self._getrle_ready:
            return zeros

        # Protocolo idéntico a getrle_proxy.py (big-endian)
        # Send: uint32(1) + (3 + 432×3) floats → 1299 floats
        n_floats = 3 + NUM_CANDIDATES * 3
        batch = np.zeros((1, n_floats), dtype=">f4")

        # Origen = posición actual del LiDAR en world frame
        batch[0, :3] = lidar_pos.astype(np.float32)

        # Candidatos en world frame = cylinder_positions + plant_pos_world
        candidates_world = (self.cylinder_positions + self.plant_pos_world).astype(np.float32)
        batch[0, 3:] = candidates_world.flatten()

        payload = struct.pack("!I", 1) + batch.tobytes()

        try:
            with self._getrle_lock:
                self._getrle_proc.stdin.write(payload)
                self._getrle_proc.stdin.flush()
                expected = SEMANTIC_DIM * 4
                raw = b""
                while len(raw) < expected:
                    chunk = self._getrle_proc.stdout.read(expected - len(raw))
                    if not chunk:
                        raise EOFError("proxy stdout closed")
                    raw += chunk
        except Exception as e:
            print(f"[GetRLE] Error de comunicación: {e}")
            return zeros

        hist = np.frombuffer(raw, dtype=">f4").astype(np.float32)
        return hist  # shape: (NUM_CANDIDATES * NUM_CHANNELS,) = 3024

    # ── MoveIt2 ───────────────────────────────────────────────────────────── #

    def _init_moveit(self):
        if not MOVEIT_AVAILABLE:
            print("[MoveIt2] Librerías no disponibles")
            return
        try:
            xacro_path = os.path.join(
                get_package_share_directory("so_arm_100_moveit_config"),
                "config", "so_arm_100.urdf.xacro",
            )
            moveit_config = (
                MoveItConfigsBuilder("so_arm_100", package_name="so_arm_100_moveit_config")
                .robot_description(
                    file_path=xacro_path,
                    mappings={"use_fake_hardware": "false"},
                )
                .robot_description_semantic()
                .robot_description_kinematics()
                .planning_pipelines(pipelines=["ompl"])
                .joint_limits()
                .trajectory_execution(
                    file_path="config/moveit_controllers.yaml",
                    moveit_manage_controllers=False,
                )
                .moveit_cpp(
                    file_path=os.path.join(
                        get_package_share_directory("so_arm_100_moveit_config"),
                        "config", "moveit_py_config.yaml",
                    )
                )
                .to_moveit_configs()
            )
            # Aumentar timeout KDL (default 0.005s insuficiente)
            cfg = moveit_config.to_dict()
            cfg.setdefault("arm", {})["kinematics_solver_timeout"] = 0.1

            self._moveit = MoveItPy(
                node_name="nbv_controller_moveit",
                config_dict=cfg,
                remappings={"joint_states": "/joint_states"},
            )
            self._arm = self._moveit.get_planning_component(PLANNING_GROUP)
            self._plan_params = MultiPipelinePlanRequestParameters(
                self._moveit, ["ompl_rrtc"]
            )
            print("[MoveIt2] SO-100 inicializado OK")
        except Exception as e:
            print(f"[MoveIt2] Error de inicialización: {e}")
            self._moveit = None
            self._arm = None

    def _move_to_viewpoint(self, pos_world: np.ndarray, quat_wxyz: np.ndarray) -> bool:
        """
        Mueve el SO-100 a la config de juntas más cercana al viewpoint.
        Usa joint-space goal directamente: el mapper FK ya entrega la config de
        juntas alcanzable, así que el IK cartesiano (que siempre falla con
        GOAL_STATE_INVALID por la orientación arbitraria) es innecesario.
        """
        if self.args.sim:
            print(f"  [SIM] Movería a: pos={pos_world.round(3)}")
            time.sleep(0.5)
            return True

        if self._moveit is None or self._arm is None:
            print("  [AVISO] MoveIt2 no disponible")
            return False

        # pos_world ya está en frame base_link (plant_pos_world fue sumado en cylinder_grid)
        q_joints, dist = nearest_so100_config(pos_world, self._so100_configs)
        print(f"  Config más cercana: dist={dist*1e3:.0f}mm, "
              f"rot={np.degrees(q_joints[0]):.0f}° pitch={np.degrees(q_joints[1]):.0f}°")

        try:
            goal_state = RobotState(self._moveit.get_robot_model())
            goal_state.set_joint_group_positions(PLANNING_GROUP, q_joints)
            goal_state.update()
            self._arm.set_start_state_to_current_state()
            self._arm.set_goal_state(robot_state=goal_state)
            plan = self._arm.plan(multi_plan_parameters=self._plan_params)
            if plan:
                self._moveit.execute(plan.trajectory, controllers=[])
                time.sleep(self.args.scan_wait)
                return True
            print("  Planning falló (joint-space)")
            return False
        except Exception as e:
            print(f"  [MoveIt2] Error: {e}")
            return False

    # ── ROS2 publishers ───────────────────────────────────────────────────── #

    def _init_ros(self):
        if not ROS_AVAILABLE:
            return
        try:
            if not rclpy.ok():
                rclpy.init()
            self._ros_node       = rclpy.create_node("nbv_controller")
            self._pub_viewpoint  = self._ros_node.create_publisher(Int32,   "/nbv/current_viewpoint", 10)
            self._pub_coverage   = self._ros_node.create_publisher(Float32, "/nbv/coverage_steps",    10)
            self._pub_status     = self._ros_node.create_publisher(String,  "/nbv/status",            10)
            print("[ROS2] Publicadores creados")
        except Exception as e:
            print(f"[ROS2] Error: {e}")

    def _publish_status(self, viewpoint_idx: int, coverage: float, msg: str):
        if self._ros_node is None:
            return
        try:
            v_msg = Int32();   v_msg.data = viewpoint_idx
            c_msg = Float32(); c_msg.data = float(coverage)
            s_msg = String();  s_msg.data = msg
            self._pub_viewpoint.publish(v_msg)
            self._pub_coverage.publish(c_msg)
            self._pub_status.publish(s_msg)
        except Exception:
            pass

    # ── Loop principal ────────────────────────────────────────────────────── #

    def _build_observation(self, lidar_pos: np.ndarray) -> np.ndarray:
        """Construye el vector de observación de 3456 dims."""
        # 1. Semántico desde octree (3024 dims)
        semantic = self._query_getrle(lidar_pos)

        # 2. Visited mask (432 dims binario)
        visited_mask = np.zeros(NUM_CANDIDATES, dtype=np.float32)
        for idx in self.visited:
            visited_mask[idx] = 1.0

        return np.concatenate([semantic, visited_mask])

    def run(self):
        print(f"\n{'='*60}")
        print(f"NBV Controller — max_steps={self.args.max_steps}")
        print(f"Planta en world frame: {self.plant_pos_world}")
        print(f"{'='*60}\n")

        # Posición inicial del LiDAR (antes del primer movimiento)
        lidar_pos = self.plant_pos_world + np.array([self.args.radius, 0.0, self.args.height_max / 2.0])

        for step in range(self.args.max_steps):
            self.step = step
            print(f"\n[Step {step+1}/{self.args.max_steps}]")

            # 1. Observación
            obs = self._build_observation(lidar_pos)

            # 2. Inferencia
            action_idx = self._infer(obs)
            print(f"  Política → vista {action_idx}")

            # 3. Posición y orientación
            pos_world, quat = viewpoint_to_pose(action_idx, self.cylinder_positions, self.plant_pos_world)
            print(f"  Posición: {pos_world.round(3)} m")
            print(f"  Quaternion [w,x,y,z]: {quat.round(4)}")

            # 4. Mover
            ok = self._move_to_viewpoint(pos_world, quat)
            if not ok:
                print(f"  [AVISO] Movimiento fallido — saltando este paso")
                continue

            # Actualizar posición del LiDAR tras movimiento
            lidar_pos = pos_world.copy()

            # 5. Actualizar estado
            was_visited = action_idx in self.visited
            self.visited.add(action_idx)

            status = "REVISITA" if was_visited else "NUEVA VISTA"
            print(f"  {status} | Posiciones visitadas: {len(self.visited)}/{NUM_CANDIDATES}")

            self._publish_status(action_idx, len(self.visited) / NUM_CANDIDATES, status)

            # 6. Esperar LiDAR (el octree necesita tiempo para integrar)
            time.sleep(self.args.scan_wait)

        print(f"\n{'='*60}")
        print(f"NBV completado: {len(self.visited)} posiciones visitadas en {self.step+1} pasos")
        print(f"{'='*60}")

    def shutdown(self):
        if self._getrle_proc:
            self._getrle_proc.stdin.close()
            self._getrle_proc.wait()
        if self._ros_node:
            self._ros_node.destroy_node()


# ── Entrada ──────────────────────────────────────────────────────────────── #

def parse_args():
    p = argparse.ArgumentParser(description="NBV Controller para SO-101")
    p.add_argument("--sim",         action="store_true",
                   help="Modo simulación: no mueve el robot, imprime las acciones")
    p.add_argument("--no_ros",      action="store_true",
                   help="No inicializar ROS2 (para debugging)")
    p.add_argument("--policy",      type=str, default=DEFAULT_POLICY_ONNX)
    p.add_argument("--scaler",      type=str, default=DEFAULT_SCALER_NPZ)
    p.add_argument("--getrle_proxy",type=str, default=DEFAULT_GETRLE_PROXY)
    p.add_argument("--plant_pos",   nargs=3, type=float, default=[0.5, 0.0, 0.0],
                   metavar=("X", "Y", "Z"),
                   help="Posición de la planta en frame world del robot [m]. "
                        "CALIBRAR antes del primer uso.")
    p.add_argument("--radius",      type=float, default=0.35,
                   help="Radio del cilindro de vistas [m]. "
                        "SO-101 real: ~0.35m (workspace R=0.32-0.47m). "
                        "Sim entrenamiento: 2.0m.")
    p.add_argument("--height_max",  type=float, default=0.21,
                   help="Altura máxima del cilindro [m]. "
                        "SO-101 real: ~0.21m (lift=15°→z≈0.21m). "
                        "Sim entrenamiento: 3.5m.")
    p.add_argument("--n_heights",   type=int,   default=12)
    p.add_argument("--max_steps",   type=int,   default=25)
    p.add_argument("--scan_wait",   type=float, default=2.0,
                   help="Segundos de espera tras cada movimiento para que el LiDAR escanee.")
    p.add_argument("--num_envs",    type=int,   default=1,
                   help="Número de instancias del octree (siempre 1 en real)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.sim:
        print("\n[MODO SIMULACIÓN — sin movimiento real del robot]\n")

    controller = NBVController(args)
    try:
        controller.run()
    except KeyboardInterrupt:
        print("\nInterrumpido por usuario")
    finally:
        controller.shutdown()
