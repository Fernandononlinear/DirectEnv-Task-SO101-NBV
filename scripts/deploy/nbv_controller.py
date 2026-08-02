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

def fk_so100_full(q):
    """FK SO-100: q=[Shoulder_Rotation, Shoulder_Pitch, Elbow, Wrist_Pitch, Wrist_Roll].
    Retorna (xyz, R) del End_Effector en frame base_link (posición y rotación 3x3)."""
    def _J(R, qi): m = np.eye(4); m[:3,:3] = R(qi); return m
    T = (
        _T([0,-0.0452,0.0165],[np.pi/2,0,0]) @ _J(_Ry,-q[0])
        @ _T([0,0.1025,0.0306],[0,0,0])       @ _J(_Rx, q[1])
        @ _T([0,0.11257,0.028],[0,0,0])        @ _J(_Rx, q[2])
        @ _T([0,0.0052,0.1349],[-np.pi/2,0,0])@ _J(_Rx, q[3])
        @ _T([0,-0.0601,0],[0,np.pi/2,0])     @ _J(_Ry, q[4])
        @ _T([0,-0.09,0],[0,0,0])
    )
    return T[:3,3], T[:3,:3]


def fk_so100(q):
    return fk_so100_full(q)[0]


def build_so100_joint_grid(plant_pos, n_rotations: int = 19, n_pitches: int = 19,
                           n_elbows: int = 13, wrist_roll: float = 0.0,
                           fov_deg: float = 70.0):
    """
    Pre-computa una grilla DENSA de configuraciones alcanzables por el SO-100 que
    ven la planta. Muestrea (Shoulder_Rotation, Shoulder_Pitch, Elbow) en todo su
    rango y, para cada celda, elige el Wrist_Pitch que mejor centra el sensor; la
    config se conserva si la planta cae dentro del FOV del LiDAR (±fov_deg), NO si
    apunta perfecto. Esto es clave: el D1-R tiene 140° de FOV, así que basta que la
    planta esté en el campo, no en el centro → cobertura casi total del cilindro de
    viewpoints (incl. alturas altas), a diferencia de la grilla vieja (elbow=-sp +
    apuntado perfecto) que solo alcanzaba una banda baja.

    Retorna lista de (xyz_base_link, q_joints). Ver §14 bitácora (destraba reachability).
    """
    plant = np.asarray(plant_pos, dtype=np.float64)
    dotmin = float(np.cos(np.radians(fov_deg)))
    # Margen a los límites de junta: el servo real SE PASA un poco de lo comandado
    # (p.ej. Elbow 1.5 → 1.51) → MoveIt aborta con 'Start state out of bounds' y se
    # atasca. Muestrear DENTRO del límite evita que se pase.
    M = 0.06
    el_lo, el_hi = SO100_JOINT_LIMITS["Elbow"]
    rots = np.linspace(np.radians(-90), np.radians(90), n_rotations)
    sps  = np.linspace(-1.6, 1.6, n_pitches)
    els  = np.linspace(el_lo + M, el_hi - M, n_elbows)
    wp_lo, wp_hi = SO100_JOINT_LIMITS["Wrist_Pitch"]
    wp_range = np.linspace(max(wp_lo + M, -1.6), min(wp_hi - M, 1.6), 17)
    configs = []
    for rot in rots:
        for sp in sps:
            for el in els:
                best = (-2.0, 0.0, None)  # (dot, wp, xyz)
                for wp in wp_range:
                    xyz, R = fk_so100_full([rot, sp, el, wp, 0.0])
                    d = plant - xyz
                    nd = np.linalg.norm(d)
                    if nd < 1e-6:
                        continue
                    dot = float(np.dot(-R[:, 1], d / nd))   # eje óptico (-Y_EE)
                    if dot > best[0]:
                        best = (dot, float(wp), xyz.copy())
                if best[0] > dotmin:                        # planta dentro del FOV
                    q = [float(rot), float(sp), float(el), best[1], float(wrist_roll)]
                    configs.append((best[2], q))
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
        self._sweep       = None      # barrido precomputado para fixed/gt

        # Grilla cilíndrica (misma que entrenamiento, excepto si se ajusta)
        self.plant_pos_world = np.array(args.plant_pos, dtype=np.float64)
        self.cylinder_positions = generate_cylinder_positions(
            radius=args.radius,
            height_max=args.height_max,
            n_heights=args.n_heights,
            n_positions=NUM_CANDIDATES,
            plant_offset=np.zeros(3),   # offset=0 aquí; se suma plant_pos_world en viewpoint_to_pose
            arc=args.arc,
            zmin=args.zmin,
            arc_center=args.arc_center,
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
        self._so100_configs = build_so100_joint_grid(
            self.plant_pos_world, wrist_roll=args.wrist_roll)
        print(f"[SO-100] Grilla de juntas: {len(self._so100_configs)} configs reachables")

        # MoveIt2
        self._moveit = None
        self._arm = None
        self._plan_params = None
        if not args.sim and MOVEIT_AVAILABLE:
            self._init_moveit()

        # ROS2 publishers (estado y diagnóstico) + captura del octree
        self._ros_node = None
        self._pub_viewpoint  = None
        self._pub_coverage   = None
        self._pub_status     = None
        self._latest_markers = None
        self._latest_octomap = None
        self._cap_node = None
        if ROS_AVAILABLE and not args.no_ros:
            self._init_ros()

        # Carpeta de la corrida + nodo dedicado que captura el mapa del octree
        self.run_dir = None
        self._bag_proc = None
        if not getattr(args, "no_save", False):
            self._setup_run_dir()
            self._start_capture_node()

    # ── Guardado de la corrida (nube acumulada + octree) ──────────────────── #

    def _start_bag(self):
        """Graba un rosbag de los topics del octree + TF + modelo durante la corrida.
        Replay + RViz → se ve EXACTAMENTE como RViz (cubos de voxel, no el scatter)."""
        if self.run_dir is None or not getattr(self.args, "record_bag", False):
            return
        import subprocess
        bagdir = os.path.join(self.run_dir, "rosbag")
        # Set COMPLETO para poder iterar/extraer offline:
        #  - brazo:      /tf /tf_static /robot_description /joint_states
        #  - eventos NBV:/nbv/status (NUEVA VISTA/REVISITA) /nbv/current_viewpoint
        #                /nbv/coverage_steps  → CUÁNDO y a QUÉ vista para → segmentar
        #  - LiDAR crudo:/iv_points  → re-procesar (crop/segmentación) offline
        #  - nubes:      /nbv/plant_pointcloud (base_link, pre-PTv3)
        #                /nbv/semantic_pointcloud_0 (segmentada) → nube por vista
        #  - octree:     /semantic_octomap_0/semantic_markers (cubos) + octomap_full
        topics = (self.args.bag_topics.split() if self.args.bag_topics else [
            "/tf", "/tf_static", "/robot_description", "/joint_states",
            "/nbv/status", "/nbv/current_viewpoint", "/nbv/coverage_steps",
            "/iv_points",
            "/nbv/plant_pointcloud", "/nbv/semantic_pointcloud_0",
            "/semantic_octomap_0/semantic_markers",
            "/semantic_octomap_0/octomap_full"])
        try:
            self._bag_proc = subprocess.Popen(
                ["ros2", "bag", "record", "-o", bagdir] + topics,
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.STDOUT)
            print(f"[BAG] Grabando rosbag → {bagdir}")
        except Exception as e:
            print(f"[BAG] No se pudo iniciar la grabación: {e}")
            self._bag_proc = None

    def _stop_bag(self):
        if self._bag_proc is None:
            return
        import signal
        try:
            self._bag_proc.send_signal(signal.SIGINT)   # cierre LIMPIO del bag
            self._bag_proc.wait(timeout=10)
            print(f"[BAG] rosbag cerrado → {os.path.join(self.run_dir, 'rosbag')}")
        except Exception:
            try:
                self._bag_proc.kill()
            except Exception:
                pass
        self._bag_proc = None

    def _setup_run_dir(self):
        import datetime
        name = (self.args.run_name or "").strip() or \
            datetime.datetime.now().strftime("run_%Y%m%d_%H%M%S")
        base = self.args.save_dir
        if not os.path.isabs(base):
            base = os.path.join(os.path.dirname(__file__), "..", "..", base)
        self.run_dir = os.path.abspath(os.path.join(base, name))
        os.makedirs(self.run_dir, exist_ok=True)
        print(f"[SAVE] Corrida → {self.run_dir}")

    def _reset_octree(self):
        """Llama al servicio reset_octomap del octree para empezar con mapa limpio.
        El octree procesa el reset aunque el ack tarde (está ocupado con nubes), así
        que NO exigimos que el future complete: disparamos y damos un margen."""
        if not ROS_AVAILABLE:
            return
        try:
            from std_srvs.srv import Empty
            node = rclpy.create_node("nbv_reset")
            cli = node.create_client(Empty, self.args.reset_service)
            if not cli.wait_for_service(timeout_sec=5.0):
                print(f"[RESET] Servicio {self.args.reset_service} no disponible — omito reset")
                node.destroy_node()
                return
            cli.call_async(Empty.Request())
            t0 = time.time()
            while time.time() - t0 < 2.0:        # margen para que el servidor lo procese
                rclpy.spin_once(node, timeout_sec=0.1)
            print(f"[RESET] Octree reseteado ({self.args.reset_service})")
            node.destroy_node()
        except Exception as e:
            print(f"[RESET] Error: {e}")

    def _start_capture_node(self):
        """Nodo dedicado (hilo propio) que mantiene el último mapa del octree.
        Un nodo persistente con su PROPIO executor en background es robusto: no
        recrea nodos por captura (evita latencia de descubrimiento DDS que hacía
        fallar vistas) y no depende de spinear el nodo del controlador (que el
        executor de MoveItPy bloquea)."""
        if not ROS_AVAILABLE:
            return
        try:
            import threading
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.qos import QoSProfile, DurabilityPolicy, HistoryPolicy
            from visualization_msgs.msg import MarkerArray
            if not rclpy.ok():
                rclpy.init()
            self._cap_node = rclpy.create_node("nbv_capture")
            qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             history=HistoryPolicy.KEEP_LAST)
            self._cap_node.create_subscription(
                MarkerArray, self.args.markers_topic,
                lambda m: setattr(self, "_latest_markers", m), qos)
            try:
                from octomap_msgs.msg import Octomap
                self._cap_node.create_subscription(
                    Octomap, self.args.octomap_topic,
                    lambda m: setattr(self, "_latest_octomap", m), qos)
            except Exception as e:
                print(f"[SAVE] octomap_msgs no disponible (se omite octree crudo): {e}")
            self._cap_exec = SingleThreadedExecutor()
            self._cap_exec.add_node(self._cap_node)
            self._cap_thread = threading.Thread(target=self._cap_exec.spin, daemon=True)
            self._cap_thread.start()
            print("[SAVE] Nodo de captura del octree iniciado (hilo dedicado)")
        except Exception as e:
            print(f"[SAVE] No se pudo iniciar el nodo de captura: {e}")
            self._cap_node = None

    def _accumulated_points(self):
        """(pts Nx3, rgb Nx3 uint8) del último MarkerArray del octree (o None)."""
        if getattr(self, "_cap_node", None) is None:
            return None, None
        t0 = time.time()                          # esperar el mapa (lo mantiene el hilo)
        while self._latest_markers is None and time.time() - t0 < 3.0:
            time.sleep(0.1)
        ma = self._latest_markers
        if ma is None:
            return None, None
        pts, cols = [], []
        for m in ma.markers:
            if m.action != 0:                    # solo ADD
                continue
            if m.points:
                for i, p in enumerate(m.points):
                    c = m.colors[i] if (m.colors and i < len(m.colors)) else m.color
                    pts.append((p.x, p.y, p.z))
                    cols.append((int(c.r * 255), int(c.g * 255), int(c.b * 255)))
            else:
                p, c = m.pose.position, m.color
                pts.append((p.x, p.y, p.z))
                cols.append((int(c.r * 255), int(c.g * 255), int(c.b * 255)))
        if not pts:
            return None, None
        return np.asarray(pts, dtype=np.float32), np.asarray(cols, dtype=np.uint8)

    @staticmethod
    def _save_ply(path, pts, rgb):
        with open(path, "w") as f:
            f.write("ply\nformat ascii 1.0\n")
            f.write(f"element vertex {len(pts)}\n")
            f.write("property float x\nproperty float y\nproperty float z\n")
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
            f.write("end_header\n")
            for (x, y, z), (r, g, b) in zip(pts, rgb):
                f.write(f"{x:.5f} {y:.5f} {z:.5f} {r} {g} {b}\n")

    def _save_view(self, step):
        """Guarda la nube acumulada del octree tras la vista `step`."""
        if self.run_dir is None:
            return
        pts, rgb = self._accumulated_points()
        if pts is None:
            print(f"[SAVE] vista {step+1}: octree sin puntos (¿markers en {self.args.markers_topic}?)")
            return
        path = os.path.join(self.run_dir, f"view_{step+1:02d}.ply")
        self._save_ply(path, pts, rgb)
        print(f"[SAVE] {os.path.basename(path)}  ({len(pts)} pts acumulados)")

    def _save_final(self):
        """Guarda la nube acumulada final + el octree crudo completo."""
        if self.run_dir is None:
            return
        pts, rgb = self._accumulated_points()
        if pts is not None:
            self._save_ply(os.path.join(self.run_dir, "octree_full.ply"), pts, rgb)
            print(f"[SAVE] octree_full.ply ({len(pts)} pts)")
        # octomap crudo (octomap_msgs/Octomap) → bytes + metadatos para recargarlo
        t0 = time.time()
        while self._latest_octomap is None and time.time() - t0 < 4.0:
            time.sleep(0.1)
        om = self._latest_octomap
        if om is not None:
            with open(os.path.join(self.run_dir, "octomap_full.bin"), "wb") as f:
                f.write(bytes(om.data))
            with open(os.path.join(self.run_dir, "octomap_full.meta.txt"), "w") as f:
                f.write(f"id: {om.id}\nbinary: {om.binary}\n"
                        f"resolution: {om.resolution}\nframe_id: {om.header.frame_id}\n")
            print(f"[SAVE] octomap_full.bin (+meta, res={om.resolution})")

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
        q = output[0]
        # Enmascarar acciones ya visitadas: con obs semántica degenerada (sim2real,
        # p.ej. PTv3 clasifica la planta sintética como Soil) el visited_mask de la
        # política no basta y el argmax se queda pegado. Forzar exploración excluyendo
        # las visitadas. Default off (deployment con percepción rica no lo necesita).
        if getattr(self.args, "mask_visited", False) and len(self.visited) < NUM_CANDIDATES:
            q = np.array(q, dtype=np.float64, copy=True)
            for idx in self.visited:
                if 0 <= idx < len(q):
                    q[idx] = -np.inf
        return int(np.argmax(q))

    # ── GetRLE proxy ──────────────────────────────────────────────────────── #

    def _start_getrle_proxy(self, num_envs: int):
        proxy_path = os.path.abspath(self.args.getrle_proxy)
        if not os.path.exists(proxy_path):
            print(f"[GetRLE] Proxy no encontrado: {proxy_path}")
            return

        octree_ws = os.environ.get(
            "NBV_OCTREE_WS", os.path.expanduser("~/workspaces/octree/active-vision")
        )
        ws_lib  = os.path.join(
            octree_ws, "install", "semantic_octomap_interfaces", "lib"
        )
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

        # Protocolo v2 de getrle_proxy.py (big-endian):
        #   1B msg_type (0x00=QUERY) + 4B uint32 num_envs + (3 + 432×3) floats
        n_floats = 3 + NUM_CANDIDATES * 3
        batch = np.zeros((1, n_floats), dtype=">f4")

        # Origen = posición actual del LiDAR en world frame
        batch[0, :3] = lidar_pos.astype(np.float32)

        # Candidatos en world frame = cylinder_positions + plant_pos_world
        candidates_world = (self.cylinder_positions + self.plant_pos_world).astype(np.float32)
        batch[0, 3:] = candidates_world.flatten()

        MSG_QUERY = 0x00
        payload = struct.pack("B", MSG_QUERY) + struct.pack("!I", 1) + batch.tobytes()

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
            # Desactivar el monitor de octomap 3D de MoveIt: NBV usa su PROPIO
            # semantic_octomap, no el de MoveIt. Si no, MoveItPy intenta cargar el
            # plugin DepthImageOctomapUpdater (Kinect) de so_arm_100_moveit_config/
            # config/sensors_3d.yaml — ausente (moveit_ros_perception) — y el
            # occupancy_map_monitor arranca y falla con "Frame [base_link] does not
            # exist". Vaciar la lista de sensores evita ambos y no afecta la
            # planificación (que es joint-space; la colisión de la planta se añade
            # aparte vía _add_plant_collision).
            # OJO: NO poner cfg["sensors"] = [] — rclcpp rechaza una lista vacía
            # ("parameter_value_from failed ... No parameter value set") y MoveItPy
            # no inicializa. Hay que QUITAR las claves para que el monitor de octomap
            # ni se configure.
            for _k in ("sensors", "default_sensor", "kinect_depthimage",
                       "octomap_frame", "octomap_resolution", "max_range"):
                cfg.pop(_k, None)
            # Relajar tolerancia de inicio: el servo real no sostiene con 0.01 rad
            # de precisión → MoveIt rechazaba la trayectoria. 0.15 rad (~8.6°).
            cfg["trajectory_execution.allowed_start_tolerance"] = 0.15
            cfg.setdefault("trajectory_execution", {})["allowed_start_tolerance"] = 0.15
            # Permitir hasta ~0.25 rad fuera de límites en el estado inicial: en vez
            # de abortar, MoveIt clampa el start a los límites (el Elbow real roza +1.6
            # vs límite URDF 1.5). Clave para no bloquear la planificación.
            cfg["start_state_max_bounds_error"] = 0.25
            cfg.setdefault("ompl", {})["start_state_max_bounds_error"] = 0.25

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
            if self.args.plant_collision_radius > 0:
                self._add_plant_collision()
        except Exception as e:
            print(f"[MoveIt2] Error de inicialización: {e}")
            self._moveit = None
            self._arm = None

    def _add_plant_collision(self):
        """Añade un cilindro de colisión en la planta para que MoveIt lo evite."""
        try:
            from geometry_msgs.msg import Pose
            from moveit_msgs.msg import CollisionObject
            from shape_msgs.msg import SolidPrimitive
            r = float(self.args.plant_collision_radius)
            h = float(self.args.plant_collision_height)
            co = CollisionObject()
            co.header.frame_id = POSE_FRAME          # base_link
            co.id = "plant"
            cyl = SolidPrimitive()
            cyl.type = SolidPrimitive.CYLINDER
            cyl.dimensions = [h, r]                  # [altura, radio]
            pose = Pose()
            pose.position.x = float(self.plant_pos_world[0])
            pose.position.y = float(self.plant_pos_world[1])
            pose.position.z = float(self.plant_pos_world[2]) + h / 2.0  # base en plant_z
            pose.orientation.w = 1.0
            co.primitives = [cyl]
            co.primitive_poses = [pose]
            co.operation = CollisionObject.ADD
            psm = self._moveit.get_planning_scene_monitor()
            with psm.read_write() as scene:
                scene.apply_collision_object(co)
                scene.current_state.update()
            print(f"[MoveIt2] Cilindro de colisión de la planta añadido "
                  f"(r={r*100:.0f}cm, h={h*100:.0f}cm) en {self.plant_pos_world.round(2).tolist()}")
        except Exception as e:
            print(f"[MoveIt2] No se pudo añadir colisión de planta: {e}")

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

    def _prehome_direct(self):
        """
        Despliega el brazo a home comandando el arm_controller DIRECTAMENTE
        (/arm_controller/joint_trajectory), sin pasar por MoveIt. Necesario cuando
        el brazo arranca APARCADO/PLEGADO fuera de los límites del URDF (p.ej.
        Wrist_Pitch=-2.06, Elbow=1.62): MoveIt aborta con 'Start state out of bounds'
        y no puede ni siquiera planificar a home. El JointTrajectoryController no
        chequea límites URDF, así que puede sacar el brazo de esa pose. Tras esto,
        el estado inicial ya está dentro de límites y MoveIt planifica normal.
        Mismo mecanismo que scripts/deploy/move_to.py. Opt-in con --prehome.
        """
        if self.args.sim or not ROS_AVAILABLE:
            return
        try:
            from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
            from builtin_interfaces.msg import Duration
            if self._ros_node is None:
                if not rclpy.ok():
                    rclpy.init()
                self._ros_node = rclpy.create_node("nbv_controller")
            home_q = [float(x) for x in self.args.home_pose]
            dur = float(self.args.prehome_time)
            pub = self._ros_node.create_publisher(
                JointTrajectory, "/arm_controller/joint_trajectory", 10)
            print(f"\n[PREHOME] Desplegando a home {np.round(home_q, 3).tolist()} "
                  f"en {dur:.0f}s (directo, sin MoveIt)...")
            for _ in range(50):
                if pub.get_subscription_count() > 0:
                    break
                rclpy.spin_once(self._ros_node, timeout_sec=0.1)
            if pub.get_subscription_count() == 0:
                print("[PREHOME] Nadie suscrito a /arm_controller/joint_trajectory "
                      "(¿hardware.launch corriendo?) — omitiendo prehome")
                return
            traj = JointTrajectory()
            traj.joint_names = SO100_JOINT_NAMES
            pt = JointTrajectoryPoint()
            pt.positions = home_q
            pt.time_from_start = Duration(sec=int(dur), nanosec=int((dur % 1) * 1e9))
            traj.points = [pt]
            pub.publish(traj)
            # Esperar a que termine el movimiento (+1s de asentamiento)
            end = self._ros_node.get_clock().now().nanoseconds + int((dur + 1.5) * 1e9)
            while rclpy.ok() and self._ros_node.get_clock().now().nanoseconds < end:
                rclpy.spin_once(self._ros_node, timeout_sec=0.1)
            print("[PREHOME] Home directo completado — el estado inicial ya es válido.")
        except Exception as e:
            print(f"[PREHOME] Error: {e}")

    def _go_home(self):
        """Regresa el brazo a la pose home (todas las juntas a 0)."""
        if self.args.sim or self._moveit is None or self._arm is None:
            return
        home_q = [float(x) for x in self.args.home_pose]
        print(f"\n  → Volviendo a pose de reposo {np.round(home_q, 3).tolist()}...")
        try:
            goal_state = RobotState(self._moveit.get_robot_model())
            goal_state.set_joint_group_positions(PLANNING_GROUP, home_q)
            goal_state.update()
            self._arm.set_start_state_to_current_state()
            self._arm.set_goal_state(robot_state=goal_state)
            plan = self._arm.plan(multi_plan_parameters=self._plan_params)
            if plan:
                self._moveit.execute(plan.trajectory, controllers=[])
                time.sleep(1.0)
                print("  Home OK")
            else:
                print("  [AVISO] No se pudo planificar a home")
        except Exception as e:
            print(f"  [MoveIt2] Error yendo a home: {e}")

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
            # (La captura del octree para guardar usa nodos/suscripciones FRESCAS por
            #  captura en _capture_latched, aislados de MoveItPy.)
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

    def _select_action(self, step):
        """Selección de vista para los baselines (no-DDQN):
          - random: vista aleatoria NO visitada (baseline aleatorio).
          - fixed : barrido uniforme fijo de max_steps vistas (trayectoria fija).
          - gt    : barrido denso (max_steps alto) → recorre CASI TODAS = ground truth.
        """
        n = NUM_CANDIDATES
        if self.args.mode == "random":
            avail = [i for i in range(n) if i not in self.visited]
            return int(np.random.choice(avail if avail else list(range(n))))
        # fixed / gt: barrido determinista repartido por todo el cilindro
        if getattr(self, "_sweep", None) is None:
            self._sweep = np.unique(np.linspace(0, n - 1, self.args.max_steps, dtype=int))
        return int(self._sweep[step % len(self._sweep)])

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

        # Resetear el octree para que cada corrida tenga un mapa LIMPIO (si no, el
        # octree acumula sobre las corridas anteriores).
        if getattr(self.args, "reset_octree", False):
            self._reset_octree()

        # Arrancar la grabación del rosbag (antes de mover, para capturar todo).
        self._start_bag()

        # Desplegar a home (directo, sin MoveIt) si el brazo arranca fuera de
        # límites. Debe ir ANTES de cualquier planificación de MoveIt.
        if getattr(self.args, "prehome", False):
            self._prehome_direct()

        # Posición inicial del LiDAR (antes del primer movimiento)
        lidar_pos = self.plant_pos_world + np.array([self.args.radius, 0.0, self.args.height_max / 2.0])

        for step in range(self.args.max_steps):
            self.step = step
            print(f"\n[Step {step+1}/{self.args.max_steps}]")

            # 1-2. Elegir vista según el modo
            if self.args.mode == "ddqn":
                obs = self._build_observation(lidar_pos)
                action_idx = self._infer(obs)
                print(f"  DDQN → vista {action_idx}")
            else:
                action_idx = self._select_action(step)
                print(f"  [{self.args.mode}] → vista {action_idx}")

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

            # 7. Guardar la nube acumulada del octree tras esta vista
            self._save_view(step)

        # Volver a home al terminar + guardar octree completo + cerrar el rosbag
        self._go_home()
        self._save_final()
        self._stop_bag()

        print(f"\n{'='*60}")
        print(f"NBV completado: {len(self.visited)} posiciones visitadas en {self.step+1} pasos")
        if self.run_dir:
            print(f"Guardado en: {self.run_dir}")
        print(f"{'='*60}")

    def shutdown(self):
        self._stop_bag()
        if self._getrle_proc:
            self._getrle_proc.stdin.close()
            self._getrle_proc.wait()
        if getattr(self, "_cap_exec", None) is not None:
            try:
                self._cap_exec.shutdown()
                self._cap_node.destroy_node()
            except Exception:
                pass
        if self._ros_node:
            self._ros_node.destroy_node()


# ── Entrada ──────────────────────────────────────────────────────────────── #

def parse_args():
    p = argparse.ArgumentParser(description="NBV Controller para SO-101")
    p.add_argument("--sim",         action="store_true",
                   help="Modo simulación: no mueve el robot, imprime las acciones")
    p.add_argument("--no_ros",      action="store_true",
                   help="No inicializar ROS2 (para debugging)")
    p.add_argument("--mask_visited", action="store_true",
                   help="Excluye posiciones ya visitadas del argmax de la política. "
                        "Útil cuando la obs semántica es pobre (sim) y la política se "
                        "queda pegada revisitando. Fuerza cobertura de vistas nuevas.")
    p.add_argument("--mode", type=str, default="ddqn",
                   choices=["ddqn", "random", "fixed", "gt"],
                   help="Estrategia de selección de vista: ddqn (política), random "
                        "(aleatorio, baseline), fixed (barrido fijo, trayectoria), "
                        "gt (barrido denso = casi todas las vistas, ground truth). "
                        "Para gt usa --max_steps alto (p.ej. 60-100).")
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
    p.add_argument("--height_max",  type=float, default=0.25,
                   help="Altura máxima del cilindro [m]. Deployment-native: 0.25 "
                        "(nbv_cylinder_height del env con apply_deploy_scale).")
    p.add_argument("--zmin",        type=float, default=0.02,
                   help="Altura mínima del cilindro [m]. Deployment-native: 0.02.")
    p.add_argument("--arc",         type=float, default=3.141592653589793,
                   help="Arco azimutal [rad]. Deployment-native: π (semicilindro 180° frontal). "
                        "2π = cilindro completo (sim histórico).")
    p.add_argument("--arc_center",  type=float, default=0.0,
                   help="Rotación del arco azimutal [rad]. 0=+x (deployment); "
                        "π/2=+y (sim: semicilindro mirando al brazo).")
    p.add_argument("--wrist_roll",  type=float, default=0.0,
                   help="Wrist_Roll fijo en las configs de viewpoints [rad]. "
                        "1.591 deja el LiDAR horizontal (sim y real).")
    p.add_argument("--plant_collision_radius", type=float, default=0.0,
                   help="Radio [m] del cilindro de colisión de la planta en MoveIt "
                        "(0=desactivado). Sim: ~0.05. Debe ser < radius del cilindro de vistas.")
    p.add_argument("--plant_collision_height", type=float, default=0.25,
                   help="Altura [m] del cilindro de colisión de la planta.")
    p.add_argument("--n_heights",   type=int,   default=12)
    p.add_argument("--max_steps",   type=int,   default=25)
    p.add_argument("--scan_wait",   type=float, default=2.0,
                   help="Segundos de espera tras cada movimiento para que el LiDAR escanee.")
    p.add_argument("--home_pose",   nargs=5, type=float,
                   default=[0.0, 0.6, -0.6, 0.0, 0.0],
                   metavar=("ROT", "SP", "ELBOW", "WP", "WR"),
                   help="Pose de reposo [rad] a la que vuelve al terminar "
                        "(Shoulder_Rotation, Shoulder_Pitch, Elbow, Wrist_Pitch, Wrist_Roll). "
                        "Ajústala a una pose donde el soporte del LiDAR no choque. "
                        "Default eleva el antebrazo (sp=0.6, elbow=-0.6).")
    p.add_argument("--num_envs",    type=int,   default=1,
                   help="Número de instancias del octree (siempre 1 en real)")
    p.add_argument("--prehome",     action="store_true",
                   help="Al arrancar, desplegar el brazo a --home_pose comandando el "
                        "arm_controller DIRECTO (sin MoveIt). Úsalo cuando el brazo "
                        "arranca aparcado/plegado FUERA de límites URDF (MoveIt abortaría "
                        "con 'Start state out of bounds'). ⚠️ Movimiento real grande.")
    p.add_argument("--prehome_time", type=float, default=6.0,
                   help="Duración [s] del despliegue directo a home (--prehome). "
                        "Más alto = más lento y seguro.")
    # Guardado de la corrida
    p.add_argument("--save_dir", type=str, default="outputs/real_runs",
                   help="Carpeta base para las corridas (relativa a NBV_PPO o absoluta).")
    p.add_argument("--run_name", type=str, default="",
                   help="Nombre de la corrida (subcarpeta). Vacío = timestamp run_YYYYmmdd_HHMMSS.")
    p.add_argument("--markers_topic", type=str, default="/semantic_octomap_0/semantic_markers",
                   help="Topic MarkerArray del octree (nube acumulada semántica).")
    p.add_argument("--octomap_topic", type=str, default="/semantic_octomap_0/octomap_full",
                   help="Topic octomap_msgs/Octomap del octree completo.")
    p.add_argument("--no_save", action="store_true",
                   help="No guardar la nube acumulada ni el octree.")
    p.add_argument("--reset_octree", action="store_true",
                   help="Resetear el octree al inicio (mapa LIMPIO por corrida; si no, "
                        "el octree acumula sobre las corridas anteriores).")
    p.add_argument("--reset_service", type=str, default="/semantic_octomap_0/reset_octomap",
                   help="Servicio std_srvs/Empty para resetear el octree.")
    p.add_argument("--record_bag", action="store_true",
                   help="Grabar un rosbag (TF + modelo + octree + nubes) en la carpeta "
                        "de la corrida → replay en RViz se ve IGUAL que RViz.")
    p.add_argument("--bag_topics", type=str, default="",
                   help="Lista de topics a grabar (separados por espacio). Vacío = set "
                        "por defecto (tf, robot_description, semantic_markers, octomap, nubes).")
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
