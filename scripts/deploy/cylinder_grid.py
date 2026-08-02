#!/usr/bin/env python3
"""
Utilidades de la grilla cilíndrica NBV.

Módulo independiente de Isaac Lab — solo numpy.
Reutiliza la misma lógica de nbv_ppo_env.py para garantizar
que los índices de posición en deployment corresponden a los del entrenamiento.
"""

import numpy as np


# Parámetros v3 (deben coincidir exactamente con el entrenamiento)
DEFAULT_RADIUS      = 2.0    # metros — radio del cilindro
DEFAULT_HEIGHT_MAX  = 3.5    # metros — altura máxima
DEFAULT_N_HEIGHTS   = 12     # niveles de altura
DEFAULT_N_POSITIONS = 432    # total candidatos = 36 ángulos × 12 alturas

# Offset de la planta en frame de entrenamiento (env-local)
# En real: reemplazar por la posición de la planta en frame world del robot
PLANT_OFFSET_SIM = np.array([0.0, 3.5, 0.0], dtype=np.float32)


def generate_cylinder_positions(
    radius: float = DEFAULT_RADIUS,
    height_max: float = DEFAULT_HEIGHT_MAX,
    n_heights: int = DEFAULT_N_HEIGHTS,
    n_positions: int = DEFAULT_N_POSITIONS,
    plant_offset: np.ndarray = None,
    arc: float = 2 * np.pi,
    zmin: float = 0.1,
    arc_center: float = 0.0,
) -> np.ndarray:
    """
    Genera la grilla cilíndrica de candidatos NBV.

    Retorna array (n_positions, 3) con coordenadas XYZ en frame de la planta.
    Mismo algoritmo que NbvPpoEnv._generate_cylinder_positions() — incluye
    soporte de SEMICILINDRO (arc<2π, centrado en +x) y zmin, requeridos por
    el deployment-native (arc=π, zmin=0.02).

    Para deployment real: pasar plant_offset = posición de la planta en
    frame world del robot (en metros).
    """
    if plant_offset is None:
        plant_offset = PLANT_OFFSET_SIM

    n_z     = n_heights
    n_theta = int(np.ceil(n_positions / n_z))
    if arc >= 2 * np.pi - 1e-6:
        # Cilindro completo (histórico): sin duplicar 0/2π.
        thetas = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    else:
        # Semicilindro (deployment): arco parcial centrado en +x, extremos incluidos.
        thetas = np.linspace(-arc / 2.0, arc / 2.0, n_theta, endpoint=True)
    zs      = np.linspace(zmin, height_max, n_z)

    pairs = np.array([[t, z] for t in thetas for z in zs], dtype=np.float32)
    if len(pairs) > n_positions:
        pairs = pairs[:n_positions]
    elif len(pairs) < n_positions:
        extra = pairs[np.random.choice(len(pairs), n_positions - len(pairs), replace=True)]
        pairs = np.vstack([pairs, extra])

    theta_arr = pairs[:, 0]
    z_arr     = pairs[:, 1]

    # arc_center rota el arco completo (0 = centrado en +x, deployment histórico;
    # π/2 = centrado en +y, p.ej. para que el semicilindro mire hacia el brazo).
    positions = np.zeros((n_positions, 3), dtype=np.float32)
    positions[:, 0] = radius * np.cos(theta_arr + arc_center) + float(plant_offset[0])
    positions[:, 1] = radius * np.sin(theta_arr + arc_center) + float(plant_offset[1])
    positions[:, 2] = z_arr  +                                  float(plant_offset[2])

    return positions


def compute_look_at_quat(direction: np.ndarray) -> np.ndarray:
    """
    Cuaternión mínimo-rotación desde +X hacia `direction`.
    Retorna [w, x, y, z] normalizado.

    Mismo algoritmo que NbvPpoEnv._compute_look_at_quat().
    """
    direction = direction / (np.linalg.norm(direction) + 1e-8)
    forward   = np.array([1.0, 0.0, 0.0])
    cross     = np.cross(forward, direction)
    dot       = float(np.dot(forward, direction))

    if np.linalg.norm(cross) < 1e-6:
        if dot > 0:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        else:
            return np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)

    cross_norm = np.linalg.norm(cross)
    w          = np.sqrt((1.0 + dot) / 2.0)
    xyz_mag    = np.sqrt(max(0.0, (1.0 - dot) / 2.0))
    xyz        = cross / cross_norm * xyz_mag
    return np.array([w, xyz[0], xyz[1], xyz[2]], dtype=np.float64)


def viewpoint_to_pose(
    idx: int,
    cylinder_positions: np.ndarray,
    plant_pos_world: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convierte un índice de vista al par (posición_world, quaternion).

    Args:
        idx:                 índice 0-431 del candidato elegido por la política
        cylinder_positions:  array (432, 3) en frame de la planta (del generador)
        plant_pos_world:     posición de la planta en frame world del robot [x, y, z]

    Returns:
        pos_world:  [x, y, z] en frame world del robot (metros)
        quat:       [w, x, y, z] orientación (LiDAR apunta hacia la planta)

    NOTA: cylinder_positions ya incluye el plant_offset de entrenamiento.
    Al llamar generate_cylinder_positions() con plant_offset=np.zeros(3),
    los XYZ son relativos al centro de la planta → sumar plant_pos_world aquí.
    """
    pos_local = cylinder_positions[idx].astype(np.float64)
    pos_world = pos_local + plant_pos_world.astype(np.float64)

    plant_world = np.array(plant_pos_world, dtype=np.float64)
    direction   = plant_world - pos_world
    quat        = compute_look_at_quat(direction)

    return pos_world, quat


def print_grid_summary(cylinder_positions: np.ndarray) -> None:
    """Imprime resumen de la grilla para verificación."""
    print(f"Grilla cilíndrica: {len(cylinder_positions)} candidatos")
    print(f"  X: [{cylinder_positions[:,0].min():.3f}, {cylinder_positions[:,0].max():.3f}] m")
    print(f"  Y: [{cylinder_positions[:,1].min():.3f}, {cylinder_positions[:,1].max():.3f}] m")
    print(f"  Z: [{cylinder_positions[:,2].min():.3f}, {cylinder_positions[:,2].max():.3f}] m")
    r = np.sqrt((cylinder_positions[:,0] - cylinder_positions[:,0].mean())**2 +
                (cylinder_positions[:,1] - cylinder_positions[:,1].mean())**2)
    print(f"  Radio efectivo: {r.mean():.3f} m")


if __name__ == "__main__":
    pos = generate_cylinder_positions()
    print_grid_summary(pos)
    # Verificar que el índice 0 coincide con el del entrenamiento
    # Pos local [2. 3.5 0.1] + env_origin_sim_env0 ≈ [6,-6,0] → [8.0,-2.5,0.1] en world sim
    print(f"\nPos 0 (frame planta): {pos[0]}  (esperado: [2. 3.5 0.1])")
