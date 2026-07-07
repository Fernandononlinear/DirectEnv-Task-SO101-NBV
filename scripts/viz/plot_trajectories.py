#!/usr/bin/env python3
"""Genera los artefactos de figura para los baselines de trayectoria predefinida.

Replica EXACTAMENTE la malla de candidatos del entorno NBV (_generate_cylinder_positions:
432 = 36 azimuts × 12 alturas, radio 2.0 m, centro planta (0, 3.5, 0)) y las 3 trayectorias
deterministas (sweep / spiral / rings) usadas como baselines desplegables en el robot real.

Salidas (sin depender de Isaac; numpy + matplotlib):
  · data/trajectories_waypoints.csv  — [trajectory, step, idx, azimuth_deg, height_m, x, y, z]
  · data/trajectories_3d.png         — figura 3D presentable (4 paneles: sweep, spiral, rings, combinado)

Uso:
  /home/fondecyt/anaconda3/bin/python scripts/viz/plot_trajectories.py
(usar un python con numpy+matplotlib; el conda env_isaaclab NO tiene numpy).
"""
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless → guarda PNG sin display
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registra proyección 3d)

# ── Parámetros del cilindro (idénticos a nbv_ppo_env_cfg.py) ──────────────────
RADIUS = 2.0
N_AZ = 36           # nbv_n_positions(432) / nbv_n_heights(12)
N_H = 12            # nbv_n_heights
H_MIN, H_MAX = 0.1, 3.5
PLANT_OFFSET = np.array([0.0, 3.5, 0.0], dtype=np.float32)
BUDGET = 12         # vistas por episodio (--max-movements 12)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_DIR = os.path.join(REPO, "data")


def cylinder_positions():
    """Devuelve (432,3) con el MISMO orden theta-major que el entorno."""
    thetas = np.linspace(0, 2 * np.pi, N_AZ, endpoint=False)   # 36 azimuts
    zs = np.linspace(H_MIN, H_MAX, N_H)                        # 12 alturas
    pairs = np.array([[t, z] for t in thetas for z in zs], dtype=np.float32)  # theta-major
    pos = np.zeros((len(pairs), 3), dtype=np.float32)
    pos[:, 0] = RADIUS * np.cos(pairs[:, 0]) + PLANT_OFFSET[0]
    pos[:, 1] = RADIUS * np.sin(pairs[:, 0]) + PLANT_OFFSET[1]
    pos[:, 2] = pairs[:, 1] + PLANT_OFFSET[2]
    return pos, pairs  # pairs = [theta, z]


def build_trajectory(name, B=BUDGET, n_az=N_AZ, n_h=N_H):
    """Idéntico a _build_trajectory en scripts/skrl/eval_greedy_ddqn.py."""
    idx = lambda a, h: a * n_h + h
    if name == "sweep":
        return [idx((k * (n_az // B)) % n_az, n_h // 2) for k in range(B)]
    if name == "spiral":
        return [idx((k * (n_az // B)) % n_az, round(k * (n_h - 1) / max(1, B - 1))) for k in range(B)]
    if name == "rings":
        return [idx(a, h) for h in [2, n_h // 2, n_h - 2] for a in [0, 9, 18, 27]]
    raise ValueError(name)


TRAJ = ["sweep", "spiral", "rings"]
COLORS = {"sweep": "#1f77b4", "spiral": "#d62728", "rings": "#2ca02c"}
DESC = {
    "sweep":  "1 anillo (altura media) · 12 azimuts cada 30°",
    "spiral": "hélice · azimut +30° y altura 0.1→3.5 m",
    "rings":  "3 alturas × 4 azimuts (cada 90°)",
}


def export_csv(pos, pairs, path):
    rows = []
    for name in TRAJ:
        seq = build_trajectory(name)
        for step, idx in enumerate(seq, start=1):
            x, y, z = pos[idx]
            az_deg = float(np.degrees(pairs[idx, 0]))
            rows.append([name, step, idx, round(az_deg, 2), round(float(pairs[idx, 1]), 4),
                         round(float(x), 4), round(float(y), 4), round(float(z), 4)])
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trajectory", "step", "idx", "azimuth_deg", "height_m", "x", "y", "z"])
        w.writerows(rows)
    print(f"[viz] CSV escrito: {path}  ({len(rows)} filas = 3×12)")
    return rows


def _draw_panel(ax, pos, name, title):
    # nube de los 432 candidatos (gris tenue)
    ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], s=6, c="0.8", alpha=0.35, label="432 candidatos")
    # planta (centro)
    ax.scatter([PLANT_OFFSET[0]], [PLANT_OFFSET[1]], [1.8], s=120, marker="*",
               c="green", label="planta")
    seq = build_trajectory(name)
    wp = pos[seq]
    ax.plot(wp[:, 0], wp[:, 1], wp[:, 2], "-o", color=COLORS[name], lw=2, ms=6,
            label=f"{name}")
    for i, (x, y, z) in enumerate(wp, start=1):
        ax.text(x, y, z, str(i), fontsize=8, color=COLORS[name], weight="bold")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")
    ax.set_title(title, fontsize=11)
    ax.set_box_aspect((1, 1, 0.9))
    ax.view_init(elev=18, azim=-60)


def plot_figure(pos, path):
    fig = plt.figure(figsize=(15, 12))
    for i, name in enumerate(TRAJ):
        ax = fig.add_subplot(2, 2, i + 1, projection="3d")
        _draw_panel(ax, pos, name, f"{name}  —  {DESC[name]}")
        ax.legend(loc="upper left", fontsize=8)
    # panel combinado
    axc = fig.add_subplot(2, 2, 4, projection="3d")
    axc.scatter(pos[:, 0], pos[:, 1], pos[:, 2], s=5, c="0.85", alpha=0.3)
    axc.scatter([PLANT_OFFSET[0]], [PLANT_OFFSET[1]], [1.8], s=120, marker="*", c="green")
    for name in TRAJ:
        seq = build_trajectory(name)
        wp = pos[seq]
        axc.plot(wp[:, 0], wp[:, 1], wp[:, 2], "-o", color=COLORS[name], lw=2, ms=4, label=name)
    axc.set_xlabel("x [m]"); axc.set_ylabel("y [m]"); axc.set_zlabel("z [m]")
    axc.set_title("Combinado (12 vistas c/u)", fontsize=11)
    axc.set_box_aspect((1, 1, 0.9))
    axc.view_init(elev=18, azim=-60)
    axc.legend(loc="upper left", fontsize=8)
    fig.suptitle("Baselines de trayectoria predefinida — cilindro NBV (r=2.0 m, 36×12 candidatos)",
                 fontsize=14, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(path, dpi=150)
    print(f"[viz] PNG escrito:  {path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    pos, pairs = cylinder_positions()
    # chequeo cruzado con la tabla del plan
    assert build_trajectory("sweep")[:3] == [6, 42, 78], build_trajectory("sweep")
    export_csv(pos, pairs, os.path.join(OUT_DIR, "trajectories_waypoints.csv"))
    plot_figure(pos, os.path.join(OUT_DIR, "trajectories_3d.png"))
    print("[viz] Listo.")


if __name__ == "__main__":
    main()
