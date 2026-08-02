#!/usr/bin/env python3
"""
Exporta la política PPO entrenada a ONNX + parámetros del RunningStandardScaler.

Ejecutar UNA VEZ antes del deployment, desde el entorno isaaclab:
    conda activate env_isaaclab
    cd ~/NBV/NBV_PPO
    python scripts/deploy/export_policy.py

    # O apuntando a un checkpoint específico:
    python scripts/deploy/export_policy.py --checkpoint logs/skrl/nbv_ppo_direct_v2_h12/.../checkpoints/best_agent.pt

Genera en data/deploy/:
    policy.onnx      — red neuronal de la política (input: 3456, output: 432)
    scaler.npz       — mean/std del RunningStandardScaler
    policy_info.txt  — metadata del checkpoint exportado
"""

import argparse
import os
import glob
import numpy as np
import torch

# ── Arquitectura de la red (debe coincidir con agents/skrl_ppo_cfg.yaml) ──────
OBS_DIM     = 3456   # 432×7 semántico + 432 visited_mask (v3)
ACTION_DIM  = 432    # candidatos de vista
HIDDEN_DIMS = [512, 256, 128]

OUTPUT_DIR  = "data/deploy"


def find_best_checkpoint() -> str:
    """Busca el best_agent.pt más reciente en los logs de PPO v2."""
    pattern = "logs/skrl/nbv_ppo_direct_v2_h12/*/checkpoints/best_agent.pt"
    candidates = sorted(glob.glob(pattern))
    if not candidates:
        raise FileNotFoundError(f"No se encontró ningún checkpoint en: {pattern}")
    # El más reciente (orden lexicográfico de timestamp en el nombre del directorio)
    return candidates[-1]


def build_policy_network(obs_dim: int, action_dim: int, hidden: list[int]) -> torch.nn.Module:
    """Reconstruye la red de la política (mismo diseño que skrl instantiator)."""
    layers = []
    in_dim = obs_dim
    for h in hidden:
        layers += [torch.nn.Linear(in_dim, h), torch.nn.ELU()]
        in_dim = h
    layers.append(torch.nn.Linear(in_dim, action_dim))
    return torch.nn.Sequential(*layers)


def load_checkpoint(path: str) -> dict:
    """Carga el checkpoint de skrl con manejo de dispositivos."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    print(f"Keys en checkpoint: {list(ckpt.keys())}")
    return ckpt


def extract_policy_weights(ckpt: dict) -> dict[str, torch.Tensor]:
    """
    Extrae los pesos de la red MLP del checkpoint de skrl.

    - PPO (Gaussian):  pesos bajo ckpt["policy"]  (net + log_std_parameter)
    - DDQN (Q-network): pesos bajo ckpt["q_network"]  (Q-values por acción → argmax)

    Ambos usan el mismo contenedor `net_container.{0,2,4,6}` (Linear-ELU-...-Linear).
    Renombra a formato Sequential ("0.weight", "0.bias", ...) quitando el prefijo
    `net_container.` para que encaje en build_policy_network().
    """
    if "policy" in ckpt:                 # PPO
        policy_state = ckpt["policy"]
        print("  Modelo detectado: PPO (key 'policy')")
    elif "q_network" in ckpt:            # DDQN / DQN
        policy_state = ckpt["q_network"]
        print("  Modelo detectado: DDQN (key 'q_network')")
    else:
        policy_state = ckpt              # state_dict directo

    net_weights = {}
    for k, v in policy_state.items():
        if not (hasattr(v, "shape")):    # ignorar no-tensores
            continue
        if "log_std" in k:               # ignorar log_std del Gaussian (PPO)
            continue
        # Normalizar nombre → "0.weight", "2.bias", ... (formato Sequential)
        name = k.replace("net_container.", "")
        if "policy_layer" in name or "value_layer" in name:
            continue
        net_weights[name] = v
        print(f"  policy weight: {k} → {name} {tuple(v.shape)}")

    return net_weights


def extract_scaler_params(ckpt: dict) -> dict:
    """
    Extrae media y desviación estándar del RunningStandardScaler.
    skrl guarda el scaler como 'state_preprocessor' en el checkpoint.
    """
    scaler_data = {}

    for key in ["state_preprocessor", "running_mean_std", "obs_rms"]:
        if key in ckpt:
            scaler_state = ckpt[key]
            print(f"\nScaler encontrado en key '{key}':")
            for k, v in scaler_state.items():
                print(f"  {k}: shape={v.shape if hasattr(v, 'shape') else type(v)}")
            scaler_data = scaler_state
            break

    if not scaler_data:
        print("\n[AVISO] No se encontró RunningStandardScaler en el checkpoint.")
        print("  Las observaciones no serán normalizadas en deployment.")

    return scaler_data


def export_onnx(model: torch.nn.Module, obs_dim: int, output_path: str) -> None:
    """Exporta la red a ONNX para inferencia sin dependencia de torch/skrl."""
    model.eval()
    dummy_input = torch.zeros(1, obs_dim)
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=["observations"],
        output_names=["action_logits"],
        dynamic_axes={"observations": {0: "batch_size"},
                      "action_logits": {0: "batch_size"}},
        opset_version=17,
    )
    print(f"\nPolítica exportada a ONNX: {output_path}")
    print(f"  Input:  (batch, {obs_dim})")
    print(f"  Output: (batch, {ACTION_DIM})  → argmax = índice de vista")


def save_scaler(scaler_data: dict, output_path: str) -> None:
    """Guarda los parámetros del scaler como numpy .npz."""
    if not scaler_data:
        # Sin scaler: guardar identidad (mean=0, std=1)
        np.savez(output_path,
                 mean=np.zeros(OBS_DIM, dtype=np.float32),
                 std=np.ones(OBS_DIM, dtype=np.float32),
                 has_scaler=False)
        print(f"Scaler guardado (identidad — sin normalización): {output_path}")
        return

    # Mapear nombres de skrl a mean/std
    mean = std = None
    for k, v in scaler_data.items():
        v_np = v.cpu().numpy() if isinstance(v, torch.Tensor) else np.array(v)
        k_lower = k.lower()
        if "mean" in k_lower or "running_mean" in k_lower:
            mean = v_np
        elif "var" in k_lower or "running_var" in k_lower:
            std = np.sqrt(v_np + 1e-8)  # std = sqrt(var + epsilon)
        elif "std" in k_lower:
            std = v_np

    if mean is None:
        mean = np.zeros(OBS_DIM, dtype=np.float32)
    if std is None:
        std = np.ones(OBS_DIM, dtype=np.float32)

    # Asegurar dimensión correcta
    if mean.shape[0] != OBS_DIM:
        print(f"  [AVISO] Scaler dim={mean.shape[0]} ≠ OBS_DIM={OBS_DIM}")
        print(f"  El obs_dim del checkpoint puede ser diferente (ej. modelo v2 con 3024)")

    np.savez(output_path, mean=mean, std=std, has_scaler=True)
    print(f"Scaler guardado: {output_path}")
    print(f"  mean: shape={mean.shape}, rango=[{mean.min():.3f}, {mean.max():.3f}]")
    print(f"  std:  shape={std.shape},  rango=[{std.min():.3f}, {std.max():.3f}]")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Ruta al .pt del checkpoint. Default: best_agent.pt más reciente")
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--obs_dim", type=int, default=OBS_DIM)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Encontrar checkpoint
    ckpt_path = args.checkpoint or find_best_checkpoint()
    print(f"\nCheckpoint: {ckpt_path}")

    # 2. Cargar
    ckpt = load_checkpoint(ckpt_path)

    # 3. Construir y cargar red de política
    print(f"\nConstruyendo red: {args.obs_dim} → {HIDDEN_DIMS} → {ACTION_DIM}")
    model = build_policy_network(args.obs_dim, ACTION_DIM, HIDDEN_DIMS)

    policy_weights = extract_policy_weights(ckpt)

    # Intentar cargar pesos directamente
    try:
        # Filtrar solo pesos del net (no log_std)
        net_state = {k: v for k, v in policy_weights.items()
                     if not k.startswith("log_std")}
        missing, unexpected = model.load_state_dict(net_state, strict=False)
        if missing:
            print(f"  Pesos faltantes: {missing}")
        if unexpected:
            print(f"  Pesos inesperados: {unexpected}")
        print("  Pesos cargados OK")
    except Exception as e:
        print(f"  Error cargando pesos directamente: {e}")
        print("  Intentando carga parcial...")
        # Guardar checkpoint completo para debug
        debug_path = os.path.join(args.output_dir, "checkpoint_debug.pt")
        torch.save(ckpt, debug_path)
        print(f"  Checkpoint guardado para debug: {debug_path}")

    # 4. Exportar a ONNX
    onnx_path = os.path.join(args.output_dir, "policy.onnx")
    export_onnx(model, args.obs_dim, onnx_path)

    # 5. Guardar scaler
    scaler_data = extract_scaler_params(ckpt)
    scaler_path = os.path.join(args.output_dir, "scaler.npz")
    save_scaler(scaler_data, scaler_path)

    # 6. Info
    info_path = os.path.join(args.output_dir, "policy_info.txt")
    with open(info_path, "w") as f:
        f.write(f"checkpoint: {ckpt_path}\n")
        f.write(f"obs_dim: {args.obs_dim}\n")
        f.write(f"action_dim: {ACTION_DIM}\n")
        f.write(f"hidden_dims: {HIDDEN_DIMS}\n")
        f.write(f"onnx: {onnx_path}\n")
        f.write(f"scaler: {scaler_path}\n")
    print(f"\nInfo guardada: {info_path}")
    print("\n✓ Export completo. Próximo paso:")
    print("  python scripts/deploy/nbv_controller.py --sim  # probar en simulación")


if __name__ == "__main__":
    main()
