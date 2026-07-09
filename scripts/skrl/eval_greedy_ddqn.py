# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Script to play a checkpoint of an RL agent from skrl.

Visit the skrl documentation (https://skrl.readthedocs.io) to see the examples structured in
a more user-friendly way.
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Play a checkpoint of an RL agent from skrl.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent",
    type=str,
    default=None,
    help=(
        "Name of the RL agent configuration entry point. Defaults to None, in which case the argument "
        "--algorithm is used to determine the default agent configuration entry point."
    ),
)
parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
# Flags custom del env (mismos que train.py) — necesarios para reproducir las
# condiciones de entrenamiento (FOV realista, IG marginal, radio del cilindro,
# presupuesto de vistas). Sin ellos el env usa defaults distintos → coverage no
# comparable con el run.
parser.add_argument("--max-movements", type=int, default=None,
                    help="Sobreescribe env_cfg.max_movements (presupuesto de vistas por episodio).")
parser.add_argument("--realistic-fov", action="store_true", default=False,
                    help="Recorta el FOV del raycaster al sensor real (Hummingbird D1).")
parser.add_argument("--marginal-ig", action="store_true", default=False,
                    help="Activa el reward shaping de IG marginal (igual que en entrenamiento).")
parser.add_argument("--cylinder-radius", type=float, default=None,
                    help="Sobreescribe nbv_cylinder_radius.")
parser.add_argument("--domain-randomization", action="store_true", default=False,
                    help="Evaluar con DR (100 plantas procedurales) — igual que en entrenamiento.")
parser.add_argument("--stochastic", action="store_true", default=False,
                    help="PPO categórico: MUESTREAR de la Categorical (modo desplegable real) "
                         "en vez de argmax. Sin efecto en DDQN (siempre greedy argmax(Q)).")
parser.add_argument("--random-policy", action="store_true", default=False,
                    help="Baseline: ignora el checkpoint y elige viewpoints uniformemente al azar. "
                         "Para el A/B NBV-vs-random de la tesis, por la MISMA tubería de eval.")
parser.add_argument("--trajectory", type=str, default=None,
                    choices=["sweep", "spiral", "rings"],
                    help="Baseline determinista: sigue una trayectoria fija de viewpoints "
                         "(sweep=anillo uniforme, spiral=hélice, rings=multi-anillo). Ignora la "
                         "red → desplegable 1:1 en el robot real. Excluyente con --random-policy.")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument(
    "--ml_framework",
    type=str,
    default="torch",
    choices=["torch", "jax", "jax-numpy"],
    help="The ML framework used for training the skrl agent.",
)
parser.add_argument(
    "--algorithm",
    type=str,
    default="PPO",
    choices=["AMP", "PPO", "IPPO", "MAPPO"],
    help="The RL algorithm used for training the skrl agent.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
if args_cli.trajectory is not None and (args_cli.random_policy or args_cli.stochastic):
    parser.error("--trajectory es excluyente con --random-policy y --stochastic")
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args
# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import os
import random
import time
import torch

import skrl
from packaging import version

# check for minimum supported skrl version
SKRL_VERSION = "1.4.3"
if version.parse(skrl.__version__) < version.parse(SKRL_VERSION):
    skrl.logger.error(
        f"Unsupported skrl version: {skrl.__version__}. "
        f"Install supported version using 'pip install skrl>={SKRL_VERSION}'"
    )
    exit()

if args_cli.ml_framework.startswith("torch"):
    from skrl.utils.runner.torch import Runner
elif args_cli.ml_framework.startswith("jax"):
    from skrl.utils.runner.jax import Runner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

from isaaclab_rl.skrl import SkrlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import NBV_PPO.tasks  # noqa: F401

# config shortcuts
if args_cli.agent is None:
    algorithm = args_cli.algorithm.lower()
    agent_cfg_entry_point = "skrl_cfg_entry_point" if algorithm in ["ppo"] else f"skrl_{algorithm}_cfg_entry_point"
else:
    agent_cfg_entry_point = args_cli.agent
    algorithm = agent_cfg_entry_point.split("_cfg")[0].split("skrl_")[-1].lower()


def _build_trajectory(name, B, n_az=36, n_h=12):
    """Secuencia FIJA de índices de candidato (idx = azimuth_idx*n_h + height_idx).

    La malla es theta-major: 432 = 36 azimuts × 12 alturas, cilindro r=2.0m.
    Deterministas y desplegables 1:1 en el robot real (waypoints geométricos).
      · sweep : 1 anillo altura media, B azimuts equiespaciados.
      · spiral: hélice — azimut avanza y la altura sube monótona 0→n_h-1.
      · rings : 3 alturas × 4 azimuts (cada 90°), ordenado anillo-por-anillo.
    """
    idx = lambda a, h: a * n_h + h
    if name == "sweep":
        return [idx((k * (n_az // B)) % n_az, n_h // 2) for k in range(B)]
    if name == "spiral":
        return [idx((k * (n_az // B)) % n_az, round(k * (n_h - 1) / max(1, B - 1))) for k in range(B)]
    if name == "rings":
        return [idx(a, h) for h in [2, n_h // 2, n_h - 2] for a in [0, 9, 18, 27]]
    raise ValueError(f"trayectoria desconocida: {name}")


@hydra_task_config(args_cli.task, agent_cfg_entry_point)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, experiment_cfg: dict):
    """Play with skrl agent."""
    # grab task name for checkpoint path
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    # override configurations with non-hydra CLI arguments
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # Reproducir las condiciones del entrenamiento (mismos flags que train.py)
    if args_cli.max_movements is not None:
        env_cfg.max_movements = args_cli.max_movements
        print(f"[INFO] max_movements overridden: {args_cli.max_movements} vistas/episodio")
    if args_cli.realistic_fov:
        env_cfg.use_realistic_fov = True
        env_cfg.apply_realistic_fov()
        print("[INFO] FOV realista (Hummingbird D1) activo")
    if args_cli.marginal_ig:
        env_cfg.use_marginal_ig_reward = True
        print("[INFO] Reward IG marginal activo")
    if args_cli.cylinder_radius is not None:
        env_cfg.nbv_cylinder_radius = args_cli.cylinder_radius
        print(f"[INFO] nbv_cylinder_radius override → {args_cli.cylinder_radius} m")
    if args_cli.domain_randomization:
        env_cfg.use_domain_randomization = True
        print("[INFO] Domain Randomization activo en la eval (100 plantas)")

    # configure the ML framework into the global skrl variable
    if args_cli.ml_framework.startswith("jax"):
        skrl.config.jax.backend = "jax" if args_cli.ml_framework == "jax" else "numpy"

        # randomly sample a seed if seed = -1
    if args_cli.seed == -1:
        args_cli.seed = random.randint(0, 10000)

    # set the agent and environment seed from command line
    # note: certain randomization occur in the environment initialization so we set the seed here
    experiment_cfg["seed"] = args_cli.seed if args_cli.seed is not None else experiment_cfg["seed"]
    env_cfg.seed = experiment_cfg["seed"]

    # specify directory for logging experiments (load checkpoint)
    log_root_path = os.path.join("logs", "skrl", experiment_cfg["agent"]["experiment"]["directory"])
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    # get checkpoint path
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("skrl", train_task_name)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = os.path.abspath(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(
            log_root_path, run_dir=f".*_{algorithm}_{args_cli.ml_framework}", other_dirs=["checkpoints"]
        )
    log_dir = os.path.dirname(os.path.dirname(resume_path))

    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv) and algorithm in ["ppo"]:
        env = multi_agent_to_single_agent(env)

    # get environment (step) dt for real-time evaluation
    try:
        dt = env.step_dt
    except AttributeError:
        dt = env.unwrapped.step_dt

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for skrl
    env = SkrlVecEnvWrapper(env, ml_framework=args_cli.ml_framework)  # same as: `wrap_env(env, wrapper="auto")`

    # configure and instantiate the skrl runner
    # https://skrl.readthedocs.io/en/latest/api/utils/runner.html
    experiment_cfg["trainer"]["close_environment_at_exit"] = False
    experiment_cfg["agent"]["experiment"]["write_interval"] = 0  # don't log to TensorBoard
    experiment_cfg["agent"]["experiment"]["checkpoint_interval"] = 0  # don't generate checkpoints
    runner = Runner(env, experiment_cfg)

    print(f"[INFO] Loading model checkpoint from: {resume_path}")
    runner.agent.load(resume_path)
    # set agent to evaluation mode
    runner.agent.set_running_mode("eval")

    # ── MODO DE EVALUACIÓN ────────────────────────────────────────────────────
    # Cada algoritmo se evalúa en su modo NATIVO/desplegable, por la MISMA tubería:
    #   · DDQN  → greedy argmax(Q).  skrl DDQN.act aplica epsilon-greedy SIEMPRE
    #     (ignora el modo eval); con timestep=0 daría epsilon=1.0 → 100% aleatorio.
    #     Con _exploration_timesteps=0, act() toma la rama argmax(Q) puro.
    #   · PPO categórico → con --stochastic MUESTREA de la Categorical (así es como
    #     se despliega: la diversidad de viewpoints viene del sampling; argmax la
    #     COLAPSA). Sin --stochastic, argmax de los logits (caso "greedy", que se
    #     documenta como el modo que NO hay que usar en PPO).
    #   · --random-policy → baseline uniforme (ignora el checkpoint) para el A/B.
    #   · --trajectory → baseline geométrico determinista (sweep/spiral/rings),
    #     ignora la red; secuencia fija de índices indexada por movement_count_buf.
    _is_ddqn = hasattr(runner.agent, "_exploration_timesteps")
    _traj_seq = None
    if args_cli.trajectory is not None:
        _budget = args_cli.max_movements if args_cli.max_movements is not None else 12
        _traj_list = _build_trajectory(args_cli.trajectory, _budget)
        _traj_seq = torch.tensor(_traj_list, dtype=torch.long, device=env_cfg.sim.device)
        print(f"[EVAL] TRAYECTORIA DETERMINISTA '{args_cli.trajectory}' (B={_budget}): "
              f"{_traj_list} — checkpoint ignorado")
        _mode = f"traj_{args_cli.trajectory}"
    elif args_cli.random_policy:
        print("[EVAL] BASELINE ALEATORIO: viewpoints ~ Uniforme(0,432) — checkpoint ignorado")
        _mode = "random"
    elif _is_ddqn:
        runner.agent._exploration_timesteps = 0
        print("[EVAL] DDQN greedy: _exploration_timesteps=0 → argmax(Q) puro")
        _mode = "ddqn_greedy"
    elif args_cli.stochastic:
        print("[EVAL] PPO estocástico: MUESTREO de la Categorical (modo desplegable)")
        _mode = "ppo_sample"
    else:
        print("[EVAL] PPO greedy: argmax de logits categóricos (modo NO desplegable)")
        _mode = "ppo_argmax"
    EVAL_STEPS = 900   # 4 envs x ~12 pasos → llena el buffer de 200 episodios con margen
    _n_act = 432       # tamaño del action_space discreto (para el baseline aleatorio)
    # ──────────────────────────────────────────────────────────────────────────

    # reset environment
    obs, _ = env.reset()
    timestep = 0
    # simulate environment
    while simulation_app.is_running():
        start_time = time.time()

        # run everything in inference mode
        with torch.inference_mode():
            if _traj_seq is not None:
                # Baseline geométrico: la vista i del episodio = _traj_seq[i]. El índice i
                # es movement_count_buf (per-env, 0-based, reseteado dentro de env.step) →
                # sin off-by-one y robusto a resets escalonados. El módulo es defensivo.
                mc = env.unwrapped.movement_count_buf
                actions = _traj_seq.to(mc.device)[mc % _traj_seq.shape[0]].unsqueeze(-1)
            elif _mode == "random":
                # Baseline: viewpoints uniformes, sin consultar la red
                actions = torch.randint(0, _n_act, (obs.shape[0], 1),
                                        dtype=torch.long, device=obs.device)
            else:
                # agent stepping
                outputs = runner.agent.act(obs, timestep=0, timesteps=0)
                # - multi-agent (deterministic) actions
                if hasattr(env, "possible_agents"):
                    actions = {a: outputs[-1][a].get("mean_actions", outputs[0][a]) for a in env.possible_agents}
                # - single-agent actions (según el modo)
                elif _mode == "ppo_sample":
                    # PPO desplegable: la acción muestreada de la Categorical = outputs[0]
                    actions = outputs[0]
                else:
                    last = outputs[-1]
                    if _mode == "ppo_argmax" and isinstance(last, dict) and "net_output" in last:
                        # PPO categórico → greedy = argmax de los logits (colapsa; ver bitácora)
                        actions = torch.argmax(last["net_output"], dim=-1, keepdim=True)
                    elif isinstance(last, dict) and "mean_actions" in last:
                        # PPO gaussiano → media determinista
                        actions = last["mean_actions"]
                    else:
                        # DDQN greedy: act() retorna (argmax(Q), None, {}) → outputs[0]
                        actions = outputs[0]
            # env stepping
            obs, _, _, _, _ = env.step(actions)

        timestep += 1
        if not args_cli.video and timestep >= EVAL_STEPS:
            break
        if args_cli.video:
            # exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break

        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    # ── Reporte de métricas greedy (media móvil sobre buffer de 200 episodios) ──
    try:
        log = env.unwrapped.extras.get("log", {})
        def _f(k):
            v = log.get(k, None)
            try:
                return float(v.item()) if hasattr(v, "item") else float(v)
            except Exception:
                return float("nan")
        print("\n" + "=" * 60)
        if _mode.startswith("traj_"):
            _ckpt = f"trajectory:{args_cli.trajectory}"
        elif _mode == "random":
            _ckpt = "random-policy"
        else:
            _ckpt = os.path.basename(resume_path)
        print(f"  EVAL [{_mode}] seed={env_cfg.seed} — {_ckpt}")
        print("=" * 60)
        for k in ["episode/views_to_80", "episode/views_to_90",
                  "episode/coverage_at_termination", "episode/coverage_at_view5",
                  "episode/coverage_at_view3", "episode/coverage_auc",
                  "episode/steps"]:
            print(f"  {k:38s} {_f(k):.4f}")
        print("=" * 60)
    except Exception as e:
        print(f"[EVAL] No se pudo leer extras['log']: {e}")

    # Dump curva cobertura-por-vista a CSV
    try:
        import csv, os as _os
        _curves = getattr(env.unwrapped, "_all_cov_curves", None)
        if _curves:
            _out_dir = _os.environ.get("CURVE_OUT_DIR", "/tmp/evalcurve")
            _os.makedirs(_out_dir, exist_ok=True)
            _seed_tag = str(env_cfg.seed)
            _csv_path = _os.path.join(_out_dir, f"curve_{_mode}_s{_seed_tag}.csv")
            with open(_csv_path, "w", newline="") as _f:
                _w = csv.writer(_f)
                _w.writerow(["policy", "seed", "episode", "view", "coverage"])
                for _ep_i, _rec in enumerate(_curves):
                    for _vi, _cov in enumerate(_rec["curve"]):
                        _w.writerow([_mode, _seed_tag, _ep_i, _vi + 1, f"{_cov:.6f}"])
            print(f"[EVAL] Curva cobertura volcada -> {_csv_path} ({len(_curves)} episodios)")
        else:
            print("[EVAL] _all_cov_curves vacio o no disponible - sin dump CSV")
    except Exception as _e:
        print(f"[EVAL] Error al volcar curva CSV: {_e}")

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
