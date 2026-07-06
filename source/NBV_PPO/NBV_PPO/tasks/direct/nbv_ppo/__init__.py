# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##


gym.register(
    id="Template-Nbv-Ppo-Direct-v0",
    entry_point=f"{__name__}.nbv_ppo_env:NbvPpoEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.nbv_ppo_env_cfg:NbvPpoEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
        # Config reproducible de PPOv3 (lanzar con --agent skrl_ppo_v3_cfg_entry_point)
        "skrl_ppo_v3_cfg_entry_point": f"{agents.__name__}:skrl_ppo_v3_cfg.yaml",
        # PPOv5: entropy=0.0 + presupuesto apretado (--max-movements 12) para generar señal
        "skrl_ppo_v5_cfg_entry_point": f"{agents.__name__}:skrl_ppo_v5_cfg.yaml",
        # PPOv8: = PPOv7 + entropy=0.003 (descongela la Policy Std, causa raíz desde v3)
        "skrl_ppo_v8_cfg_entry_point": f"{agents.__name__}:skrl_ppo_v8_cfg.yaml",
    },
)

gym.register(
    id="Template-Nbv-PpoCat-Direct-v0",
    entry_point=f"{__name__}.nbv_ppo_env:NbvPpoEnv",
    disable_env_checker=True,
    kwargs={
        # PPOv9: política Categórica (softmax) sobre action_space Discrete(432).
        "env_cfg_entry_point": f"{__name__}.nbv_ppo_env_cfg:NbvPpoCatEnvCfg",
        "skrl_ppo_v9_cfg_entry_point": f"{agents.__name__}:skrl_ppo_v9_cfg.yaml",
    },
)

gym.register(
    id="Template-Nbv-Ddpg-Direct-v0",
    entry_point=f"{__name__}.nbv_ppo_env:NbvPpoEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.nbv_ppo_env_cfg:NbvPpoEnvCfg",
        "skrl_ddpg_cfg_entry_point": f"{agents.__name__}:skrl_ddpg_cfg.yaml",
    },
)

gym.register(
    id="Template-Nbv-Ddqn-Direct-v0",
    entry_point=f"{__name__}.nbv_ppo_env:NbvPpoEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.nbv_ppo_env_cfg:NbvDdqnEnvCfg",
        "skrl_ddqn_cfg_entry_point": f"{agents.__name__}:skrl_ddqn_cfg.yaml",
        # DDQN v2: baseline corregido (target_update_interval 25 + reward shaper 0.1)
        # tras arreglar el bug de acción idx-0. Para comparar justo contra PPOv9.
        "skrl_ddqn_v2_cfg_entry_point": f"{agents.__name__}:skrl_ddqn_v2_cfg.yaml",
        # DDQN v3: v2 estabilizado (LR 1e-4, epsilon floor 0.10/decay 350k, polyak
        # 0.002) para un baseline value-based SIN colapso que pierda limpio vs PPOv9.
        "skrl_ddqn_v3_cfg_entry_point": f"{agents.__name__}:skrl_ddqn_v3_cfg.yaml",
    },
)