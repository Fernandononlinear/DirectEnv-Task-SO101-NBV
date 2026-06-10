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
    },
)