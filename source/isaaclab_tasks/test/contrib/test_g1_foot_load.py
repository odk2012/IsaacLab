# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""G1 per-foot measurements and reward contracts across tactile layouts."""

from types import SimpleNamespace

import torch

from isaaclab_tasks.contrib.velocity.config.g1_29dof_contact_targets.foot_load_task import normalized_load_mse
from isaaclab_tasks.contrib.velocity.config.g1_29dof_contact_targets.mdp.foot_load import measured_foot_fz


def test_foot_load_uses_last_taxel_and_masks_resets():
    """Both layouts must preserve signed Z per foot through the load reward, including the last cell."""
    for count in (102, 154):
        xyz = torch.zeros(2, 2, count, 3)
        xyz[0, 0, 0] = torch.tensor([100.0, 10.0, 5.0])
        xyz[0, 0, -1, 2] = 6.0
        xyz[0, 1, -1, 2] = 12.0
        xyz[1, 1, -1, 2] = -3.0
        data = SimpleNamespace(force_w=xyz, valid=torch.tensor([True, False]))
        sensor = SimpleNamespace(cfg=SimpleNamespace(pads_per_foot=count), data=data)
        load = SimpleNamespace(target_N=torch.tensor([[10.0, 14.0], [0.0, 0.0]]), weight_N=torch.tensor([24.0, 24.0]))
        env = SimpleNamespace(
            scene=SimpleNamespace(sensors={"tactile_pad_gpu": sensor}),
            command_manager=SimpleNamespace(get_term={"foot_load": load}.__getitem__),
        )
        fz, _ = measured_foot_fz(env)
        torch.testing.assert_close(fz, torch.tensor([[11.0, 12.0], [0.0, -3.0]]))
        torch.testing.assert_close(normalized_load_mse(env), torch.tensor([2.5 / 576, 0.0]))
