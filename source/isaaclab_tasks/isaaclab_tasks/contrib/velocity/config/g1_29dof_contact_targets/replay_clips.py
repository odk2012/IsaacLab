# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Watch the contact-target clips replayed side by side, with each reward term, in the viewer.

A standalone viewer: it registers no task and changes no training or play configuration. One environment per clip
plays its clip from the first frame and restarts it at the end (or, with ``--mode joints``, when the robot falls).

* ``kinematic``: the clip's root and joint state is written every step, so the robot follows the clip exactly.
* ``joints``: only the clip's joint positions are sent as actions; the robot balances (or falls) on its own.

All four stair clips (the same climb approached from each side of the pyramid) and one clip of each other skill are
replayed by default. The camera starts at the ``--focus`` clip and then moves freely (``--camera follow`` keeps it
on that robot instead); the viewer's **Live Plots** section plots the focus clip's weighted reward terms every step.
At the end of each pass of the focus clip, the console prints every clip's reward per term.

Usage::

    uv run python source/isaaclab_tasks/isaaclab_tasks/contrib/velocity/config/g1_29dof_contact_targets/replay_clips.py \\
        --focus stairs_000 --mode kinematic
"""

import argparse
import sys
import time
from pathlib import Path

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config

BASE_TASK = "IsaacContrib-Velocity-G1-29dof-Rigid-ContactTargets-Windows-Play-All"
"""Play task whose configuration the viewer starts from (rewards, observations, scene, viewer)."""

CLIP_NAMES = ("stairs_000", "stairs_090", "stairs_180", "stairs_270", "walk", "ramp", "platform")

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--clips", nargs="+", choices=CLIP_NAMES, default=list(CLIP_NAMES), help="Clips to replay.")
parser.add_argument(
    "--focus",
    choices=CLIP_NAMES,
    default="stairs_000",
    help="Clip the camera starts at and Live Plots follow.",
)
parser.add_argument(
    "--camera",
    choices=("free", "follow"),
    default="free",
    help="free: start at the focus clip, then move the camera with the mouse and keyboard; follow: track its robot.",
)
parser.add_argument("--mode", choices=("kinematic", "joints"), default="kinematic", help="How the clip is replayed.")
parser.add_argument("--no_real_time", action="store_true", help="Step as fast as possible instead of in real time.")
parser.add_argument(
    "--disable_terms", nargs="+", default=[], help="Reward terms to turn off in this viewer only, e.g. base_ang_vel."
)
parser.add_argument("--max_steps", type=int, default=None, help="Stop after this many steps (default: run until closed).")
add_launcher_args(parser)
args = parser.parse_args()
# the task configuration resolver parses the command line too; hand it none of this script's arguments
sys.argv = sys.argv[:1]

from isaaclab_visualizers.newton import NewtonGLVisualizerCfg  # noqa: E402

from isaaclab_tasks.contrib.velocity.config.g1_29dof_contact_targets import env_cfg as clip_cfg  # noqa: E402
from isaaclab_tasks.contrib.velocity.config.g1_29dof_contact_targets import mdp  # noqa: E402
from isaaclab_tasks.contrib.velocity.config.g1_29dof_goalconditioned_perception.env_cfg.motion_cfg import (  # noqa: E402
    STAIR_MOTION_FILES,
)

CLIP_FILES = {
    # the same stair climb, rotated to approach the pyramid from each side; 270 is held out of training
    **{f"stairs_{Path(path).stem[-3:]}": path for path in STAIR_MOTION_FILES},
    "walk": clip_cfg.TRAIN_WALK_FILES[0],  # lafan_walk_00
    "ramp": clip_cfg.RAMP_MOTION_FILES[0],  # kimodo_ramp_seed45
    "platform": clip_cfg.PLATFORM_MOTION_FILES[0],  # kimodo_platform_seed44
}

# the focus clip is environment 0, which the camera and the Live Plots follow
clips = [args.focus] + [name for name in args.clips if name != args.focus]
files = [CLIP_FILES[name] for name in clips]

env_cfg, _ = resolve_task_config(BASE_TASK, "")
env_cfg.scene.num_envs = len(clips)
motion = env_cfg.commands.motion
motion.motion_files = files
motion.motion_weights = None
motion.random_start = False
# play the clip at its own pace; the robot's feet do not hold it back
motion.wait_for_contact = False
env_cfg.scene.terrain.terrain_generator = mdp.motion_terrain_generator(files)
for name in args.disable_terms:
    if not hasattr(env_cfg.rewards, name):
        raise ValueError(f"Unknown reward term: {name}")
    setattr(env_cfg.rewards, name, None)
# this script restarts each clip itself, so no termination resets an environment onto another clip
for name in list(vars(env_cfg.terminations)):
    setattr(env_cfg.terminations, name, None)
env_cfg.episode_length_s = 1.0e6
env_cfg.sim.visualizer_cfgs = [
    NewtonGLVisualizerCfg(
        # "env" places the camera at the focus clip's terrain once and then leaves it free; "asset" tracks the robot
        origin_type="env" if args.camera == "free" else "asset",
        origin_env_index=0,
        origin_track_path="robot",
        eye=(-6.0, -6.0, 4.0) if args.camera == "free" else (-3.0, -3.0, 2.0),
        lookat=(0.0, 0.0, 0.0),
        enable_live_plots=True,
        live_plots_update_interval=1,
    )
]
env_cfg.video_recorders = []

with launch_simulation(env_cfg, args):
    env = gym.make(BASE_TASK, cfg=env_cfg).unwrapped
    env.reset()
    command = env.command_manager.get_term("motion")
    robot = command.robot
    joint_action = env.action_manager.get_term("joint_pos")
    action_joints = joint_action._joint_ids if not isinstance(joint_action._joint_ids, slice) else slice(None)
    rewards = env.reward_manager
    all_envs = torch.arange(env.num_envs, device=env.device)
    clip_of_env = all_envs.clone()

    def restart(env_ids: torch.Tensor):
        """Put each environment back on its own clip's first frame and terrain column."""
        command.motion_ids[env_ids] = clip_of_env[env_ids]
        command.time_steps[env_ids] = 0
        command._wait_steps[env_ids] = 0
        command._lifted[env_ids] = False
        command._step_index[env_ids] = -1
        command._air_steps[env_ids] = 0
        command.waiting[env_ids] = False
        terrain = env.scene.terrain
        terrain.terrain_levels[env_ids] = 0
        terrain.terrain_types[env_ids] = clip_of_env[env_ids]
        terrain.env_origins[env_ids] = terrain.terrain_origins[0, clip_of_env[env_ids]]
        command._compute_command()
        write_clip_state(env_ids)

    def write_clip_state(env_ids: torch.Tensor):
        """Write the clip's root and joint state at each environment's current frame."""
        state = command.reference_root_state(env_ids)
        robot.write_root_pose_to_sim_index(root_pose=state[:, :7], env_ids=env_ids)
        robot.write_root_velocity_to_sim_index(root_velocity=state[:, 7:], env_ids=env_ids)
        joint_pos, joint_vel = command.reference_joint_state(env_ids)
        robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        robot.write_joint_velocity_to_sim_index(velocity=joint_vel.clone(), env_ids=env_ids)

    def report(sums: torch.Tensor, steps: torch.Tensor, passes: torch.Tensor):
        """Print each clip's reward per term over its completed passes: per second and per pass."""
        dt = env.step_dt
        names = rewards.active_terms
        header = "".join(f"{clip:>20s}" for clip in clips)
        print(f"\n[{args.mode}] reward per s / per pass (mean over completed passes)\n{'term':32s}{header}")
        order = torch.argsort(sums[0].abs(), descending=True)
        for i in order.tolist():
            cells = "".join(
                f"{sums[e, i] / max(steps[e].item(), 1):+9.2f} /{sums[e, i] * dt / max(passes[e].item(), 1):+9.1f}" for e in range(len(clips))
            )
            print(f"{names[i]:32s}{cells}")
        totals = "".join(
            f"{sums[e].sum() / max(steps[e].item(), 1):+9.2f} /{sums[e].sum() * dt / max(passes[e].item(), 1):+9.1f}" for e in range(len(clips))
        )
        lengths = "".join(f"{steps[e].item() * dt / max(passes[e].item(), 1):19.2f}s" for e in range(len(clips)))
        counts = "".join(f"{passes[e].item():20d}" for e in range(len(clips)))
        print(f"{'total':32s}{totals}\n{'pass length':32s}{lengths}\n{'passes':32s}{counts}")

    restart(all_envs)
    print("Replaying (env: clip): " + ", ".join(f"{e}: {clip} ({files[e].split('/')[-1]})" for e, clip in enumerate(clips)))
    sums = torch.zeros(env.num_envs, len(rewards.active_terms), device=env.device)
    steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    done_sums, done_steps = sums.clone(), steps.clone()
    passes = torch.zeros_like(steps)
    sim = env.sim
    step = 0
    while sim.is_running() and (args.max_steps is None or step < args.max_steps):
        step += 1
        start = time.time()
        if args.mode == "kinematic":
            write_clip_state(all_envs)
        joint_pos, _ = command.reference_joint_state(all_envs)
        actions = (joint_pos[:, action_joints] - joint_action._offset) / joint_action._scale
        env.step(actions)
        sums += rewards._step_reward
        steps += 1
        # restart a clip at its end, or when the robot falls (tilted past 45 degrees) in joints mode
        gravity = robot.data.projected_gravity_b.torch
        fallen = gravity[:, 2] > -0.707 if args.mode == "joints" else torch.zeros_like(command.has_reached_end)
        done = (command.has_reached_end | fallen).nonzero().flatten()
        if len(done):
            done_sums[done] += sums[done]
            done_steps[done] += steps[done]
            passes[done] += 1
            if 0 in done.tolist():
                report(done_sums, done_steps, passes)
            sums[done], steps[done] = 0.0, 0
            restart(done)
        if not args.no_real_time:
            time.sleep(max(0.0, env.step_dt - (time.time() - start)))
