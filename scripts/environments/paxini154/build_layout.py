# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Build the PX-FOOTRIX prototype from app coordinates and the stock pad102 USD layer."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.optimize import LinearConstraint, minimize

from pxr import Sdf

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[2] / "source/isaaclab_assets/data/unitree/g1_29dof_rev_1_0_box_foot_improved_collision"
BASE = ASSETS / "g1_29dof_tactile_pad102.usda"
OUTPUT = ASSETS / "g1_29dof_tactile_pad154.usda"
BASE_HASH = "419bb15b4d52ff9f0498377937d817eae49c6fcc17b40945b2c18a992cfbf4ef"


def pad_parents(layer):
    root = layer.GetPrimAtPath("/g1_29dof_rev_1_0/Geometry/pelvis")
    for side in ("left", "right"):
        prim = root
        for link in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"):
            prim = prim.nameChildren[f"{side}_{link}_link"]
        yield prim


def fit_sizes(xy, gap=0.10):
    """Minimize the squared change from 9.9 mm boxes at fixed centers (mm)."""
    distances = np.abs(xy[:, None] - xy[None, :])
    # Separate each nearby pair on its more widely spaced axis. The two convex
    # subproblems minimize shrinkage for this fixed assignment of axes.
    spans = distances.max(axis=2)
    first, second = np.where(np.triu(spans < 9.9 + gap, k=1))
    axes = distances[first, second].argmax(axis=1)
    sizes = np.full_like(xy, 9.9)
    for axis in (0, 1):
        a, b = first[axes == axis], second[axes == axis]
        constraints = np.zeros((len(a), len(xy)))
        constraints[np.arange(len(a)), a] = 0.5
        constraints[np.arange(len(a)), b] = 0.5
        limit = spans[a, b] - gap
        result = minimize(
            lambda s: np.sum((s - 9.9) ** 2),
            np.full(len(xy), 7.0),
            jac=lambda s: 2 * (s - 9.9),
            bounds=[(1.0, 9.9)] * len(xy),
            constraints=LinearConstraint(constraints, -np.inf, limit),
            method="SLSQP",
            options={"ftol": 1e-9},
        )
        if not result.success:
            raise RuntimeError(result.message)
        sizes[:, axis] = np.round(result.x, 5)
    separation = (distances - (sizes[:, None] + sizes[None, :]) / 2).max(axis=2)
    if np.min(separation[np.triu_indices(len(xy), 1)]) < gap - 0.00002:
        raise ValueError("Insufficient clearance between pads")
    return sizes


def build(offset, mirror_right):
    if hashlib.sha256(BASE.read_bytes()).hexdigest() != BASE_HASH:
        raise ValueError("Expected the full pad102 asset from Git LFS. Check version and git lfs pull.")
    layout = np.loadtxt(HERE / "layout.csv", delimiter=",", skiprows=1)
    np.testing.assert_array_equal(layout[:, 0], np.arange(154))
    np.testing.assert_array_equal(layout[:, 1], np.repeat([0, 1, 2], [47, 41, 66]))
    np.testing.assert_array_equal(layout[:, 2], np.r_[0:47, 0:41, 0:66])
    # App right -> G1 -Y, toes -> G1 +X. Mounting and app units are provisional.
    xy = layout[:, [4, 3]] * [1, -1]
    sizes = fit_sizes(xy)
    layer = Sdf.Layer.CreateAnonymous("paxini.usda")
    layer.ImportFromString(BASE.read_text(encoding="utf-8"))
    layer.pseudoRoot.SetInfo("metersPerUnit", 1.0)
    layer.pseudoRoot.SetInfo("kilogramsPerUnit", 1.0)
    layer.pseudoRoot.SetInfo("upAxis", "Z")
    for side, ankle in enumerate(pad_parents(layer)):
        children = ankle.nameChildren
        original = [children[f"tactile_pad_{i:03d}"] for i in range(102)]
        centers = np.array([p.attributes["xformOp:translate"].default for p in original]) * 1000
        center = (centers.min(axis=0) + centers.max(axis=0)) / 2
        aligned = xy - (xy.min(axis=0) + xy.max(axis=0)) / 2
        if side == 1 and mirror_right:
            aligned[:, 1] *= -1
        aligned += center[:2] + offset
        for i, (point, size) in enumerate(zip(aligned, sizes)):
            path = ankle.path.AppendChild(f"tactile_pad_{i:03d}")
            if i >= 102 and not Sdf.CopySpec(layer, original[0].path, layer, path):
                raise RuntimeError(str(path))
            pad = layer.GetPrimAtPath(path)
            pad.attributes["xformOp:translate"].default = (*map(float, point / 1000), float(center[2] / 1000))
            pad.attributes["xformOp:scale"].default = (*map(float, size / 1000), 0.005)
    OUTPUT.write_text(layer.ExportToString().rstrip() + "\n", encoding="utf-8", newline="\n")
    print(f"{OUTPUT.name}: 154 per side. Width range {sizes.min():.3f}–{sizes.max():.3f} mm")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offset-mm", type=float, nargs=2, default=[0, 0], help="G1 X Y offset after centering")
    parser.add_argument("--mirror-right", action="store_true", help="Reflect the right sole across its long axis")
    args = parser.parse_args()
    build(args.offset_mm, args.mirror_right)
