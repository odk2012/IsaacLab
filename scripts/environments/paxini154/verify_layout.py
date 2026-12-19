# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Check the composed G1 geometry and isolate each sole for CPU MuJoCo tests."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from build_layout import BASE, HERE, OUTPUT

from pxr import Usd, UsdGeom, UsdPhysics


def load_layout(path, n):
    stage = Usd.Stage.Open(str(path))
    units = stage
    if path == BASE and not UsdGeom.StageHasAuthoredMetersPerUnit(stage):
        # Legacy pad102 is an overlay. Verify the source robot's units explicitly.
        units = Usd.Stage.Open(str(BASE.with_name(BASE.parent.name + ".usda")))
    assert UsdGeom.GetStageMetersPerUnit(units) == 1 and UsdGeom.GetStageUpAxis(units) == "Z"
    soles = []
    for side in ("left", "right"):
        ankles = [
            prim
            for prim in stage.Traverse()
            if prim.GetName() == side + "_ankle_roll_link" and prim.GetChild("tactile_pad_000")
        ]
        assert len(ankles) == 1, side
        ankle = ankles[0]
        assert not ankle.GetChild("box").IsActive()
        geoms = [p for p in ankle.GetChildren() if p.HasAPI(UsdPhysics.CollisionAPI)]
        assert len(geoms) == n, (side, len(geoms))
        pads = []
        for i in range(n):
            pad = ankle.GetChild(f"tactile_pad_{i:03d}")
            assert pad.IsA(UsdGeom.Cube) and UsdPhysics.CollisionAPI(pad).GetCollisionEnabledAttr().Get()
            mat = np.array(UsdGeom.Xformable(pad).GetLocalTransformation())
            size = UsdGeom.Cube(pad).GetSizeAttr().Get()
            pads.append(np.r_[mat[3, :3], np.diag(mat)[:3] * size] * 1000)
        pads = np.array(pads)
        np.testing.assert_allclose(pads[:, 2] - pads[:, 5] / 2, -35.4, atol=1e-5)
        soles.append(pads)
    return soles


def metrics(pads):
    centers, sizes = pads[:, :2], pads[:, 3:5]
    delta = np.abs(centers[:, None] - centers[None, :])
    gap = np.max(delta - (sizes[:, None] + sizes[None, :]) / 2, axis=-1)
    pairs = np.triu_indices(len(pads), 1)
    assert gap[pairs].min() > 0.0999
    return {
        "center_span_mm": np.ptp(centers, axis=0).round(4).tolist(),
        "extent_mm": ((centers + sizes / 2).max(0) - (centers - sizes / 2).min(0)).round(4).tolist(),
        "min_gap_mm": round(float(gap[pairs].min()), 5),
        "area_mm2": round(float(sizes.prod(axis=1).sum()), 2),
        "overlap_pairs_if_uniform_9_9_mm": int((delta.max(axis=2)[pairs] < 9.9 - 1e-5).sum()),
    }


def fixture(pads, probe):
    boxes = []
    for i, pad in enumerate(pads / 1000):
        x, y, z, length, width, height = pad
        boxes.append(
            f'<geom name="cell{i}" type="box" pos="{x} {y} {z}" '
            f'size="{length / 2} {width / 2} {height / 2}" solref=".005 1"/>'
        )
    cells = "".join(boxes)
    if probe:
        # Press up on the underside. Use one constrained vertical slide at each center.
        world = f"""{cells}<body name="probe" pos="0 0 -0.0374">
          <joint type="slide" axis="0 0 1"/>
          <geom name="tip" type="sphere" size=".002" mass=".1" solref=".005 1"/>
        </body>"""
    else:
        world = f"""<geom type="plane" size="1 1 .1" solref=".005 1"/>
        <body pos="0 0 .0354"><joint type="slide" axis="0 0 1"/>
          <inertial mass="17.5" pos="0 0 0" diaginertia=".1 .1 .1"/>{cells}</body>"""
    xml = f'<mujoco><option timestep=".001" gravity="0 0 0"/><worldbody>{world}</worldbody></mujoco>'
    model = mj.MjModel.from_xml_string(xml)
    return model, mj.MjData(model)


def verify_load(pads):
    model, state = fixture(pads, False)
    state.qfrc_applied[0] = -17.5 * 9.81
    mj.mj_step(model, state, nstep=180)
    support = 0.0
    wrench = np.empty(6)
    for j, contact in enumerate(state.contact):
        mj.mj_contactForce(model, state, j, wrench)
        support += (contact.frame.reshape(3, 3).T @ wrench[:3])[2]
    assert abs(support - 17.5 * 9.81) < 0.01, support
    return round(float(support), 6)


def verify_probes(pads):
    model, state = fixture(pads, True)
    errors = []
    for i, (x, y) in enumerate(pads[:, :2] / 1000):
        model.body("probe").pos[:2] = [x, y]
        mj.mj_resetData(model, state)
        state.qfrc_applied[0] = 5.0
        mj.mj_step(model, state, nstep=130)
        assert state.ncon == 1, (i, state.ncon)
        contact = state.contact[0]
        assert set(contact.geom) == {model.geom("tip").id, model.geom(f"cell{i}").id}, i
        wrench = np.zeros(6)
        mj.mj_contactForce(model, state, 0, wrench)
        sign = 1 if contact.geom[1] == model.geom(f"cell{i}").id else -1
        force = sign * contact.frame.reshape(3, 3).T @ wrench[:3]
        errors.append(np.linalg.norm(force - [0, 0, 5]))
    assert max(errors) < 0.01
    return {"tested": len(errors), "max_vector_error_N": float(max(errors))}


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    results = {"cpu_mujoco": mj.__version__}
    layout = np.loadtxt(HERE / "layout.csv", delimiter=",", skiprows=1)
    for n, path in ((102, BASE), (154, OUTPUT)):
        soles = load_layout(path, n)
        for side, pads in zip(("left", "right"), soles):
            if n == 154:
                expected = layout[:, [4, 3]] * [1, -1]
                actual = pads[:, :2]
                if side == "right" and np.corrcoef(actual[:, 1], expected[:, 1])[0, 1] < 0:
                    expected[:, 1] *= -1
                np.testing.assert_allclose(actual - actual.mean(0), expected - expected.mean(0), atol=1e-5)
            key = f"{side}{n}"
            results[key] = dict(metrics(pads), support_N=verify_load(pads), probes=verify_probes(pads))
            print(key, results[key], flush=True)
            np.savetxt(
                out / (key + ".csv"),
                np.column_stack((np.arange(n), pads)),
                delimiter=",",
                header="id,x_mm,y_mm,z_mm,length_mm,width_mm,height_mm",
                comments="",
                fmt="%.6f",
            )
    (out / "geometry.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
