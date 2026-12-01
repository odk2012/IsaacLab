import csv
import hashlib
import inspect
import json
import os
import sys
import traceback
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pyglet
pyglet.options["headless"] = True

import numpy as np
import warp as wp
import newton
from newton.solvers import SolverMuJoCo
from isaaclab.sensors.tactile_array.tactile_pad_gpu import TactilePadGPU as Pad
from isaaclab.sensors.tactile_array.tactile_array_gpu import TactileArrayGPU
from isaaclab_newton.physics import NewtonManager

out = Path(sys.argv[1])
device = "cuda:0"
dt = 1.0 / 960
mass = 0.2
gravity = 9.81
sensor_hash = "1d4a0b6d4b5a32fbe683244dc395b42e705d883664e2ed99ad5132921015e148"

# Endpoints from the original 17 x 6 sole layout, in ankle coordinates.
xs = np.linspace(-0.04500000084147733, 0.11500000084147732, 17)
ys = np.linspace(-0.024999999441206455, 0.024999999441206455, 6)
centers = np.array([[x, y, -0.03289999988824127] for x in xs for y in ys])
half_x = 0.004950000052592334
pitch_x = xs[9] - xs[8]
pitch_y = ys[3] - ys[2]
cases = [
    ("center",           0.0,         0.0,         [50]),
    ("edge",             half_x,      0.0,         [50, 56]),
    ("two_cell_gap",     pitch_x / 2, 0.0,         [50, 56]),
    ("four_cell_corner", pitch_x / 2, pitch_y / 2, [50, 51, 56, 57]),
]

class Fixture:
    _scope = TactileArrayGPU._scope
    _setup_gpu = Pad._setup_gpu
    _update_buffers_impl = Pad._update_buffers_impl

    def __init__(self, solver):
        self.fixture_solver = solver
        self.device = device
        self._num_envs = 1
        self.cfg = SimpleNamespace(force_threshold=1.0)
        Pad._allocate_buffers(self)
        self.mask = wp.array([True], dtype=wp.bool, device=device)

    def _bind_solver(self):
        previous = getattr(NewtonManager, "_solver", None)
        try:
            NewtonManager._solver = self.fixture_solver
            Pad._bind_solver(self)
        finally:
            NewtonManager._solver = previous

    def sample(self):
        self._update_buffers_impl(self.mask)
        return self._data

def xf(position):
    return wp.transform(wp.vec3(*map(float, position)), wp.quat_identity())

def simulate(name, offset_x, offset_y, nearby):
    folder = out / name
    folder.mkdir()
    builder = newton.ModelBuilder()
    contact = newton.ModelBuilder.ShapeConfig(
        density=0, mu=1.0, mu_torsional=0.005, mu_rolling=0.0001,
        margin=0.0, gap=0.01,
    )
    origins = np.array([[0.0, -0.2, 0.1], [0.0, 0.2, 0.1]])
    feet = []
    identity = xf([0, 0, 0])
    for side, origin in zip(("left", "right"), origins):
        body = builder.add_link(
            xform=xf(origin), mass=1.0, lock_inertia=True,
            inertia=wp.mat33(.01,0,0, 0,.01,0, 0,0,.01), label=side+"_fixed_foot",
        )
        joint = builder.add_joint_fixed(
            parent=-1, child=body, parent_xform=xf(origin), child_xform=identity,
            collision_filter_parent=False, label=side+"_fixed_joint",
        )
        builder.add_articulation([joint], label=side+"_fixture")
        for cell, pos in enumerate(centers):
            builder.add_shape_box(
                body, xform=xf(pos), hx=.00495, hy=.00495, hz=.0025, cfg=contact,
                label=f"/World/envs/env_0/Robot/Geometry/{side}_ankle_roll_link/tactile_pad_{cell:03d}",
            )
        feet.append(body)

    initial = origins[0] + centers[50] + [offset_x, offset_y, -.0047]
    probe = builder.add_link(
        xform=xf(initial), mass=mass, lock_inertia=True,
        inertia=wp.mat33(1e-5,0,0, 0,1e-5,0, 0,0,1e-5), label="probe",
    )
    slider = builder.add_joint_prismatic(
        parent=-1, child=probe, axis=wp.vec3(0,0,1),
        parent_xform=xf(initial), child_xform=identity,
        target_ke=0, target_kd=0, damping=0, armature=0, friction=0,
        actuator_mode=newton.JointTargetMode.NONE,
        limit_lower=-float("inf"), limit_upper=float("inf"),
        collision_filter_parent=False, label="probe_slider",
    )
    builder.add_articulation([slider], label="probe_rig")
    builder.add_shape_sphere(probe, radius=.002, cfg=contact, label="probe_tip")

    model = builder.finalize(device=device)
    solver = SolverMuJoCo(
        model, use_mujoco_contacts=False, use_mujoco_cpu=False, integrator="euler",
        iterations=100, tolerance=1e-6, nconmax=4096, njmax=16384,
    )
    m, d = solver.mj_model, solver.mjw_data
    assert not solver._use_mujoco_contacts and not solver.use_mujoco_cpu
    assert not solver.mjw_model.opt.run_collision_detection
    assert m.nv == 1 and m.nu == 0 and np.allclose(m.opt.gravity, [0,0,-gravity])
    assert np.isclose(m.body_mass[int(m.jnt_bodyid[0])], mass)
    for key, expected in {
        "geom_friction": [1,.005,.0001], "geom_solref": [.02,1],
        "geom_solimp": [.9,.95,.001,.5,2], "geom_gap": .01,
        "geom_margin": 0, "geom_condim": 3,
    }.items():
        assert np.allclose(getattr(m, key), expected), key

    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    a, b = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, a)
    fixed = a.body_q.numpy()[feet].copy()
    control = model.control()
    sensor = Fixture(solver)
    dof = int(model.joint_qd_start.numpy()[slider])
    command = np.zeros(model.joint_dof_count, dtype=np.float32)

    n = 4320
    time = np.arange(1, n+1) * dt
    force = np.empty((n, 2, 102, 3), dtype=np.float32)
    applied = np.empty(n)
    speed = np.empty(n)
    accel = np.empty(n)
    valid = np.empty(n, dtype=bool)
    previous_v = 0.0

    for i, t in enumerate(time):
        fraction = np.clip((t-.25)/.5 if t <= 3.75 else 1-(t-3.75)/.5, 0, 1)
        command[dof] = mass*gravity + 5.0*fraction
        control.joint_f.assign(command)
        a.clear_forces()
        pipeline.collide(a, contacts)
        solver.step(a, b, control, contacts, dt)
        a, b = b, a

        data = sensor.sample()
        wp.synchronize_device(device)
        assert not sensor.health.any().item(), (name, i, sensor.health.tolist())
        force[i] = data.force_w[0].cpu().numpy()
        valid[i] = bool(data.valid[0].item())
        applied[i] = float(d.qfrc_applied.numpy()[0,0])
        speed[i] = float(d.qvel.numpy()[0,0])
        accel[i] = (speed[i] - previous_v) / dt
        previous_v = speed[i]
        assert abs(applied[i] - command[dof]) < 1e-4
        assert abs(float(d.qpos.numpy()[0,0])) < .02
        assert np.max(np.abs(a.body_q.numpy()[feet]-fixed)) < 1e-6
        assert int(np.max(d.nefc.numpy())) < int(d.njmax)

    net = applied - mass*gravity
    np.savez_compressed(
        folder/"sensor-data.npz", time_s=time, valid=valid, force_w_N=force,
        actuator_N=applied, net_applied_N=net, velocity_z_m_s=speed,
        acceleration_z_m_s2=accel, cell_centers_ankle_m=centers,
    )
    hold = (time > 3.25) & (time <= 3.75)
    assert hold.sum() == 480 and valid[hold].all(), "Incomplete hold window"
    f = force[hold].astype(np.float64)
    assert np.isfinite(f).all() and np.allclose(net[hold], 5.0, atol=1e-5)
    left = f[:,0,:,2]
    total = left.sum(axis=1)
    error = total - net[hold]
    means = left.mean(axis=0)
    outside = np.linalg.norm(f, axis=-1)
    outside[:,0,nearby] = 0.0
    result = dict(
        case=name, samples=int(hold.sum()), target_N=5.0,
        offset_mm=[1000*offset_x, 1000*offset_y],
        mean_net_applied_N=float(net[hold].mean()),
        left_sum_Fz_N=float(total.mean()), bias_N=float(error.mean()),
        mae_N=float(np.abs(error).mean()), rmse_N=float(np.sqrt(np.mean(error**2))),
        max_abs_error_N=float(np.abs(error).max()),
        max_balance_residual_N=float(np.abs(total-(net[hold]-mass*accel[hold])).max()),
        max_speed_m_s=float(np.abs(speed[hold]).max()),
        max_outside_cell_force_N=float(outside.max()),
        nearby_mean_Fz_N={str(j):float(means[j]) for j in nearby},
    )
    result["passed"] = (
        abs(total.mean()-5) <= .1 and result["max_balance_residual_N"] <= .1
        and result["max_speed_m_s"] < .001 and result["max_outside_cell_force_N"] <= .05
    )
    with (folder/"cell-means.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["side", "cell_id", "mean_Fz_N"])
        for side_id, side in enumerate(("left", "right")):
            writer.writerows((side, j, val) for j, val in enumerate(f[:,side_id,:,2].mean(axis=0)))
    (folder/"summary.json").write_text(json.dumps(result, indent=2))
    return result

report = {"completed": False, "cases": [], "sensor_sha256": sensor_hash}
try:
    sensor_file = Path(inspect.getfile(Pad))
    assert hashlib.sha256(sensor_file.read_bytes()).hexdigest() == sensor_hash, sensor_file
    with wp.ScopedDevice(device):
        for case in cases:
            print("START:", case[0], flush=True)
            result = simulate(*case)
            report["cases"].append(result)
            print(
                f"{result['case']}: applied={result['mean_net_applied_N']:.6f} N | "
                f"left sum={result['left_sum_Fz_N']:.6f} N | "
                f"RMSE={result['rmse_N']:.7f} N | cells={result['nearby_mean_Fz_N']}",
                flush=True,
            )
    report["completed"] = True
except Exception:
    report["error"] = traceback.format_exc()
    print(report["error"], flush=True)
finally:
    report["passed"] = report["completed"] and all(r["passed"] for r in report["cases"])
    (out/"summary.json").write_text(json.dumps(report, indent=2))
    archive = out/"p2-pad102-h100-results.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for path in [out/"runtime.json", out/"probe.py", out/"summary.json",
                     *sorted(out.glob("*/sensor-data.npz")), *sorted(out.glob("*/cell-means.csv")),
                     *sorted(out.glob("*/summary.json"))]:
            if path.is_file():
                z.write(path, path.relative_to(out))
    print("RESULT_ZIP:", archive, flush=True)

if not report["passed"]:
    raise SystemExit("P2_PAD102_FORCE_ACCURACY_NEEDS_REVIEW")
print("P2_H100_5N_CENTER_BOUNDARY_OK", flush=True)
