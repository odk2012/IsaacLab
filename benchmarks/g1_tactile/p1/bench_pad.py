import csv
import hashlib
import inspect
import json
import os
import statistics
import subprocess
import sys
import time
from functools import wraps
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["P1_OUTPUT"]).resolve()
ASSET = Path(os.environ["P1_ASSET"]).resolve()
LAUNCH = HERE / "launch.json"
LEVELS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def worker(n):
    import numpy as np
    import pyglet
    pyglet.options["headless"] = True
    import torch
    import warp as wp
    from newton.solvers import SolverMuJoCo
    from isaaclab_rl.entrypoints.backends import play_rsl_rl as play

    folder = ROOT / str(n)
    args = json.loads(LAUNCH.read_text())
    args[args.index("--checkpoint") + 1] = os.environ["P1_CHECKPOINT"]
    motion_index = next(i for i, arg in enumerate(args) if arg.startswith("env.commands.motion.motion_files="))
    args[motion_index] = "env.commands.motion.motion_files=" + json.dumps([os.environ["P1_MOTION"]])
    for flag, value in [("--num_envs", str(n)), ("--viz", "none")]:
        args[args.index(flag) + 1] = value
    assert "--video" not in args and "physics=newton_mjwarp" in args
    save(folder / "args.json", args)

    # Same solver buffer settings used in the completed 102-pad flat demo.
    original_init = SolverMuJoCo.__init__
    sig = inspect.signature(original_init)

    @wraps(original_init)
    def with_capacity(self, *a, **kw):
        bound = sig.bind(self, *a, **kw)
        for key, minimum in [("nconmax", 4096), ("njmax", 32768)]:
            old = bound.arguments.get(key, sig.parameters[key].default)
            bound.arguments[key] = max(minimum, int(old or 0))
        original_init(*bound.args, **bound.kwargs)

    SolverMuJoCo.__init__ = with_capacity

    original_prepare = play.pre_launch_video_config

    def prepare(cfg, cli):
        original_prepare(cfg, cli)
        from isaaclab.sensors.tactile_array.tactile_pad_gpu import TactilePadGPUCfg
        cfg.scene.robot.spawn.usd_path = str(ASSET)
        cfg.scene.tactile_pad_gpu = TactilePadGPUCfg(
            prim_path="{ENV_REGEX_NS}/Robot", force_threshold=1.0
        )
        cfg.scene.lazy_sensor_update = True
        cfg.sim.visualizer_cfgs = []
        assert cfg.decimation == 4 and abs(cfg.sim.dt - 1 / 240) < 1e-9

    play.pre_launch_video_config = prepare
    state = {}
    original_create = play.create_isaaclab_env

    def create_env(*a, **kw):
        result = original_create(*a, **kw)
        state["env"] = result.unwrapped
        return result

    play.create_isaaclab_env = create_env
    original_runner = play.create_rsl_rl_runner

    def create_runner(*a, **kw):
        result = original_runner(*a, **kw)
        result.export_policy_to_jit = lambda *a, **kw: None
        result.export_policy_to_onnx = lambda *a, **kw: None
        return result

    play.create_rsl_rl_runner = create_runner

    @torch.inference_mode()
    def measure(step, *, dt, args_cli, env_cfg):
        env = state["env"]
        pad = env.scene.sensors["tactile_pad_gpu"]

        def sync():
            torch.cuda.synchronize(pad.device)

        for _ in range(40):
            step()
            data = pad.data
        sync()

        assert data.force_w.shape == (n, 2, 102, 3), data.force_w.shape
        assert len(pad.bindings) == n * 204, len(pad.bindings)
        d = pad.solver.mjw_data
        bad = torch.zeros_like(pad.health)
        loaded = torch.zeros(n, device=pad.device, dtype=torch.bool)
        peak_rows = torch.zeros((), device=pad.device, dtype=torch.int64)
        rows = wp.to_torch(d.nefc)

        def sample():
            step()
            data = pad.data
            bad.copy_(torch.maximum(bad, pad.health))
            loaded.logical_or_(data.valid & data.in_contact.flatten(1).any(1))
            peak_rows.copy_(torch.maximum(peak_rows, rows.max().long()))

        # Normal walking throughput. Synchronize only at block boundaries.
        sync()
        start = time.monotonic()
        controls = 0
        while controls < 120 or time.monotonic() - start < 6:
            for _ in range(20):
                sample()
            sync()
            controls += 20
        end = time.monotonic()

        assert not bad.any().item(), ("sensor health", bad.tolist())
        assert loaded.all().item(), ("envs with loaded pads", int(loaded.sum()), n)
        assert int(peak_rows) < int(d.njmax), ("constraint capacity", int(peak_rows), d.njmax)

        # Separate pass for completed, synchronous physics-call latency.
        # This instrumentation is outside the GPU utilization window.
        original_step = env.sim.step
        times = []

        def timed_step(*a, **kw):
            sync()
            t = time.perf_counter()
            result = original_step(*a, **kw)
            sync()
            times.append(1000 * (time.perf_counter() - t))
            return result

        env.sim.step = timed_step
        try:
            for _ in range(40):
                sample()
        finally:
            env.sim.step = original_step

        assert len(times) == 160, ("expected 40 x 4 physics calls", len(times))
        assert not bad.any().item(), bad.tolist()
        assert int(peak_rows) < int(d.njmax)
        assert torch.isfinite(pad.data.force_w).all().item()

        mean_ms = statistics.mean(times)
        save(folder / "physics-samples-ms.json", times)
        save(folder / "metrics.json", dict(
            window_start=start,
            window_end=end,
            controls=controls,
            physics_calls_timed=len(times),
            physics_ms_mean=mean_ms,
            physics_ms_p50=statistics.median(times),
            physics_ms_p95=float(np.percentile(times, 95)),
            physics_ms_per_env=mean_ms / n,
            control_ms=(end - start) * 1000 / controls,
            env_controls_per_s=n * controls / (end - start),
            contact_capacity=int(d.naconmax),
            constraint_capacity_per_world=int(d.njmax),
            max_constraint_rows_observed=int(peak_rows),
            bindings=len(pad.bindings),
        ))

    play.run_playback = measure
    rc = play.run(args)
    if rc or not (folder / "metrics.json").is_file():
        raise RuntimeError(f"Playback did not complete: {rc}")


def smi(*args):
    return subprocess.check_output(["nvidia-smi", "-i", os.environ["P1_GPU_UUID"], *args], text=True).strip()


def gpu():
    line = smi("--query-gpu=memory.used,utilization.gpu",
               "--format=csv,noheader,nounits")
    return [int(x.strip()) for x in line.split(",")]


def main():
    ROOT.mkdir(parents=True, exist_ok=False)
    for path in (ASSET, LAUNCH):
        if not path.is_file():
            raise FileNotFoundError(f"Original flat walking demo file missing: {path}")

    info = smi("--query-gpu=uuid,name,driver_version,memory.total",
               "--format=csv,noheader")
    assert len(info.splitlines()) == 1 and "H100" in info, info
    os.environ.update(WANDB_MODE="disabled")
    save(ROOT / "setup.json", dict(
        gpu=info,
        asset=str(ASSET),
        source_launch=str(LAUNCH),
        asset_sha256=hashlib.sha256(ASSET.read_bytes()).hexdigest(),
        env_counts=LEVELS,
    ))

    results = []
    try:
        for n in LEVELS:
            folder = ROOT / str(n)
            folder.mkdir()
            baseline, _ = gpu()
            other = smi("--query-compute-apps=pid,process_name", "--format=csv,noheader")
            (folder / "other-compute-before.txt").write_text(other)
            print(f"START {n} envs | baseline {baseline} MiB | log {folder}/run.log",
                  flush=True)
            if other:
                print("OTHER GPU COMPUTE BEFORE RUN:", other, flush=True)

            samples = []
            with (folder / "run.log").open("w") as log, (folder / "gpu.csv").open("w") as raw:
                writer = csv.writer(raw)
                writer.writerow(["monotonic_s", "device_used_MiB", "gpu_util_pct"])
                proc = subprocess.Popen(
                    [sys.executable, "-u", __file__, str(n)],
                    stdout=log, stderr=subprocess.STDOUT,
                )
                try:
                    while proc.poll() is None:
                        mem, util = gpu()
                        row = (time.monotonic(), mem, util)
                        samples.append(row)
                        writer.writerow(row)
                        time.sleep(0.20)
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        proc.wait()

            if proc.returncode:
                tail = (folder / "run.log").read_text(errors="replace").splitlines()[-20:]
                print("\n".join(tail), flush=True)
                raise RuntimeError(f"{n} envs stopped, exit={proc.returncode}. See {folder}/run.log")

            m = json.loads((folder / "metrics.json").read_text())
            steady = [s for s in samples if m["window_start"] + 1 <= s[0] <= m["window_end"]]
            assert len(steady) >= 3, ("insufficient steady GPU samples", len(steady))
            peak = max(s[1] for s in samples)
            m.update(
                envs=n,
                baseline_MiB=baseline,
                device_peak_MiB=peak,
                device_peak_MiB_per_env=peak / n,
                peak_minus_baseline_MiB_per_env=(peak - baseline) / n,
                steady_peak_MiB=max(s[1] for s in steady),
                gpu_util_mean_pct=statistics.mean(s[2] for s in steady),
                steady_gpu_samples=len(steady),
                other_compute_before=bool(other),
            )
            results.append(m)
            with (ROOT / "summary.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=m.keys())
                writer.writeheader()
                writer.writerows(results)
            print(f"PASS {n} | physics {m['physics_ms_mean']:.3f} ms | "
                  f"peak {peak} MiB | GPU {m['gpu_util_mean_pct']:.1f}%", flush=True)

        print("P1_PAD102_SWEEP_OK", flush=True)
    finally:
        archive = ROOT / "p1-pad102-results.zip"
        with ZipFile(archive, "w", ZIP_DEFLATED) as z:
            for path in sorted(ROOT.rglob("*")):
                if path.is_file() and path != archive:
                    z.write(path, path.relative_to(ROOT))
        print("PASSED_ENVS:", [r["envs"] for r in results], flush=True)
        print("RESULT_ZIP:", archive, flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        worker(int(sys.argv[1]))
    else:
        main()
