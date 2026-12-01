# H100 tactile simulation benchmark

[Open the benchmark webpage](https://g1-tactile-benchmarks.brisk-owl-2487.chatgpt.site) or start with the three PNGs in `figures/`. Only the Newton pad method and the standard box-foot compute control have been measured. This package includes the probe simulation, registered sensor source, walking benchmark harnesses, recorded force traces and a CPU analysis script.

## P2 · Fixed sole and vertical probe

Independent of any walking checkpoint. The bench uses Newton collisions with GPU SolverMuJoCo dynamics. A 2 mm radius spherical tip of mass 0.2 kg moves vertically against a fixed sole. Each foot has 17 × 6 rectangular cells on a 10 mm pitch. The left-foot probe offsets from cell 50 in ankle x/y (mm) are (0,0), (4.95,0), (5,0), and (5,5). Cell 56 is the +x neighbor, 51 is +y, and 57 is diagonal. The right foot is unloaded.

At 960 Hz, ramp net load from 0 to 5 N over 0.25–0.75 s, hold to 3.75 s, unload over 0.5 s, and record to 4.5 s. Net applied force is actuator force minus probe weight. During acceleration, the expected contact load is net applied force minus mass times vertical acceleration. For the steady figure, sum left-foot vertical force across cells each step, subtract exactly 5 N, and calculate bias and RMSE over 3.25 < t ≤ 3.75 s (480 samples). The simulator summary also reports errors against the recorded gravity-compensated input, which differs from exactly 5 N by about 0.1 µN. These are simulated force-balance and localization checks. Hardware accuracy requires independent measurements.

**Analyze now** from this folder with Python 3 and NumPy. Matplotlib is needed only for the optional plot.

```sh
python analyze.py --out analysis
python analyze.py --plot --out analysis
```

**Run our probe** with the lab's Newton-enabled IsaacLab environment, one visible CUDA GPU, and the package versions in `runtime.json`. Install the supplied `sensor/tactile_array/` directory under `source/isaaclab/isaaclab/sensors/` in a separate checkout, or use the identical sensor already present. Preserve file bytes for the probe's sensor hash check.

```sh
out=$(mktemp -d)
python p2/probe.py "$out"
```

**Compare your method.** Run the same four positions with the same force schedule. Return time in seconds, net applied force in N, per-cell or patch vertical force in N, validity and cell/patch coordinates in the sole frame. The NPZs under `data/<case>/` are working examples. The supplied analyzer reads `time_s[T]`, `valid[T]`, `net_applied_N[T]`, `force_w_N[T,2,102,3]` (left, right; world XYZ), and `cell_centers_ankle_m[102,3]`. For a matching grid, use `python analyze.py --plot --other /path/to/other/cases`. For a different native resolution, share the original coordinates and outputs so we can compare the same spatial regions. If your estimator consumes net contact force, please identify that input so we can interpret force conservation and spatial localization separately.

## P1 · Parallel walking simulation

`p1/bench_pad.py` is the timing code from the H100 archive with relocatable input/output paths. `p1/bench_box.py` implements the standard-foot control from the same harness. Run 1, 2, 4, …, 1024 worlds, no rendering, seed 42, 240 Hz physics, four physics steps per policy control. Warm up for 40 controls. Measure 160 synchronized physics calls in a separate pass from steady GPU utilization. Keep solver buffers matched. Above-pre-run VRAM = sampled device peak minus memory in use before the worker starts. Divide by environment count for amortized values. Timing ratio = tactile batch-step time / box batch-step time. This measures the combined effect of collision geometry and tactile sensing.

**P1 simulation inputs.** Use the lab's Newton-enabled multi-mimic checkout, registered G1 mimic task, trained walk/run/sprint checkpoint and 60 fps walking reference. The task ID, walking overrides, and logger are in `p1/launch.json`. The original checkout commit, checkpoint and motion hashes are in `runtime.json`. The checkpoint, motion, G1 base asset and IsaacLab installation are external dependencies. P2 and analysis of the recorded data can proceed independently.

From the bundle root, set paths for your site. Use one exclusively allocated H100. Set the UUID to the allocated GPU as reported by nvidia-smi.

```sh
export P1_GPU_UUID="GPU-<allocated-UUID>"
export P1_CHECKPOINT="/absolute/path/to/model_29999.pt"
export P1_MOTION="/absolute/path/to/motion_60fps.npz"
export ISAACLAB_ROOT="/absolute/path/to/IsaacLab-multi-mimic"
export BUNDLE="$(pwd -P)"
export P1_GEOM_DIR="$(mktemp -d)"
python - <<'PY'
import os, sys
from pathlib import Path
bundle = Path(os.environ["BUNDLE"])
sys.path.insert(0, str(bundle / "p1"))
from prepare_asset import prepare
prepare(Path(os.environ["ISAACLAB_ROOT"]), Path(os.environ["P1_GEOM_DIR"]), bundle / "p1/array-layout.json")
PY
cd "$ISAACLAB_ROOT"
P1_ASSET="$P1_GEOM_DIR/foot-array.usda" P1_OUTPUT="$P1_GEOM_DIR/pad" python "$BUNDLE/p1/bench_pad.py"
base=g1_29dof_rev_1_0_box_foot_improved_collision
P1_ASSET="$ISAACLAB_ROOT/source/isaaclab_assets/data/unitree/$base/$base.usda" P1_OUTPUT="$P1_GEOM_DIR/box" python "$BUNDLE/p1/bench_box.py"
```

For a new simulator, use the same measurement windows and device sampling for each batch size. Please return total peak and pre-run GPU memory, synchronized physics-step time, GPU utilization, GPU model, and solver configuration. The included P1 comparison table uses the archived pad metrics and ICE's box step times printed to 0.001 ms.

