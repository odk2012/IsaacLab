# G1 tactile soles on Newton MJWarp

Use an Isaac Lab environment with Git LFS assets available. From the repository root, in the same
shell or container that launches the simulation, run the following commands with a 50 Hz G1 walking clip.

```bash
git lfs pull --include="source/isaaclab_assets/data/unitree/g1_29dof_rev_1_0_box_foot_improved_collision/**"
export G1_TACTILE_LAYOUT=paxini154
python scripts/environments/check_foot_load_targets.py --force-task \
    --motion-file /path/to/motion.npz --output logs/check154
```

Omit `--motion-file` if the full LAFAN training set is installed. Omit `--force-task` for plain Walk.
Expect 308 bindings per environment and a force tensor shaped `(1, 2, 154, 3)` for this single-environment
check. The script uses zero actions. It checks the sensor bindings, validity and force errors for known
targets. This does not evaluate a trained policy. For the original geometry use `G1_TACTILE_LAYOUT=pad102`
or unset the variable. Keep the same layout in training and evaluation when comparing runs.

## Layout and limits

`layout.csv` records PX-FOOTRIX app coordinates in millimeters in the original cell order.
Heel IDs are 0–46, midfoot 47–87 and forefoot 88–153. The app's long axis maps to ankle +X and
app +X to ankle −Y. Both soles use the same template centered at (35, 0) mm. Verify physical mounting,
handedness and cell order by individual presses before interpreting hardware data.

The overlay disables the original box. Each pad is 5 mm thick with its bottom at −35.4 mm.
The boxes shrink around fixed centers to keep at least 0.10 mm clearance within rounding tolerance.
The array spans approximately 217.3 × 84.2 mm compared with 169.9 × 59.9 mm for pad102.
This changes the support footprint. The rigid boxes approximate sensor locations and do not model
rubber compliance, sensor gain or the calibrated readout from offline experiments.

## Geometry and CPU checks

The 154-cell overlay is included in Git LFS. To check both composed USDs using NumPy, SciPy,
OpenUSD and MuJoCo, run

```bash
python scripts/environments/paxini154/verify_layout.py logs/sole-check
```

This reads the colliders from each USD and tests isolated soles against a plane and a 5 N probe at each
cell center in CPU MuJoCo. To regenerate the overlay from the LFS pad102 layer and the CSV, run
`python scripts/environments/paxini154/build_layout.py`. Regeneration replaces the 154-cell file.
