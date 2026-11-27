# CT trajectory benchmark scenes

`ctscenes` generates CT scenes of real part geometries with controlled difficulty dials, for benchmarking trajectory (view) planning
in cone-beam CT.

![Four families at their lowest and highest level](docs/images/overview.png)

Every scene is a technical 3D-printing model from [Thingi10K](https://ten-thousand-models.appspot.com/), mounted
on a turntable and filled with defects that follow from how the part was built: planar lack-of-fusion voids in
the build layers, near-surface contour voids parallel to the walls, pore clusters and dense inclusions. A
**family** takes one such base scene and changes exactly one factor in four levels, with everything else held
fixed. The level is given in physical units, so results can be reported per factor and level.

| Family | Name | Dial | Levels |
|---|---|---|---|
| F1 | `occlusion` | spectral transmission of a steel block beside the part | 1, 0.3, 0.05, 0.005 |
| F2 | `oversize` | part length along x relative to the field of view | 0.8, 1.2, 2, 3 |
| F3 | `remount_tilt` | tilt of the build direction from the turntable axis | 0°, 10°, 20°, 35° |
| F4 | `contour_angle` | angle between a contour defect's wall normal and the build direction | 0°, 30°, 60°, 90° |

The package also contains

* voxelization of any scene to an attenuation volume, and its ground truth on the reconstruction grid;
* monochromatic and polychromatic projection (120 kVp tungsten spectrum, beam hardening, Poisson noise) and
  SART reconstruction through [diffct-mlx](https://pypi.org/project/diffct-mlx/), on Apple silicon (MLX) or NVIDIA
  GPUs (torch);
* seven baseline trajectories that see only what a real system knows, the part and the fixture, never the
  defects;
* a defect-contrast score per reconstruction;
* features computable before scanning, such as the share of rays the block nearly stops.

## Install

```bash
git clone https://github.com/Linda-SophieSchneider/ct-trajectory-benchmark-scenes
cd ct-trajectory-benchmark-scenes
pip install -e .            # scenes, voxelization, baselines, features (numpy, scipy)
pip install -e ".[mlx]"     # + projection and reconstruction on Apple silicon
pip install -e ".[cuda]"    # + projection and reconstruction on NVIDIA GPUs
pip install -e ".[viz]"     # + preview figures
```

Host meshes are not included. They are downloaded on first use from the
[Thingi10K mirror on Hugging Face](https://huggingface.co/datasets/Thingi10K/Thingi10K), checked against a SHA-256,
and cached in `~/.cache/ctscenes` (set `CTSCENES_DATA` to change this). `ctscenes fetch-meshes` downloads all 474
at once, about 170 MB.

## Use

```python
import ctscenes

levels = ctscenes.generate("occlusion", seed=190012)   # four scene dicts, or None for an unusable seed
vol = ctscenes.voxelize(levels[3])                      # (z, y, x) attenuation in 1/mm, 208^3 voxels of 0.28 mm
ctscenes.save(levels[3], "scene.json")

seeds = ctscenes.find_seeds("oversize", n=10, start=0)  # seeds that give a complete family

from ctscenes.baselines import plan_all
views, _ = plan_all(levels[3], k=80, emax=35.0)        # source positions (80, 3) per baseline
```

With diffct-mlx installed, the whole loop of planning, simulation, reconstruction and scoring for one family is

```python
from ctscenes.evaluate import run_family
res = run_family(levels, budgets=(40, 80), poly=True)
res["levels"]["3"]["budgets"]["80"]["saddle"]["scores"]["C_plates"]
```

or from the command line

```bash
ctscenes generate occlusion --n 5 --start 0 --out scenes/
ctscenes preview occlusion --seed 190012 --out f1.png
ctscenes run occlusion --seed 190012 --budgets 40 80 --poly --out f1.json
```

To benchmark your own planner, take the scene from `ctscenes.baselines.prior_scene(problem)`, which holds the host
and the block but no defects, return source positions of shape (k, 3) on a sphere of 500 mm radius, and score
them with `ctscenes.sim` and `ctscenes.evaluate.Scorer` as in `examples/quickstart.py`.

## Scenes

A scene is a JSON-serializable dict. `scene["shapes"][0]` is the host mesh with its pose and attenuation,
further shapes are dense inclusions (`clutter_*`) and the fixture block (`blocker_*`), and `scene["features"]`
holds the defects. `descriptors` records the source model, mount and draws, and `factor` the level of the
family's dial.

Hosts with `thing_id % 5 == 0` form a held-out split. `generate(..., split="train")`, the default, excludes them,
`split="held_out"` uses only them, so planners tuned on one split can be tested on unseen geometries.

## Levels

| | F1 occlusion | F2 oversize |
|---|---|---|
| | ![](docs/images/F1.png) | ![](docs/images/F2.png) |
| | **F3 re-mount tilt** | **F4 contour angle** |
| | ![](docs/images/F3.png) | ![](docs/images/F4.png) |

## Simulation model

Point source at 500 mm, flat detector at 900 mm with 256 × 256 pixels of 0.5 mm, field of view 71 mm. Projection
data are computed on a grid of 0.14 mm with a Siddon projector, reconstruction runs on 0.28 mm with a footprint
projector, which avoids the inverse crime. Noise is Poisson with 10⁵ unattenuated photons per pixel. The
polychromatic model uses a Kramers spectrum at 120 kVp with 1 mm Al filtration and material classes host,
inclusion and block, each with energy-dependent attenuation from frozen xraydb tables, and is linearized for the
host material. Scatter, detector blur and electronic noise are not modelled, so strong occlusion is if anything
milder here than on a real scanner. Oversize parts are reconstructed in two steps, a coarse pass over the whole
part and a fine pass in the central cube.

## What the dials do

In small development runs, with one or two seeds per family, only occlusion lowered the defect contrast of every
trajectory markedly at 40 or more views. Oversize, re-mount tilt and contour angle changed it little at those
budgets. These are smoke tests, not a calibrated study. The dials are offered as controlled factors, and their
effect on a given planner and budget is for the user to measure.

## Baselines

| Name | Knows | Idea |
|---|---|---|
| `circle` | geometry | circular orbit in the turntable plane |
| `tilted` | build direction | great circle normal to the build direction, tilted at most `emax` |
| `saddle` | nothing | sinusoidal orbit, two cycles per turn, amplitude `emax` |
| `orbit_search` | part, block, defect prior | best member of a parametric orbit family |
| `prior_greedy` | part, block, defect prior | greedy view selection for likely defect orientations |
| `tuy_greedy` | part, block | greedy view selection for data completeness |
| `defect_aware_greedy` | true defects | reference only, not an upper bound, do not rank it |

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The simulation tests are skipped without diffct-mlx.

## Licenses

The code is under the license in `LICENSE`. The host meshes are not redistributed. Each keeps its own license,
mostly Creative Commons with attribution, some non-commercial and a few GPL, listed per model with author and
source in `src/ctscenes/data/thingi10k_manifest.json`. `ctscenes.meshes.attribution(problem)` returns them for a
scene. Thingi10K is described in Q. Zhou and A. Jacobson, Thingi10K: A Dataset of 10,000 3D-Printing Models,
arXiv:1605.04797, 2016.
