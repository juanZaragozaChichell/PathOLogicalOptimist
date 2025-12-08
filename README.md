PathOLogicalOptimist
====================

PathOLogicalOptimist accompanies the paper *[Evolution-based tool path and motion planning optimization for 5-axis CNC machining of free-form surfaces](https://www.sciencedirect.com/science/article/pii/S0010448525001125)*. The name is a tongue-in-cheek reminder that we optimistically search for the best tool paths in challenging CNC scenarios.

For collision checking and geometry setup, this project reuses (with minor tweaks) the ideas from *[Collision-free Tool Motion Planning for 5-Axis CNC Machining with Toroidal Cutters](https://www.sciencedirect.com/science/article/abs/pii/S0010448524000526)*; the original implementation lives in the repo [MillingAround](https://github.com/juanZaragozaChichell/MillingAround). Refer there for in-depth documentation; here we focus on the optimization use cases bundled in this repo.

## What’s here
- Collision kernels: `CylinderCollisionDetection.py` and `CylinderCollisionDetection_propeller.py` (Open3D-based cylinder/shank checks).
- Geometry and machining helpers: `point_milling_frontend*.py`, `point_milling_backend*.py`, and related mesh utilities.
- Optimizers:
  - `optimize_manta_ray_fitted_initial_theta.py`
  - `optimize_propeller.py`
  - `optimize_cavity.py`
  - `optimizer_search_paretto_front.py`
- Mesh assets under `models/`.
- Notebooks for fitting/visualization:
  - `fit_bezier_surface_to_manta_ray.ipynb`
  - `generate_video_stuff.ipynb`
- Data assets expected in the repo: STL meshes under `./models/...` and `approximated_tilt_manta_ray_10_passes.npy` at repo root.

## Installation
Create a fresh environment (tested on Python 3.11.7; e.g., `conda create -n pathologicaloptimist python=3.11`), activate it, then install dependencies:

```bash
pip install -r requirements.txt
```

The code expects the local modules (`point_milling_frontend*`, `point_milling_backend*`, collision modules) to be importable from the repo root.

## Outputs
- Numpy arrays for `G`, `phi`, `theta`, and (when applicable) `Q`, saved in the configured output folder.
- Console logs with collision scores, machining errors, path counts, and timing per iteration.

## Collision handling
- Shank/head collisions are detected via the `collision_detection_no_gaps*` routines. Newer code paths accept the `CollisionInformation` wrapper returned by the collision modules and fall back to raw matrices if needed.
- Meshes are loaded from `./models/...` and offset according to the configured tolerances.

## Usage tips
- Run any optimizer directly, e.g. `python optimize_propeller.py`; each script writes its own output folder and NPY snapshots.
- To process other geometries, adjust the mesh loading paths and constants at the top of the scripts.
- Machining error evaluation is the main bottleneck; use modest surface resolution during optimization and increase it only for final validation.
- If working with imported meshes (e.g., the propeller), avoid sharp edges: footpoints on very sharp features can be mislabeled as colliding or not due to checking with the normal vector.
- CMA-ES iteration counts and populations (`maxfeval`, `popsize`, seeds) can be tuned to trade off runtime vs. search quality.
- Although not necessary, it is convenient if the initial approximaiton is collision-free to ensure that the optimization process does not get stuck on a local minima of the objective function that happens to be colliding.

## Visual

![Evolution](./video_stuff/evolution.png)
