# gsim 0.10.0

[![codecov](https://codecov.io/gh/gdsfactory/gsim/branch/main/graph/badge.svg)](https://codecov.io/gh/gdsfactory/gsim)

> Electromagnetic simulation for photonics and electronics, powered by [GDSFactory+](https://gdsfactory.com)

![gsim-logo](./docs/assets/img/gsim-small.png)

## Overview

gsim connects GDSFactory layout designs to multiple EM solvers for photonic and electronic simulation. It handles
geometry extraction, mesh generation, port configuration, and cloud execution so you can go from GDS to S-parameters
with minimal boilerplate.

## Solvers

| Module         | Solver                                                          | Method | Use Case                                               |
| -------------- | --------------------------------------------------------------- | ------ | ------------------------------------------------------ |
| `gsim.fdtd`    | GDSFactory FDTD                                                 | FDTD   | PDK-native mesh and runtime configuration generation   |
| `gsim.palace`  | [Palace](https://awslabs.github.io/palace/)                     | FEM    | RF/microwave, impedance extraction, driven simulations |
| `gsim.meep`    | [Meep](https://meep.readthedocs.io/)                            | FDTD   | Photonic components, S-parameters, mode propagation    |
| `gsim.thermal` | [femwell](https://helgegehring.github.io/femwell/) + scikit-fem | 2D FEM | Thermo-optic heaters: P_π, switching time, crosstalk   |

## Features

- **Layer stack extraction** — build 3D geometry from PDK layer stacks
- **Port configuration** — convert GDSFactory ports into solver-compatible definitions
- **Mesh generation** — GMSH finite-element meshes with configurable quality presets (Palace)
- **Cloud execution** — upload, run, and download results via `gsim.gcloud`
- **Visualization** — solver-agnostic 3D/2D component preview (PyVista, Matplotlib)

## Installation

```bash
pip install gsim
```

The thermal solver needs the `femwell` extra:

```bash
pip install "gsim[femwell]"
```

For local Palace execution on Linux x86_64, gsim can auto-download and cache a prebuilt Palace CPU binary on first use.
No additional package installation is required. If you prefer to supply a binary yourself, set `PALACE_BIN` (path to an
executable) or put `palace` on your `PATH`; a Palace SIF image may be given via `PALACE_SIF` for Apptainer-based runs.

For development (requires [uv](https://docs.astral.sh/uv/)):

```bash
git clone https://github.com/gdsfactory/gsim
cd gsim
uv sync --dev
```

Or use the justfile:

```bash
just dev
```

## Documentation

See the [documentation](https://gdsfactory.github.io/gsim/) for API reference and examples.

## Releasing

On a release branch, run `just bump <version>` (or `tbump --only-patch <version>`) and open a pull request with the
version changes. After merging into `main`, the Test workflow waits for all platform tests and coverage to pass, checks
that the package, runtime, README, and tbump versions agree, then creates the version tag and starts the Release
workflow. That workflow publishes to PyPI and GitHub and refreshes the documentation. No manual tag push is needed.

Ordinary merges with no version change do not publish. To retry a failed automatic tag or dispatch, rerun the failed
Test workflow job. To retry a failed publication, rerun the Release workflow; already uploaded PyPI files are skipped.
Manually pushing a version tag continues to start the Release workflow.

## License

[Apache-2.0](LICENSE)
