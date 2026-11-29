# Benchmarks

> This benchmark tooling was developed with AI assistance.

Runs the project's existing `PolynomiographyCli` commands to compare CPU/GPU
rendering, direct polynomial evaluation versus Horner, and memory layout/buffer reuse.

## Setup

Use a Release build with oneAPI and the project's GLFW/OpenGL dependencies.
Adjust the oneAPI path for your installation. Python 3.11 or newer is required.

```bash
source /opt/intel/oneapi/2025.3/oneapi-vars.sh
git submodule update --init --recursive
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=icpx -DCMAKE_PREFIX_PATH=/opt/intel/oneapi/2025.3
cmake --build build -j2
ctest --test-dir build --output-on-failure
python3 -m venv benchmarks/.venv
source benchmarks/.venv/bin/activate
python -m pip install -r benchmarks/requirements.txt
```

## Run

From the repository root, with the Python environment active:

```bash
python benchmarks/run.py --binary build/PolynomiographyCli \
  --backends cpu gpu --threads 1 6 --output benchmarks/runs/comparison
python benchmarks/plot.py benchmarks/runs/comparison
```

The runner validates results and writes summaries automatically. Output directories
must be new; without `--output`, a timestamped directory is created under `runs/`.
Generated runs and plots are ignored by Git. Close other compute workloads first.

| Suite | Measures |
| --- | --- |
| `--suite render` | Newton resolution sweep and six root-finding methods |
| `--suite evaluation` | Direct/Horner value and derivative evaluation |
| `--suite layout` | Fresh AoS, fresh SoA and reused SoA |
| `--suite all` | All suites (default) |

Defaults: CPU only, sizes 256/512/1024, degrees 3/8/16/32/64, three warmups and
ten measured calls. Customize with `--sizes`, `--degrees`, `--threads`, `--warmup`
and `--repeats`. For a quick CPU check, use `--backends cpu --threads 1 --sizes 16 --degrees 3 16 --warmup 2 --repeats 3`.

GPU runs use `level_zero:gpu` (`--selector` overrides it), perform small CPU/GPU
checks first, and stop on errors without retrying. CPU and GPU phases are sequential.
For older layout comparisons, pass `--baseline-binary /path/to/PolynomiographyCli`;
keep its matching `libPolynomiographyCore.so` beside it and use the same toolchain.

## Reading results

- `kernel_ms`: profiled GPU execution only.
- `solve_ms`: evaluation plus submission/wait overhead, excluding allocation/copying.
- `compute_ms`: numerical allocation and computation; evaluation also includes result copying and USM cleanup.
- `wall_ms`: full render call including host coloring; use this for layout/reuse comparisons.

Queue creation, file export and OpenGL presentation are excluded. Plots show medians
and min/max ranges. Polynomial evaluation runs no root-finding iterations; its kernel
speedup is not a full-application speedup.

Each run preserves scenes, raw CSVs, commands, build/device metadata and hashes.
`validate.py` and `summarize.py` can recheck an existing run. Correctness checks
cover evaluation error, output consistency and buffer reuse; `PolynomialTests`
independently checks Horner's value and derivatives against long-double power sums.
