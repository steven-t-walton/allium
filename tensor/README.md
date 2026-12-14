# Tensor train sweep for allium

An optional component of allium: a transport sweep that stores the angular
intensity of each element and each sector of directions (a quadrant in 2D) as a
tensor train (TT) over polar angle, azimuthal angle, the element's DG degrees of
freedom and energy group, and the HOLO thermal radiative transfer driver
`tensor_green` that uses it. Space is not compressed: the sweep is allium's
`SweepScheduler` with a TT element kernel (`TTSectorKernel`), so it keeps the
spatial parallelism of the dense sweep. Each element solve forms all local
(direction, group) systems densely, applies the negative flux fixup, and
compresses the result by TT-SVD before advancing downstream; the moments for the
second moment LO system are contracted directly from the cores.

`doc/algorithm_notes.md` summarizes the algorithmic choices (local solves and
compression, group scaling, positivity, outer iteration) and points to the
paper for details; `doc/UPSTREAM_ISSUES.md` lists issues found in allium and
BoBa while developing it.

## Building

Requires [BoBa](https://github.com/llnl/BoBa) (TT library; compiled here from its
source tree; commit bbc1263 or later, which fixes DMRG cross for four or more modes,
used by `tensor_sweep.method = "cross"`; tested with 039b673) and
[Eigen](https://eigen.tuxfamily.org). Configure allium as usual and add:

```
cmake .. -DENABLE_TENSOR=ON \
  -DBOBA_DIR=<BoBa source dir> -DEIGEN_INCLUDE_DIR=<dir containing Eigen/> \
  -DTENSOR_CXX_FLAGS="-march=sapphirerapids -mno-avx512f"
```

`TENSOR_CXX_FLAGS` applies to the tensor targets only. The dense kernels of the
sweep (Eigen on small unfoldings and 4 x 4 local solves) run 5 to 10 percent
faster with 256 bit vectors than with AVX-512 on Intel Sapphire Rapids, so there
disable AVX-512 as above; `-mprefer-vector-width=256` alone is not enough, since
Eigen's AVX-512 kernels are selected at compile time. Check with
`objdump -d tensor/tensor_green | grep -c %zmm` (0 without AVX-512).

With `-DENABLE_UNIT_TESTS=ON`, `test_tensor_sweep` (the TT sweep against the
dense sweep on small problems) is registered with CTest.

Targets, in `<build>/tensor/`:

- `tensor_green`: the HOLO TRT driver (allium's green with the tensor sweep and
  the dense comparison), input decks in `inputs/`;
- `tensor_sweep`: the standalone sweep example (timing, dense comparison, AMEn
  comparison on the global TT system; see below);
- `test_tensor_sweep`: unit check of the sweep.

## Comparison with AMEn

`tensor_sweep` can assemble the same transport solve as one global TT over
(azimuth, polar, spatial degrees of freedom, group) and solve it with BoBa's AMEn
(`--amen`), optionally left preconditioned by the element block Jacobi matrix
(`--amen_jacobi`). For a fair baseline use the sparse operator and matrix-free local
solves: `--amen_sparse --amen_direct_max 1 --amen_local_method 2` (local GMRES via
BoBa's operator path, the only one that accepts sparse cores), with
`--amen_kickrank` and `--amen_max_sweeps` as needed. With the default
`--amen_direct_max`, local problems below 1500 unknowns are assembled and solved
directly, and larger ones go through Eigen's GMRES on an assembled, sparsified local
matrix, which is much slower and less accurate.

## Running

```
scripts/run_case.sh <problem> <dense|tt|cmp> <tol> "<lua overrides>"
```

with problem one of `hohlraum`, `lattice`, `crooked_pipe_mg`, `vacuum_source`
(`inputs/`). The tensor sweep is enabled in a deck with
`driver.tensor_sweep = {cross_tolerance = <tol>, contract = true}`; run_case.sh
sets it for mode `tt`. Group counts are set by environment variables
(`HOHLRAUM_GROUPS`, `LATTICE_GROUPS`, `CP_GROUPS`, `VAC_GROUPS`). The lattice deck
reads allium's `inputs/scallion/brunner.lua` (override with `ALLIUM_INPUTS`).
Field dumps and per step diagnostics are written to `<run>/out/diagnostics`;
`scripts/analyze.py` reads them.
