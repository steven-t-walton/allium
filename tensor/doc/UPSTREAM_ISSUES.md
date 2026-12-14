# Issues found in upstream codes

Found while developing the tensor sweep. None of them are fixed upstream by
this work; the workarounds used here are noted.

## BoBa: DMRG cross uses wrong left interpolation indices for 4 or more modes

`include/BOBA/TensorTrain/DMRGCross.hpp`, line 448 (BoBa ad76806):

```cpp
if (core_id == previous_indices_view.sizes(1))   // current
if (k == previous_indices_view.sizes(1))         // intended
```

The loop that copies the previous left index set into the new one compares
the core index instead of the loop index `k`. For dimension 3 the two happen
to coincide, so 3-mode tests pass; for 4 or more modes the left
interpolation sets are corrupted and cross returns tensors with large errors
even for exactly low rank functions.

Reproducer (a rank-3 function of 4 indices): `./cross_probe 3 6 5 8` gives a
maximum entry error of about 6e3; with the fix the error is at round-off.

Status: fixed upstream in BoBa bbc1263 ("DMRGCross fix", 2026-11-29); the kernel
uses BoBa's `DMRGCross` again and the patched copy has been removed. BoBa before
bbc1263 still compiles but gives wrong results for `tensor_sweep.method = "cross"`
(the default `"full"` does not use DMRG cross).

## allium: AdvectionOperator::Mult omits the reflected inflow term

`src/sweep.cpp`, `AdvectionOperator::Mult`. For an inflow angle `a`
(Omega_a.n < 0) on a reflective boundary face, the DG operator has the term

    + (Omega_a.n) Face(f,0,0) psi(ra),   ra = reflection of a about n,

which couples angle `a` to its reflection. `Mult` skips reflective faces for
inflow angles, so it applies the operator with vacuum (zero inflow) on
reflective boundaries. `InverseAdvectionOperator` (the sweep) does include the
term, so `L * Linv` is not the identity with reflective boundaries:

| case | `||L Linv q - q|| / ||q||` | with the term added |
|------|------------------------|---------------------|
| 1D, reflect at x = 0 | 1.35 | 8.3e-16 |
| 2D, reflect at x = 0, y = 0 | 0.69 | 4.9e-16 |

Without reflective boundaries the identity holds to 5e-16. The existing
`L_Linv` tests only use inflow boundaries, which is why this was not seen.
The sweep itself, and therefore every reflective transport solve in allium,
is correct; reflection is resolved exactly within the sweep, not lagged.

Fix: in `Mult`, on reflective boundary faces with `dot < 0`, add
`dot * Face(f,0,0) * psi(g, ra)` to `y(g, a)`.

A disabled test reproduces it on the allium `sweep-scheduler` branch:
`AdvectionOperator.DISABLED_ReflectiveResidual` in
`test/test_sweep_scheduler.cpp` (fails with 1.14 when enabled). The tensor
sweep driver skips its AdvectionOperator residual check with `--reflect` for
this reason; `AssembleTransportTTM` in `global_tt.hpp` includes the term.

## allium: ComputeBalance counts reflective faces as leakage

`ComputeBalance` (added in 58e9d4b, "implemented energy balance") counts the
outgoing current through reflective faces as leakage. The net current through
a reflective face is zero (measured: 4e-16 net vs 2.6 outgoing in 1D, 0 vs 1.8
in 2D), so the reported balance error is wrong for any problem with
reflective boundaries (0.21 in 1D and 0.15 in 2D for the cases above, 0 to
round-off without reflection).

Affected output: the "energy balance" relative error logged by
`exe/scallion.cpp` (lines 157-171) and `exe/green.cpp` (lines 64-71), e.g. for
`inputs/scallion/crooked_pipe.lua`, `inputs/scallion/brunner.lua`,
`inputs/chive/cp.lua` and `test/chive/mms.lua`. The solutions are not
affected.

Fix: skip reflective faces in the leakage sum, or include the reflected
inflow current so that only the net current is counted.

## allium (sweep-scheduler branch): unused sweep options

`send_buffer_size` and `max_sends_per_recv` are accepted but have no effect
in the new `SweepScheduler`, which sends one message per face neighbor
processor per wave front. Either remove them or wire them into the scheduler.

## BoBa: CPU build needs Eigen, which is not in the tree

The CPU backend (`BOBA_CPU BOBA_EIGEN_TENSOR`) needs Eigen headers, which are
neither vendored nor installed by the BoBa scripts. Here Eigen was installed
separately and passed as `EIGEN_INCLUDE_DIR`.

## BoBa: AMEn does not converge on transport TT systems without preconditioning

Not a bug, but worth knowing: `TensorTrainAMEN` on the global transport
system `H psi = b` of `global_tt.hpp` stalls (for example, 1D with 16
elements, 16 angles and 16 groups: eta_HO = 0.069 after 2.96 s, against
round-off in 0.018 s for the tensor sweep) and warns "TensorTrainAMEN did not
certify convergence before max_sweeps". The transport operator is
non-symmetric and strongly directional; the sweep is the natural
preconditioner.

Most of the stall above came from the default local solver: above
`max_direct_solve_size` it assembles a dense local matrix, sparsifies it and
runs Eigen GMRES, which spent ~80% of the time in assembly. Converting the
operator to `SparseTensorTrainMatrix` (`from_dense`) and using the
matrix-free local GMRES (`solve3d_2ml` method 2; methods 0 and 1 reject sparse
cores) converges in most cases tried; see `tensor_sweep --amen_sparse` and the
"Comparison with AMEn" section of `tensor/README.md`. The sweep remains
one to several orders of magnitude faster.

## allium: green fails for fe_order >= 2 with a singular energy balance gradient

`inputs/scallion/larsen.lua` with `driver.fe_order = 2` or `3` stops with
"DenseMatrix::Invert() : singular matrix" in
`DenseBlockDiagonalOperator::Invert`, called on the gradient of the energy
balance form (`dBt_inv.Invert()` in `exe/green.cpp`). The dense `green` and
`tensor_green` fail the same way. Lobatto with `lump = 0` is also singular,
and Legendre aborts with "only lobatto supported with lumping". Not
investigated further; the tensor sweep alone (`tensor_sweep`) runs at these
orders.

## allium: green crashes at exit, BlockMomentDiscretization has no virtual destructor

`exe/green.cpp` holds the LO discretization as
`std::unique_ptr<BlockMomentDiscretization>` and stores a
`BlockLDGDiscretization` in it. `BlockMomentDiscretization`
(`src/moment_discretization.hpp`) has virtual functions but no virtual
destructor, so the destructor at the end of `main` is undefined behavior; on
macOS (Apple clang, Release and Debug) `green` stops with `EXC_BREAKPOINT` in
`~BlockMomentDiscretization` after the last cycle, exit code 133. The results
are printed before the crash, but scripts see a failed run.

Fix: add `virtual ~BlockMomentDiscretization() = default;`.
Workaround in `tensor/exe/tensor_green.cpp`: delete through the derived type.

## allium: shared-face branch in `MomentFaceClosuresOperator` (minor, likely benign)

In `src/smm_source.cpp` (face loop near line 50) the shared-face case is
written as `if (shared) {...} if (boundary) {...} else {...}`, so for a shared
face the transformation from `GetSharedFaceTransformationsByLocalIndex` is
overwritten by `GetFaceElementTransformations`. `dg_local_matrices.cpp` and
`sweep.cpp` use a proper `if/else`. The face loop only uses element-1 data
(local element, face geometry, normal), which agree for both transformations,
so results are not expected to change; `tensor/src/tt_moments.hpp`
(`FaceClosures`) mirrors the allium code so that dense and TT closures stay
identical. Suggested tidy-up: change the second `if` to `else if`.
