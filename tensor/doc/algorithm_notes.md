# Algorithmic choices in the tensor sweep

A short guide to the main choices in this component and where they live in the
code. The derivations, the experiments behind each choice, and the results are in
the paper, *Tensor train transport sweeps for implicit multigroup thermal
radiation transport*; section numbers below refer to it.

## Element tensors and the local solve (paper Sec. 3.1, 3.2)

- One tensor train per (element, ordinate sector), over (azimuth, polar, nodal
  dof, group). Sectors are the octants (quadrants in 2D) of the sweep, so each
  tensor has a single sweep ordering, and the intensity may jump between sectors
  without costing rank. `TTSectorKernel` in `src/tt_sector_kernel.hpp`.
- Method `full` (default): when an (element, sector) pair is visited, every
  (direction, group) local N_p x N_p system is solved exactly (LU), the fixup
  is applied to each solution, and only then is the whole collection of
  solutions compressed by one TT-SVD. Truncation acts on the element tensor,
  never on a single solve. In each unfolding, singular values below
  `round_tolerance` (default `cross_tolerance`) times the largest are dropped.
  Method `cross` builds the tensor by DMRG cross from sampled solves instead.
  It is kept for experiments; it cannot apply the fixup to every entry.
- The truncated left factor of each unfolding comes from an eigendecomposition
  of the smaller Gram matrix. Below a tolerance of 1e-6, where squaring the
  condition number would cost accuracy, a divide and conquer SVD is used
  (`TruncatedLeft`).

## Group scaling (paper Sec. 3.3)

- Each group is solved for psi_g / s_g, with s_g a global l2 norm of the group,
  so that a relative truncation tolerance is not dominated by the brightest
  groups. The norms are accumulated during the sweep from the dense local
  solutions. One reduction of 2G values per sweep then serves both the solution
  and right hand side norms (`tensor_sweep.group_norms = "accumulate"`;
  `"contract"` computes them from the cores afterwards).

## Storage, moments and time source (paper Sec. 3.4)

- The tensor sweep stores only the current and previous step element tensors.
  Moments and the second moment closure are contracted from the cores
  (`src/tt_moments.hpp`), and the time source tau M psi_prev is expanded on demand
  from the previous step's tensors (the "lean" right hand side in
  `exe/tensor_green.cpp`).
- The dense reference keeps its fixed source sparse, so the comparison of
  memory is between the stored intensities of both methods.

## Parallel sweep (paper Sec. 3.5)

- The kernel plugs into allium's `SweepScheduler`: wave fronts of (element,
  sector) nodes, MPI between subdomains, and OpenMP over the nodes of a front with
  a dynamic schedule. Within a node, the local solves run as OpenMP tasks, one per
  angle, because a tensor node is much coarser than a dense (element, angle) node.
- Element tensors are packed and sent as cores, so communication volume scales
  with the TT ranks.

## Global tensor solver baseline (paper Sec. 3.6)

- `exe/tensor_sweep.cpp` can assemble the same transport solve as one global TT
  (`src/global_tt.hpp`) and solve it with BoBa's AMEn, optionally with element
  block Jacobi preconditioning. For a fair baseline use a sparse TT operator and
  matrix free local GMRES (see the README, "Comparison with AMEn").

## Positivity (paper Sec. 4.1)

- Fixup: allium's zero and scale fixup on every dense local solve, before
  compression, exactly as in the dense sweep (`driver.fixup`, default on).
- Truncation brings back small negative values, so they are removed where
  tensors are read back: inflow face traces and the expanded time source are
  clipped (`tensor_sweep.clamp = "zero"`), and negative contracted group energy
  densities are clipped before the LO solve (`tensor_sweep.clip_moments`,
  default on). The energy added by clipping is logged; it is at the level of the
  truncation noise.
- Not adopted: restoring the unclipped balance per face or per element (still
  available as `"zero and rebalance"`). Near zero balances in cold cells make it
  ill conditioned. Also not adopted: compressing the unfixed solves to reduce rank
  (much less accurate), and a truncation floor relative to the global scale (no
  gain).

## Outer iteration (paper Sec. 4.2)

- The stopping test is the relative fixed point change in T, with outer tolerance
  max(1e-6, 0.1 x TT tolerance), so the outer iteration is not asked to go below
  the truncation level. The rule is set in the input deck
  (`smm.ho_solver.reltol`).
- Anderson acceleration (type II, depth 3) of the iteration in T
  (`src/holo_anderson.hpp`). Safeguards: a positivity check, a restart when the
  residual grows, a local change limiter (`aa_max_change`, default 0.5) against
  steps fitted to truncation noise, and a fallback to Picard when the accelerated
  iteration stalls (window of 3 iterations).
- A step that ends far from converged can be redone with dt/2
  (`smm.ho_solver.retry_tol`, `retry_max`). This is a safety net, not part of
  the method.
