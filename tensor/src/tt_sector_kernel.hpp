#pragma once

/**
 * Element-causal tensor DG sweep, see tensor/doc/algorithm_notes.md.
 *
 * The angular flux on each element K and angular sector o is one tensor train
 *
 *   U_K^o in R^{N_az^o x N_pol^o x N_p x G}, modes [azimuth, polar, dof, group].
 *
 * The local DG mode of size N_p is kept as a TT mode so a single cross builds
 * all N_p coefficient tensors with shared pivots. Sectors are swept through
 * the mesh by allium's SweepScheduler, one sweep node per (element, sector).
 * The element solve either solves every (Omega, g) and compresses by TT-SVD
 * (FULL, the default), or builds a DMRG cross of
 * (Omega, g) -> A_K(Omega, g)^{-1} r_K(Omega, g) (CROSS). Each (Omega, g)
 * costs one dense N_p x N_p solve with the incoming face terms evaluated from
 * the upwind element tensors.
 * Face neighbor messages contain the TT cores of the upwind element.
 *
 * Possible extensions, not implemented:
 *  - restrict the outgoing message to the face trace instead of the element tensor;
 *  - spatial TT modes (x and y cores of a Cartesian element block) traversed by the sweep;
 *  - subdivision of sectors on unstructured meshes so each sector has one upwind order.
 */

#include "boba.hpp"
#include "sweep.hpp"
// DMRG cross: BoBa's DMRGCross (the 4+ mode index bug is fixed upstream, BoBa bbc1263)
#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <map>
#include <Eigen/Dense>
#include <omp.h>
#include <random>

namespace tensor_sweep
{

// modes of an element tensor U_K^o (and of the global tensor in global_tt.hpp)
enum Mode : size_t { azimuth, polar, dof, group };
using ElementTT = boba::TensorTrain<4, boba::host_space, double>;

/**
 * Partition of an allium quadrature into sectors (half ranges in 1D, quadrants
 * in 2D, octants in 3D) where every sector is a tensor product grid of azimuthal
 * and polar angles. The polar axis is x, following allium's ProductQuadrature.
 * In 1D the azimuthal mode has size one.
 *
 * A sector is the set of ordinates with the same signs of (Omega_x, Omega_y,
 * Omega_z). On a Cartesian mesh every face normal is +-e_d, so the sign of
 * Omega.n on a face is constant within a sector and one sweep order serves the
 * whole sector. Each sector must be a full product grid {mu} x {phi}, which
 * holds for ProductQuadrature in 2D and any 1D quadrature, but not for
 * level-symmetric quadratures. 3D (phi = atan2(Omega_z, Omega_y)) is
 * implemented but untested.
 *
 * Two indexings are provided: the local grid position (iaz, ipol) of an angle
 * inside its own sector, used by the element tensors, and its position in the
 * full grid over all sectors, used by the global tensor of global_tt.hpp.
 */
struct SectorGrid
{
  // angles of each sector, sets[s][iaz + n_az[s]*ipol] is the quadrature index
  std::vector<std::vector<int>> sets;
  // size of the azimuthal and polar grids of each sector
  std::vector<int> n_az, n_pol;
  // sector and local grid position of each angle (inverse of sets)
  std::vector<int> set_of, iaz_of, ipol_of;
  // full azimuthal and polar grids over all sectors, sorted ascending:
  // az_values holds cos(phi) in 2D (a single 0 in 1D), pol_values holds mu = Omega_x.
  // They form a product grid when every (az, pol) pair is an angle and each
  // sector is a contiguous block of both grids (full_product).
  std::vector<double> az_values, pol_values;
  // first full grid index of the azimuthal and polar block of each sector
  std::vector<int> az_offset, pol_offset;
  int n_az_full = 0, n_pol_full = 0;
  bool full_product = true;

  // quadrature index of the angle at local grid position (iaz, ipol) of sector s
  int Angle(int s, int iaz, int ipol) const { return sets[s][iaz + n_az[s]*ipol]; }
  // full azimuthal and polar grid index of angle a
  int FullAzimuth(int a) const { return az_offset[set_of[a]] + iaz_of[a]; }
  int FullPolar(int a) const { return pol_offset[set_of[a]] + ipol_of[a]; }

  /**
   * Builds the partition. Aborts if a direction has a zero component (it lies
   * on a sector boundary), if a sector is not a product grid, or if a sector
   * contains a repeated direction. full_product is computed, not required.
   */
  explicit SectorGrid(const AngularQuadrature &quad)
  {
    const int dim = quad.Dimension();
    const int N = quad.Size();
    constexpr double tol = 1e-10;

    // sector key from the signs of the direction components
    std::map<int, std::vector<int>> by_key;
    for (int a=0; a<N; a++) {
      const auto &Omega = quad.GetOmega(a);
      int key = 0;
      for (int d=0; d<dim; d++) {
        MFEM_VERIFY(Omega(d) != 0.0, "direction lies on a sector boundary");
        if (Omega(d) < 0) key |= 1 << d;
      }
      by_key[key].push_back(a);
    }

    // sorted values with duplicates (up to tol) removed, and the index of x in such a list
    auto Distinct = [&](std::vector<double> v) {
      std::sort(v.begin(), v.end());
      v.erase(std::unique(v.begin(), v.end(), [&](double x, double y) { return std::fabs(x - y) < tol; }), v.end());
      return v;
    };
    auto Find = [&](const std::vector<double> &v, double x) {
      for (std::size_t i=0; i<v.size(); i++) {
        if (std::fabs(v[i] - x) < tol) return static_cast<int>(i);
      }
      MFEM_ABORT("value not found");
      return -1;
    };

    set_of.resize(N);
    iaz_of.resize(N);
    ipol_of.resize(N);
    // per sector: distinct polar and azimuthal values, then place every angle on that grid
    std::vector<std::vector<double>> sector_mus, sector_phis;
    for (const auto &[key, angles] : by_key) {
      const int s = sets.size();
      const int n = angles.size();
      // polar coordinate mu = Omega_x, azimuthal coordinate cos(phi) in 2D
      // (Omega_y = sqrt(1 - mu^2) cos(phi)); in 1D phi = 0 so n_az = 1
      std::vector<double> mu(n), phi(n, 0.0);
      for (int k=0; k<n; k++) {
        const auto &Omega = quad.GetOmega(angles[k]);
        mu[k] = Omega(0);
        if (dim == 2) phi[k] = Omega(1) / std::sqrt(1.0 - mu[k]*mu[k]); // cos(phi)
        if (dim == 3) phi[k] = std::atan2(Omega(2), Omega(1));
      }
      const auto mus = Distinct(mu);
      const auto phis = Distinct(phi);
      // n angles on n_pol x n_az distinct values with no repeats is a full product grid
      MFEM_VERIFY(mus.size()*phis.size() == static_cast<std::size_t>(n), "sector is not a product grid");
      n_az.push_back(phis.size());
      n_pol.push_back(mus.size());
      sets.emplace_back(n, -1);
      for (int k=0; k<n; k++) {
        const int iaz = Find(phis, phi[k]);
        const int ipol = Find(mus, mu[k]);
        auto &slot = sets[s][iaz + n_az[s]*ipol];
        MFEM_VERIFY(slot < 0, "repeated direction in sector grid");
        slot = angles[k];
        set_of[angles[k]] = s;
        iaz_of[angles[k]] = iaz;
        ipol_of[angles[k]] = ipol;
      }
      sector_mus.push_back(mus);
      sector_phis.push_back(phis);
    }

    // full grids are the union of the sector grids. The global tensor needs
    // every sector to occupy a contiguous range of the full grids and every
    // full grid point to be an angle; both are checked into full_product.
    // union of all sector values, sorted and deduplicated
    for (std::size_t s=0; s<sets.size(); s++) {
      pol_values.insert(pol_values.end(), sector_mus[s].begin(), sector_mus[s].end());
      az_values.insert(az_values.end(), sector_phis[s].begin(), sector_phis[s].end());
    }
    pol_values = Distinct(pol_values);
    az_values = Distinct(az_values);
    n_az_full = az_values.size();
    n_pol_full = pol_values.size();
    // every full grid point is an angle iff the full grid has exactly N points
    // (the angles are distinct points of it)
    full_product = (n_az_full*n_pol_full == N);
    // offset of each sector = full index of its smallest value; the sector is a
    // contiguous block iff its k-th value sits at offset + k in the full grid
    // (both lists are sorted ascending). Without full_product the offsets are
    // still set but the global tensor of global_tt.hpp must not be used.
    for (std::size_t s=0; s<sets.size(); s++) {
      az_offset.push_back(Find(az_values, sector_phis[s][0]));
      pol_offset.push_back(Find(pol_values, sector_mus[s][0]));
      for (std::size_t k=0; k<sector_phis[s].size(); k++) {
        full_product = full_product && (Find(az_values, sector_phis[s][k]) == az_offset[s] + int(k));
      }
      for (std::size_t k=0; k<sector_mus[s].size(); k++) {
        full_product = full_product && (Find(pol_values, sector_mus[s][k]) == pol_offset[s] + int(k));
      }
    }
  }
};

/**
 * Dof fiber of an element tensor: out(j) = U(iaz, ipol, j, g) for j = 0..N_p-1,
 * i.e. the DG coefficients of the element solution for one angle and group.
 *
 * Contracts the azimuthal and polar cores at the fixed indices into a left
 * vector of size r2, the group core at g into a right vector of size r3, and
 * then applies the dof core. Cost O(r1 r2 + N_p r2 r3). For many fibers of
 * one tensor, Expand is cheaper. Thread safe: the scratch vectors are thread_local.
 */
inline void Fiber(const ElementTT &tt, std::size_t iaz, std::size_t ipol, std::size_t g, mfem::Vector &out)
{
  const auto &c0 = tt.cores[azimuth];
  const auto &c1 = tt.cores[polar];
  const auto &c2 = tt.cores[dof];
  const auto &c3 = tt.cores[group];
  const std::size_t r1 = c0.sizes(2), r2 = c1.sizes(2), r3 = c2.sizes(2), n = c2.sizes(1);
  thread_local std::vector<double> left, right;
  left.resize(r2);
  right.resize(r3);
  // left(b) = sum_a C0(0, iaz, a) C1(a, ipol, b), right(c) = C3(c, g, 0)
  for (std::size_t b=0; b<r2; b++) {
    left[b] = 0.0;
    for (std::size_t a=0; a<r1; a++) left[b] += c0({0, iaz, a}) * c1({a, ipol, b});
  }
  for (std::size_t c=0; c<r3; c++) right[c] = c3({c, g, 0});
  out.SetSize(n);
  // out(j) = left^T C2(:, j, :) right
  for (std::size_t j=0; j<n; j++) {
    double v = 0.0;
    for (std::size_t c=0; c<r3; c++) {
      double t = 0.0;
      for (std::size_t b=0; b<r2; b++) t += left[b] * c2({b, j, c});
      v += t * right[c];
    }
    out(j) = v;
  }
}

/**
 * Full expansion of an element tensor, out[iaz + naz*(ipol + npol*(j + N_p*g))],
 * by three matrix products. Cost O(N r) for N entries and ranks r, against
 * O(N r^2 / N_p) for the same entries read by Fiber. The sweep expands only
 * the upwind tensors of the node being solved, one element at a time.
 * Thread safe: the scratch matrices are thread_local.
 */
inline void Expand(const ElementTT &tt, std::vector<double> &out)
{
  const auto &c0 = tt.cores[azimuth];
  const auto &c1 = tt.cores[polar];
  const auto &c2 = tt.cores[dof];
  const auto &c3 = tt.cores[group];
  const Eigen::Index naz = c0.sizes(1), r1 = c0.sizes(2), npol = c1.sizes(1), r2 = c1.sizes(2);
  const Eigen::Index np = c2.sizes(1), r3 = c2.sizes(2), G = c3.sizes(1);
  using Map = Eigen::Map<const Eigen::MatrixXd>;
  thread_local Eigen::MatrixXd t1, t2;
  // BoBa cores are column major (r_left, n, r_right)
  t1.noalias() = Map(c0.data(), naz, r1) * Map(c1.data(), r1, npol*r2);
  t2.noalias() = Map(t1.data(), naz*npol, r2) * Map(c2.data(), r2, np*r3);
  out.resize(naz*npol*np*G);
  Eigen::Map<Eigen::MatrixXd>(out.data(), naz*npol*np, G).noalias() = Map(t2.data(), naz*npol*np, r3) * Map(c3.data(), r3, G);
}

/**
 * Sweep kernel that stores one ElementTT per (element, sector) and solves the
 * element DG system by TT cross. Uses the same local matrices as DenseSnKernel.
 *
 * For node (K, o) the kernel builds U_K^o with a DMRG cross whose entries are
 *
 *   U(iaz, ipol, j, g) = [A_K(Omega_a, g)^{-1} r_K(Omega_a, g)]_j,  a = Angle(o, iaz, ipol),
 *
 *   A_K = sum_d Omega_d Grad(d,K) + sum_{outflow f} (Omega.n) Face(f,i,i) + Mass(g,K) [+ tau TimeMass(K)],
 *   r_K = q_K(a, g) - sum_{inflow f} (Omega.n) Face(f,i,j) psi_upwind(a, g),
 *
 * with the upwind fibers read from the expansions of the already finished
 * upwind element tensors (LOCAL), received ghost tensors (GHOST), or the
 * reflected angle of this element's own tensor in the reflected sector
 * (REFLECT). With CROSS a requested entry triggers one dense N_p x N_p solve
 * for its (iaz, ipol, g), which is cached for the node, so all N_p dof entries
 * of a fiber cost one solve. FULL solves all (iaz, ipol, g) of the node, angle
 * by angle so the group independent part of A_K is assembled once per angle.
 *
 * Usage: construct, set source (and time/tolerance options), call
 * sched.Sweep(kernel) any number of times. With CROSS, later sweeps reuse the
 * stored tensors as cross initial guesses. Solve is called concurrently from OpenMP
 * threads for different nodes, so all mutable per-solve state lives in a
 * per-thread Scratch.
 */
class TTSectorKernel : public SweepKernel
{
public:
  // per-thread counters, summed by TakeStats
  struct Stats
  {
    long nodes = 0;        // sweep nodes solved
    long solves = 0;       // dense local solves requested by the node solve
    long check_solves = 0; // dense local solves used by the residual check
    std::size_t max_rank = 0; // largest TT rank of any stored element tensor
    double max_check_error = 0.0; // max over nodes of the sampled relative error
    long fixup_applied = 0;   // local solves changed by the negative flux fixup
    long fixup_failed = 0;    // local solves where the fixup could not keep the balance
    long check_values = 0;    // dofs of the sampled check fibers
    long check_negative = 0;  // of those, negative in the compressed tensor
    long clamp_inflow = 0;    // inflow traces with negative face values, clipped
    long clamp_time = 0;      // local solves whose time source was clipped (delta > 0)
    long rebalanced = 0;      // local solves rescaled to the unclipped element balance
    long rebalance_failed = 0; // local solves whose unclipped balance was <= 0 (kept clipped)
    // energy added by clipping, sum over local solves of delta = 1^T r_clipped -
    // 1^T r_unclipped, and the sum of the clipped balances 1^T r_clipped (both in the
    // kernel's units, psi_g / s_g with the group scaling of the source callback)
    double clip_energy = 0.0;
    double balance = 0.0;
    // profile of Solve (seconds, summed over the threads of this processor):
    // expansion of the upwind tensors, the dense local solves (FULL), the TT-SVD
    // compression, and the sampled check (including its extra local solves)
    double t_expand = 0.0, t_solves = 0.0, t_compress = 0.0, t_check = 0.0;
  };

  /**
   * Clamp of the inputs a local solve reads from compressed tensors.
   *
   * The dense sweep fixes psi up in place, so everything it later reads (the
   * downwind inflow, the next step's time source) is nonnegative. The tensor
   * sweep fixes up each dense local solve too, but stores the TT-SVD of the node,
   * and the truncation brings back negative values of the order of the tolerance
   * times the node norm (mostly in cold cells). A tensor cannot be clipped entry
   * by entry, so the negatives are removed where a consumer expands it:
   *  - the inflow traces of the incoming faces (here, from the upwind expansions);
   *  - the lean time source tau M psi_prev, from the previous step's tensors (by
   *    the source_clipped callback, which also reports its delta).
   * With delta = 1^T r_clipped - 1^T r_unclipped >= 0 the energy clipping adds to
   * the element balance (1^T r = w^T u, w the column sums of A):
   *  - ZERO: clip only; delta is added (logged in Stats::clip_energy);
   *  - ZERO_AND_REBALANCE: clip, solve, then scale u so that w^T u equals the
   *    unclipped balance 1^T r_clipped - delta (factor <= 1, so no value grows),
   *    merged with the fixup when it acts. The element balance is then the one of
   *    the unclipped compressed inputs, without the systematic gain of clipping.
   *    An unclipped balance <= 0 keeps the clipped solution (rebalance_failed).
   * Conserving per element (not per face) keeps the scale factor well
   * conditioned where the element balance is dominated by the positive emission
   * and sources (a single face current of sign mixed noise nearly cancels).
   *
   * Measured (hohlraum and lattice scan windows, 2026-11-18): ZERO removes every
   * fixup failure and adds at most 3e-9 of the element balance; ZERO_AND_REBALANCE
   * is still ill conditioned in cold cells and at fronts, where the unclipped
   * balance is itself noise near zero, and scaling to it removes real inflow
   * (lattice, tolerance 1e-4: T error 4e-2 against 2.7e-4 with ZERO). ZERO is
   * therefore the default in tensor_green.
   */
  enum Clamp { CLAMP_NONE, CLAMP_ZERO, CLAMP_ZERO_AND_REBALANCE } clamp = CLAMP_NONE;

  // negative flux fixup of every dense local solve, before the node is compressed
  // (as in DenseSnKernel); nullptr: none. Compression can bring back negative
  // values at the truncation level; the sampled check counts them.
  const NegativeFluxFixupOperator *fixup = nullptr;

  // fills rhs (element dof order) with the source of element e, angle a, group g
  // including inflow boundary terms; called concurrently from OpenMP threads
  std::function<void(int e, int a, int g, mfem::Vector &rhs)> source;

  // optional replacement of source that clips the parts of the source it reads
  // from compressed tensors (the lean time source) and adds to delta the change of
  // 1^T rhs this caused (>= 0, same units as rhs); used instead of source when set
  std::function<void(int e, int a, int g, mfem::Vector &rhs, double &delta)> source_clipped;

  // adds tau TimeMass(K) to every element system (backward Euler, tau = 1/(c dt));
  // requires DGLocalMatrices::AssembleTimeMass, e.g. via InverseAdvectionOperator::SetTimeAbsorption
  bool time_dependent = false;
  double time_absorption = 0.0;

  // cross convergence tolerance, also used as its two-site SVD truncation
  double cross_tolerance = 1e-8;
  std::size_t cross_max_sweeps = 20;
  // relative TT-SVD tolerance of the final rounding of each element tensor
  double round_tolerance = 1e-8;
  // random (angle, group) samples per node used to check the local solve
  int check_samples = 4;
  // node solve: CROSS samples fibers by DMRG cross; FULL solves every fiber and
  // compresses by TT-SVD. The two-site cross requests about r n_k n_{k+1} r
  // entries per core pair, so it only saves solves when the mode sizes are much
  // larger than the ranks; otherwise FULL is cheaper (Brunner, S8 to S16:
  // 4 to 18 times faster than CROSS at the same error).
  enum Method { CROSS, FULL } method = FULL;
  // FULL only: scale each group of the node to unit norm before rounding, so
  // every group is resolved to round_tolerance relative to itself and the
  // source needs no group scaling. Costs rank on nodes where some groups are
  // negligible (Brunner, 17 groups: 9 times the storage of global group scaling
  // at the same error), so off by default.
  bool normalize_groups = false;
  // FULL only: accumulate, per thread, the squared l2 norm of every group of the
  // dense local solutions of each node (after the fixup, before compression; in the
  // kernel's scaled units), so the driver gets the global group norms of the sweep
  // from one reduction (TakeGroupSumSq + MPI_Allreduce) instead of contracting the
  // cores of every element tensor after the sweep (tt_moments.hpp GroupNorms). The
  // norms are those of the uncompressed solution, which differ from the norms of the
  // compressed tensors only at the truncation level, irrelevant for the group scales.
  bool accumulate_group_norms = true;
  // the unfoldings in CompressFull are decomposed through the eigendecomposition
  // of the smaller Gram matrix (C C^T or C^T C), which is accurate only for
  // singular values above about sqrt(eps) = 1.5e-8 of the largest; for
  // round_tolerance < gram_min_tolerance Eigen::BDCSVD is used instead.
  // Measured (2026-11-19, 14x8 and 4x4): Gram 3 to 4 times faster compression than
  // Eigen::JacobiSVD (1.2 to 1.6 times per step), same ranks, storage and results
  // (||radE|| to 6e-11); BDCSVD 0.9 to 1.2 times JacobiSVD.
  double gram_min_tolerance = 1e-6;

private:
  mfem::ParFiniteElementSpace &fes;
  const AngularQuadrature &quad;
  const DGLocalMatrices &mats;
  const SweepScheduler &sched;
  const SectorGrid &grid;
  int G, S;
  std::vector<ElementTT> psi;   // index e*S + s
  std::vector<ElementTT> ghost; // index ghost_e*S + s, filled by Unpack

  // per-thread work space of Solve and LocalSolve
  struct Scratch
  {
    mfem::DenseMatrix A, Afix; // Afix, rhsfix: unfactored system for the fixup
    mfem::Vector rhs, psi2, nor, rhsfix, solfix;
    mfem::Array<int> dofs, dofs2;
    // cache of dense solves for the current node: slot[iaz + naz*(ipol + npol*g)]
    // is the index of the cached solution in sols (blocks of N_p), or -1
    std::vector<int> slot;
    std::vector<double> sols;
    std::vector<double> full, norms; // CompressFull work space
    // up[k]: expansion (see Expand) of the upwind tensor of incoming edge k of the
    // current node, so LocalSolve reads upwind values without contracting cores
    std::vector<std::vector<double>> up;
    // group independent part of the current angle's system: A0 = streaming +
    // outflow faces [+ time absorption], and per incoming edge the factor
    // -(Omega.n) and the offset of the upwind fiber in w.up (group 0)
    int angle = -1;
    mfem::DenseMatrix A0;
    std::vector<double> in_scale;
    std::vector<std::size_t> in_offset, in_stride;
    mfem::Array<int> ipiv;
    boba::random::RandomContext rng; // cross initialization and check sampling
    Stats stats;
    explicit Scratch(boba::random::seed_type seed) : rng(seed) { }
  };
  std::vector<Scratch> scratch;
  // group_sumsq[t][g]: squared l2 norm of group g of the dense local solutions of the
  // nodes solved by thread t since the last TakeGroupSumSq (accumulate_group_norms,
  // FULL). Kept outside Scratch, in separate allocations: a member in Scratch changed
  // the layout of the per-thread scratch array and slowed the sweep by 3 to 9 percent
  // (likely false sharing between neighbouring threads' scratch).
  std::vector<std::vector<double>> group_sumsq;

  // tensor of the upwind node of a LOCAL or GHOST edge
  const ElementTT &Upwind(const SweepEdge &edge) const
  {
    return (edge.kind == SweepEdge::GHOST) ? ghost[edge.elem*S + edge.set] : psi[edge.elem*S + edge.set];
  }

  /**
   * Dense solve of the element system A_K(Omega_a, g) u = r_K(Omega_a, g),
   * written to out[0..N_p). w.dofs must hold the dofs of e. `in` are the
   * scheduler's incoming edges of the node; every upwind tensor they refer to
   * is complete when this is called, and up[k] holds the expansion of the
   * upwind tensor of in[k]. Same arithmetic as DenseSnKernel.
   *
   * Positivity (all optional, see the public members):
   *  - clamp: negative values of the inputs read from compressed tensors (the
   *    inflow traces, and the time source via source_clipped) are clipped before
   *    they enter the right hand side; delta, the energy this adds to the element
   *    balance, is accumulated;
   *  - fixup: the local solution is passed through the driver's negative flux
   *    fixup (e.g. zero and scale) with the unfactored A and r, exactly as
   *    DenseSnKernel does, before it is cached for compression;
   *  - with CLAMP_ZERO_AND_REBALANCE and delta > 0, the solution is scaled to the
   *    unclipped element balance (through the fixup's target balance when the
   *    fixup acts, else directly).
   * All update the per-thread counters in w.stats.
   *
   * @param w   scratch of the executing thread (system, right hand side, angle
   *            cache); w.dofs must hold the dofs of e
   * @param up  expansions of the upwind tensors of the node, up[k] for in[k]
   *            (owned by the thread that solves the node; read only here)
   * @param e   local element
   * @param in  incoming edges of the node (e, sector of a)
   * @param a   angle index in the full quadrature
   * @param g   group
   * @param out N_p values of the solution u (element dof order)
   */
  void LocalSolve(Scratch &w, const std::vector<std::vector<double>> &up, int e,
    std::span<const SweepEdge> in, int a, int g, double *out) const
  {
    const int np = w.dofs.Size();
    if (w.angle != a) {
      // A0 = streaming + outflow face terms [+ time absorption]
      const auto dim = fes.GetMesh()->Dimension();
      const auto &Omega = quad.GetOmega(a);
      w.A0.SetSize(np);
      w.A0 = 0.0;
      for (int d=0; d<dim; d++) w.A0.Add(Omega(d), mats.Grad(d, e));
      for (const auto f : sched.ElementFaces(e)) {
        const auto idx = sched.ElementSide(e, f);
        sched.OutwardNormal(f, idx, w.nor);
        const double dot = Omega * w.nor;
        if (dot > 0) w.A0.Add(dot, mats.Face(f, idx, idx));
      }
      if (time_dependent) w.A0.Add(time_absorption, mats.TimeMass(e));
      w.in_scale.resize(in.size());
      w.in_offset.resize(in.size());
      w.in_stride.resize(in.size());
      for (std::size_t k=0; k<in.size(); k++) {
        const auto &edge = in[k];
        sched.OutwardNormal(edge.face, edge.side, w.nor);
        // the incoming flux of a REFLECT edge is this element's own outgoing flux
        // at the reflected angle ra, which lies in sector edge.set (already
        // solved); otherwise the upwind element is across the face, same sector
        const int ua = (edge.kind == SweepEdge::REFLECT) ? quad.GetReflectedAngleIndex(a, w.nor) : a;
        const int us = grid.set_of[ua];
        w.in_scale[k] = -(Omega * w.nor); // dot < 0 on inflow faces
        w.in_stride[k] = grid.n_az[us]*grid.n_pol[us];
        w.in_offset[k] = grid.iaz_of[ua] + grid.n_az[us]*grid.ipol_of[ua];
      }
      w.angle = a;
    }

    // A = A0 + opacity mass
    w.A = w.A0;
    w.A.Add(1.0, mats.Mass(g, e));

    // r = q - sum over inflow faces of (Omega.n) Face psi_upwind
    // delta: increase of the element balance 1^T r caused by clipping (>= 0)
    double delta = 0.0;
    w.rhs.SetSize(np);
    if (source_clipped and clamp != CLAMP_NONE) {
      source_clipped(e, a, g, w.rhs, delta);
      if (delta > 0.0) w.stats.clamp_time++;
    }
    else source(e, a, g, w.rhs);
    w.psi2.SetSize(np);
    for (std::size_t k=0; k<in.size(); k++) {
      const auto &edge = in[k];
      const auto idx = edge.side;
      const std::size_t block = w.in_stride[k];
      const double *u = up[k].data() + w.in_offset[k] + block*np*g;
      for (int j=0; j<np; j++) w.psi2(j) = u[block*j];
      const int side2 = (edge.kind == SweepEdge::REFLECT) ? idx : (idx + 1) % 2;
      const auto &face = mats.Face(edge.face, idx, side2);
      // inflow clamp (see clamp). psi2 holds all N_p dofs of the upwind element;
      // the face matrix couples only its face dofs, whose column sums f_j are
      // nonzero. The face term adds in_scale * sum_j f_j psi2_j to 1^T r, so
      // clipping face dof j adds in_scale * f_j * (-psi2_j) to delta.
      if (clamp != CLAMP_NONE and w.psi2.Min() < 0.0) {
        bool negative = false;
        for (int j=0; j<np; j++) {
          if (!(w.psi2(j) < 0.0)) continue;
          double f = 0.0; // column sum j of the face matrix
          for (int i=0; i<face.Height(); i++) f += face(i, j);
          if (f == 0.0) continue; // not a face dof: does not enter the face term
          delta -= w.in_scale[k] * f * w.psi2(j);
          w.psi2(j) = 0.0;
          negative = true;
        }
        if (negative) w.stats.clamp_inflow++;
      }
      // r += -(Omega.n) Face psi_upwind (in_scale = -(Omega.n) > 0 on inflow faces)
      face.AddMult(w.psi2, w.rhs, w.in_scale[k]);
    }
    // element balance of the clipped right hand side, 1^T r = w^T u after the solve
    const double balance = w.rhs.Sum();
    const bool rebalance = (clamp == CLAMP_ZERO_AND_REBALANCE) and (delta > 0.0);
    w.stats.clip_energy += delta;
    w.stats.balance += balance;
    // the fixup needs the unfactored system (column sums of A for the element
    // balance, and the sum of r); the LU below factors A and solves r in place.
    // With rebalancing, the fixup's target balance is the unclipped one: zero and
    // scale only uses rhs.Sum(), so lowering one entry by delta sets it.
    if (fixup) {
      w.Afix = w.A;
      w.rhsfix = w.rhs;
      if (rebalance) w.rhsfix(0) -= delta;
    }
    w.ipiv.SetSize(np);
    mfem::LUFactors lu(w.A.Data(), w.ipiv.GetData());
    lu.Factor(np);
    lu.Solve(np, 1, w.rhs.GetData());
    // negative flux fixup of the local solution, in place in w.rhs (which now
    // holds u): applied == 1 changed u, -1 means the element balance could not be
    // kept (negative balance: only the zeroing was done), 0 means u was positive
    int applied = 0;
    if (fixup) {
      w.solfix.SetDataAndSize(w.rhs.GetData(), np); // non-owning view of u
      applied = fixup->Apply(w.Afix, w.rhsfix, w.solfix);
      if (applied == 1) w.stats.fixup_applied++;
      else if (applied == -1) w.stats.fixup_failed++;
    }
    // rebalance (see clamp): the fixup already scaled u to the unclipped balance
    // when it acted (applied == 1); otherwise u >= 0 and w^T u = balance, so scale
    // u by (balance - delta) / balance <= 1. A nonpositive unclipped balance cannot
    // be matched by a nonnegative u: keep the clipped solution.
    if (rebalance) {
      const double target = balance - delta;
      if (applied == 1) w.stats.rebalanced++;
      else if (applied == -1 or !(target > 0.0) or !(balance > 0.0)) w.stats.rebalance_failed++;
      else {
        const double factor = target / balance;
        for (int i=0; i<np; i++) w.rhs(i) *= factor;
        w.stats.rebalanced++;
      }
    }
    std::copy(w.rhs.GetData(), w.rhs.GetData() + np, out);
  }

  /**
   * Truncated left factor of the unfolding C (m x c): the left singular vectors
   * U (m x keep) of the singular values above round_tolerance times the largest
   * (at least one), and the remainder R = U^T C (keep x c). Gram matrix
   * eigendecomposition for round_tolerance >= gram_min_tolerance, else BDCSVD.
   * Returns keep.
   */
  std::size_t TruncatedLeft(const Eigen::MatrixXd &C, Eigen::MatrixXd &U, Eigen::MatrixXd &R) const
  {
    // number of singular values above the relative tolerance (descending order)
    auto Keep = [&](const Eigen::VectorXd &sv) {
      std::size_t keep = 1;
      while (keep < std::size_t(sv.size()) and sv(keep) > round_tolerance * sv(0)) keep++;
      return keep;
    };
    if (round_tolerance < gram_min_tolerance) {
      // tight tolerance: an accurate SVD
      Eigen::BDCSVD<Eigen::MatrixXd, Eigen::ComputeThinU> svd(C);
      const std::size_t keep = Keep(svd.singularValues());
      U = svd.matrixU().leftCols(keep);
      R = U.transpose() * C;
      return keep;
    }
    // eigendecomposition of the smaller Gram matrix. Eigenvalues come in
    // ascending order; reverse them so index 0 is the largest singular value.
    if (C.rows() <= C.cols()) {
      // wide: C C^T = U S^2 U^T, then R = U^T C
      Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(C * C.transpose());
      const Eigen::VectorXd sv = eig.eigenvalues().reverse().cwiseMax(0.0).cwiseSqrt();
      const std::size_t keep = Keep(sv);
      U = eig.eigenvectors().rowwise().reverse().leftCols(keep);
      R = U.transpose() * C;
      return keep;
    }
    // tall: C^T C = V S^2 V^T, U = C V S^{-1} (kept values are above the
    // tolerance, so S^{-1} is bounded), and R = U^T C = S V^T
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(C.transpose() * C);
    const Eigen::VectorXd sv = eig.eigenvalues().reverse().cwiseMax(0.0).cwiseSqrt();
    const std::size_t keep = Keep(sv);
    const Eigen::MatrixXd V = eig.eigenvectors().rowwise().reverse().leftCols(keep);
    U = C * V;
    for (std::size_t b=0; b<keep; b++) U.col(b) /= (sv(b) > 0 ? sv(b) : 1.0);
    R = sv.head(keep).asDiagonal() * V.transpose();
    return keep;
  }

  /**
   * TT-SVD of the node tensor U(iaz, ipol, j, g) from the cached solves of all
   * its fibers (w.slot and w.sols). With normalize_groups, each group is scaled
   * to unit norm before the truncation and restored in the group core
   * afterwards. Singular values below round_tolerance times the largest are
   * dropped, the criterion of TensorTrain::round.
   *
   * Steps: gather the solves into the dense array w.full, column major
   * (iaz, ipol, j, g), i.e. iaz fastest as in Expand; optionally divide each
   * group block by its l2 norm; then sweep left to right over the first three
   * modes, each step splitting the current unfolding C ((r n_k) x rest) by
   * TruncatedLeft into the core k (r x n_k x keep, from the left factor U) and
   * the remainder R = U^T C, which is refolded to the next unfolding. The last
   * remainder is the group core (r x G x 1), multiplied by the group norms.
   *
   * @param w    scratch of the node's thread: reads w.slot (index of the cached
   *             solution of (iaz, ipol, g)) and w.sols (blocks of np values);
   *             overwrites the work space w.full and w.norms
   * @param naz  azimuthal size of the node's sector
   * @param npol polar size of the node's sector
   * @param np   dofs of the element, N_p
   * @param tt   output element tensor, sizes (naz, npol, np, G); its cores are
   *             resized and overwritten, ranks set by the truncation
   * Assumes every slot of the node is filled (as in FULL, where slot is the
   * identity). A group of zero norm is left unscaled (its entries are zero).
   */
  void CompressFull(Scratch &w, int naz, int npol, int np, ElementTT &tt) const
  {
    const std::size_t n[4] = {std::size_t(naz), std::size_t(npol), std::size_t(np), std::size_t(G)};
    // column major (iaz, ipol, j, g)
    w.full.resize(naz*npol*np*G);
    w.norms.assign(G, 0.0);
    for (int g=0; g<G; g++)
      for (int ipol=0; ipol<npol; ipol++)
        for (int iaz=0; iaz<naz; iaz++) {
          const double *u = w.sols.data() + w.slot[iaz + naz*(ipol + npol*g)]*np;
          for (int j=0; j<np; j++) {
            w.full[iaz + naz*(ipol + npol*(j + np*g))] = u[j];
            w.norms[g] += u[j]*u[j];
          }
        }
    // group g is the contiguous block [g*block, (g+1)*block) of w.full. norms[g]
    // becomes the l2 norm with normalize_groups, else 1 (no scaling)
    const std::size_t block = naz*npol*np;
    for (int g=0; g<G; g++) {
      w.norms[g] = normalize_groups ? std::sqrt(w.norms[g]) : 1.0;
      if (w.norms[g] > 0) for (std::size_t k=0; k<block; k++) w.full[g*block + k] /= w.norms[g];
    }

    // left to right: C is the (r n_k) x rest unfolding of the remainder
    Eigen::MatrixXd C = Eigen::Map<const Eigen::MatrixXd>(w.full.data(), n[0], w.full.size() / n[0]);
    std::size_t r = 1;
    Eigen::MatrixXd U, R;
    for (std::size_t k=0; k<3; k++) {
      // U: the kept left singular vectors (columns), R = U^T C, the remainder
      // S V^T, (keep) x (n_{k+1} ... ); refolded to (keep n_{k+1}) x rest below
      const std::size_t keep = TruncatedLeft(C, U, R);
      // core k (r, n_k, keep) from the rows a + r*i of U (r fastest, matching
      // the column major unfolding)
      auto &core = tt.cores[k];
      core.resize({r, n[k], keep});
      for (std::size_t b=0; b<keep; b++)
        for (std::size_t i=0; i<n[k]; i++)
          for (std::size_t a=0; a<r; a++) core({a, i, b}) = U(a + r*i, b);
      r = keep;
      C = Eigen::Map<const Eigen::MatrixXd>(R.data(), r*n[k+1], R.size() / (r*n[k+1]));
    }
    // C is now the (r G) x 1 remainder: the group core, with the group norms
    // restored (multiplied by 1 without normalize_groups)
    auto &last = tt.cores[3];
    last.resize({r, n[3], 1});
    for (std::size_t g=0; g<n[3]; g++)
      for (std::size_t a=0; a<r; a++) last({a, g, 0}) = C(a + r*g, 0) * w.norms[g];
  }

public:
  /**
   * fes: L2 space of the sweep (face neighbor data exchanged)
   * quad: quadrature partitioned by grid
   * mats: local DG matrices, e.g. InverseAdvectionOperator::GetLocalMatrices()
   * sched: scheduler built with angle sets grid.sets, in the same order
   * grid: sector partition of quad
   * All references must outlive the kernel. Tensors start empty; the first
   * sweep initializes each cross with the all-ones tensor.
   */
  TTSectorKernel(mfem::ParFiniteElementSpace &fes, const AngularQuadrature &quad,
    const DGLocalMatrices &mats, const SweepScheduler &sched, const SectorGrid &grid)
    : fes(fes), quad(quad), mats(mats), sched(sched), grid(grid),
      G(mats.NumGroups()), S(sched.NumSets())
  {
    MFEM_VERIFY(static_cast<std::size_t>(S) == grid.sets.size(), "scheduler and sector grid differ");
    psi.resize(fes.GetNE()*S);
    ghost.resize(fes.GetParMesh()->GetNFaceNeighborElements()*S);
    // one scratch per thread with a distinct, reproducible seed per (rank, thread)
    const int rank = fes.GetMyRank();
    for (int t=0; t<omp_get_max_threads(); t++) scratch.emplace_back(1000*rank + t + 1);
    group_sumsq.assign(scratch.size(), std::vector<double>(G, 0.0));
  }

  // element tensor U_e^s (valid after a sweep)
  const ElementTT &Tensor(int e, int s) const { return psi[e*S + s]; }
  // all element tensors, index e*S + s
  const std::vector<ElementTT> &Tensors() const { return psi; }

  /**
   * Builds U_e^s by cross, rounds it, and checks it on check_samples random
   * (angle, group) fibers against dense local solves. Called by the scheduler
   * once all upwind nodes in `in` are complete.
   *
   * With method == FULL the tensor is built instead from the dense solves of
   * all (iaz, ipol, g) of the node, run as an OpenMP taskloop over the angles,
   * and compressed by CompressFull (optionally accumulating the group norms,
   * accumulate_group_norms). With CROSS a DMRG cross samples the cached local
   * solves, warm started from the previous sweep's tensor of the node when its
   * sizes match, and the result is rounded with round_tolerance.
   *
   * @param e  local element
   * @param s  sector (angle set index of the scheduler, = SectorGrid index)
   * @param in incoming edges of the node (LOCAL, GHOST or REFLECT upwind nodes)
   * Side effects: overwrites psi[e*S + s]; updates the executing thread's
   * Scratch (cache, expansions, Stats counters and profile times; with FULL also
   * the Scratch of the threads that run its tasks) and, for FULL with
   * accumulate_group_norms, group_sumsq; advances the thread's random context (check sampling, cross).
   * Called concurrently for different nodes from OpenMP threads.
   */
  void Solve(int e, int s, std::span<const SweepEdge> in) override
  {
    auto &w = scratch[omp_get_thread_num()];
    fes.GetElementDofs(e, w.dofs);
    const int np = w.dofs.Size();
    const int naz = grid.n_az[s];
    const int npol = grid.n_pol[s];

    // cached dense solution of (iaz, ipol, g); the cross asks for one dof at a
    // time, so without the cache each fiber would be solved N_p times
    w.slot.assign(naz*npol*G, -1);
    w.sols.clear();
    w.angle = -1;
    w.up.resize(in.size());
    double t0 = omp_get_wtime(); // profile (Stats::t_*)
    for (std::size_t k=0; k<in.size(); k++)
      Expand(in[k].kind == SweepEdge::REFLECT ? psi[e*S + in[k].set] : Upwind(in[k]), w.up[k]);
    w.stats.t_expand += omp_get_wtime() - t0;
    auto Local = [&](std::size_t iaz, std::size_t ipol, std::size_t g) -> const double * {
      int &k = w.slot[iaz + naz*(ipol + npol*g)];
      if (k < 0) {
        k = w.sols.size() / np;
        w.sols.resize(w.sols.size() + np);
        LocalSolve(w, w.up, e, in, grid.Angle(s, iaz, ipol), g, w.sols.data() + k*np);
      }
      return w.sols.data() + k*np;
    };

    auto &tt = psi[e*S + s];
    const boba::Array<std::size_t, 4> sizes = {std::size_t(naz), std::size_t(npol), std::size_t(np), std::size_t(G)};
    if (method == FULL) {
      // All (angle, group) solves of the node, as OpenMP tasks of one angle each
      // (groups innermost, so each task sets up its angle once). A wave front of
      // the tensor sweep has only a few nodes per processor (one element and one
      // sector each, 2 to 6 at 14 to 28 processors), fewer than the threads, so
      // the threads that would wait at the end of the scheduler's omp for execute
      // the tasks of the nodes still running. Each task uses the scratch of the
      // thread that executes it, reads the node's upwind expansions (w.up) and
      // writes its solutions into the node's slots; a waiting thread may also run
      // tasks of other nodes, so nothing of a node is kept in a thread's scratch
      // across the taskloop except what the node's own thread owns (w.up, w.sols,
      // w.slot). The solves are independent, so the result does not depend on
      // which thread does which.
      w.sols.resize(std::size_t(naz)*npol*G*np);
      for (std::size_t k=0; k<w.slot.size(); k++) w.slot[k] = int(k);
      const auto &up = w.up;
      double *sols = w.sols.data();
      #pragma omp taskloop grainsize(1) default(shared) firstprivate(e, s, naz, np)
      for (int a_loc=0; a_loc<naz*npol; a_loc++) {
        auto &tw = scratch[omp_get_thread_num()];
        const double t_task = omp_get_wtime();
        fes.GetElementDofs(e, tw.dofs);
        tw.angle = -1; // the angle cache belongs to whatever element tw solved last
        const int iaz = a_loc % naz, ipol = a_loc / naz;
        const int a = grid.Angle(s, iaz, ipol);
        for (int g=0; g<G; g++)
          LocalSolve(tw, up, e, in, a, g, sols + std::size_t(iaz + naz*(ipol + npol*g))*np);
        tw.stats.t_solves += omp_get_wtime() - t_task;
      }
      // the taskloop waits for its tasks (implicit taskgroup)
      if (accumulate_group_norms) {
        // group g occupies the contiguous blocks iaz + naz*(ipol + npol*g) of sols,
        // i.e. naz*npol*np consecutive values; sum their squares into this thread's
        // accumulator (the node is owned by this thread, so no race)
        const std::size_t len = std::size_t(naz)*npol*np;
        auto &acc = group_sumsq[omp_get_thread_num()]; // this node's thread (owner of w)
        for (int g=0; g<G; g++) {
          const double *v = sols + g*len;
          double ss = 0.0;
          for (std::size_t i=0; i<len; i++) ss += v[i]*v[i];
          acc[g] += ss;
        }
      }
      const double t1 = omp_get_wtime();
      CompressFull(w, naz, npol, np, tt);
      w.stats.t_compress += omp_get_wtime() - t1;
    } else {
      // reuse the tensor from the previous sweep as the initial guess when available
      ElementTT guess(sizes);
      if (tt.sizes() == sizes) guess = tt;
      else guess.fill_with(1.0);

      // MAXVOL pivots; the patched copy fixes the BoBa index bug for 4 modes (see UPSTREAM_ISSUES.md)
      boba::DMRGCross<double> cross;
      cross.max_sweeps = cross_max_sweeps;
      cross.convergence_tolerance = cross_tolerance;
      cross.two_site_svd_tolerance_relative = cross_tolerance;
      cross.submatrix_selection_type = boba::DMRGCross<double>::SubmatrixSelectionType::MAXVOL;
      tt = cross.apply(guess, [&](boba::Array<std::size_t, 4> i) { return Local(i[azimuth], i[polar], i[group])[i[dof]]; }, w.rng);
      tt.svd_tolerance_relative = round_tolerance;
      tt.svd_tolerance_absolute = 0.0;
      tt.round();
    }

    // every cached block so far was requested by the cross
    const long cross_solves = w.sols.size() / np;
    w.stats.nodes++;
    w.stats.solves += cross_solves;
    for (std::size_t d=1; d<4; d++) w.stats.max_rank = std::max(w.stats.max_rank, tt.ranks(d));

    // sampled check of the rounded tensor against dense local solves. Samples
    // that hit cached fibers are free; new ones are counted as check solves.
    // This measures the local cross/rounding error only, given the upwind tensors.
    double err2 = 0.0, ref2 = 0.0;
    const double t_check0 = omp_get_wtime();
    std::uniform_int_distribution<int> pick(0, naz*npol*G - 1);
    for (int k=0; k<check_samples; k++) {
      const int idx = pick(w.rng);
      const int iaz = idx % naz, ipol = (idx / naz) % npol, g = idx / (naz*npol);
      const double *exact = Local(iaz, ipol, g);
      Fiber(tt, iaz, ipol, g, w.psi2);
      for (int i=0; i<np; i++) {
        err2 += (w.psi2(i) - exact[i]) * (w.psi2(i) - exact[i]);
        ref2 += exact[i] * exact[i];
        if (w.psi2(i) < 0.0) w.stats.check_negative++; // negative after compression
      }
      w.stats.check_values += np;
    }
    w.stats.check_solves += w.sols.size() / np - cross_solves;
    w.stats.t_check += omp_get_wtime() - t_check0;
    if (ref2 > 0) w.stats.max_check_error = std::max(w.stats.max_check_error, std::sqrt(err2 / ref2));
  }

  /**
   * Message format of node (e, s), sent to face neighbor processors: for each
   * of the 4 cores in mode order, three int64 sizes (r_left, n, r_right)
   * followed by the core entries in BoBa's storage order. The size varies per
   * node since the ranks do. Unpack resizes the ghost cores accordingly.
   */
  std::size_t PackSize(int e, int s) const override
  {
    std::size_t bytes = 0;
    for (const auto &core : psi[e*S + s].cores) bytes += 3*sizeof(std::int64_t) + core.size()*sizeof(double);
    return bytes;
  }

  /**
   * Writes the message of node (e, s) into buf (format above, PackSize(e, s)
   * bytes, provided by the scheduler): per core in mode order the three sizes
   * as int64, then its entries as doubles. memcpy is used, so buf needs no
   * alignment. Reads only psi[e*S + s], which is complete when the scheduler packs it.
   */
  void Pack(int e, int s, char *buf) const override
  {
    for (const auto &core : psi[e*S + s].cores) {
      const std::int64_t n[3] = {std::int64_t(core.sizes(0)), std::int64_t(core.sizes(1)), std::int64_t(core.sizes(2))};
      std::memcpy(buf, n, sizeof(n));
      buf += sizeof(n);
      std::memcpy(buf, core.data(), core.size()*sizeof(double));
      buf += core.size()*sizeof(double);
    }
  }

  /**
   * Reads a message in the format of Pack into the ghost tensor of face
   * neighbor element ghost_e (MFEM face neighbor numbering) and sector s:
   * each core is resized to the received (r_left, n, r_right) and its entries
   * copied, so the ranks may differ from the previous message. Overwrites
   * ghost[ghost_e*S + s]; the tensor is then read by Upwind for GHOST edges
   * (and GhostTensor).
   */
  void Unpack(int ghost_e, int s, const char *buf) override
  {
    // per core: three sizes, then r_left * n * r_right entries
    for (auto &core : ghost[ghost_e*S + s].cores) {
      std::int64_t n[3];
      std::memcpy(n, buf, sizeof(n));
      buf += sizeof(n);
      core.resize({std::size_t(n[0]), std::size_t(n[1]), std::size_t(n[2])});
      std::memcpy(core.data(), buf, core.size()*sizeof(double));
      buf += core.size()*sizeof(double);
    }
  }

  // received ghost tensor of face neighbor element ghost_e, sector s
  // (empty cores if no message for (ghost_e, s) has been received, e.g. the ghost
  // element is not upwind of this processor in sector s)
  const ElementTT &GhostTensor(int ghost_e, int s) const { return ghost[ghost_e*S + s]; }

  // expand all element tensors into allium's dense psi(g, a, dof) layout
  // (TransportVectorView), for comparison with InverseAdvectionOperator.
  // out is resized to G * N_angle * (local vector size) and fully overwritten;
  // each (e, a, g) dof fiber is read by Fiber from the tensor of a's sector.
  // Requires a completed sweep (tensors of all local nodes filled).
  void ToDense(mfem::Vector &out) const
  {
    TransportVectorExtents ext(G, quad.Size(), fes.GetVSize());
    out.SetSize(TotalExtent(ext));
    TransportVectorView view(out.GetData(), ext);
    mfem::Array<int> dofs;
    mfem::Vector fiber;
    for (int e=0; e<fes.GetNE(); e++) {
      fes.GetElementDofs(e, dofs);
      for (int a=0; a<quad.Size(); a++) {
        const auto s = grid.set_of[a];
        for (int g=0; g<G; g++) {
          Fiber(psi[e*S + s], grid.iaz_of[a], grid.ipol_of[a], g, fiber);
          for (int i=0; i<dofs.Size(); i++) view(g, a, dofs[i]) = fiber(i);
        }
      }
    }
  }

  // number of stored TT entries on this processor: the sum of the core sizes of
  // all local element tensors (ghost tensors excluded); for the storage ratio
  // against the dense vector size
  std::size_t NumEntries() const
  {
    std::size_t n = 0;
    for (const auto &tt : psi) for (const auto &core : tt.cores) n += core.size();
    return n;
  }

  /**
   * Sum over the threads of the squared group norms accumulated during the sweeps
   * since the last call (accumulate_group_norms, FULL), in the kernel's scaled
   * units, into out (size G, overwritten); resets the accumulators. Local to this
   * processor: the caller reduces over the MPI ranks.
   */
  void TakeGroupSumSq(mfem::Vector &out)
  {
    out.SetSize(G);
    out = 0.0;
    for (auto &acc : group_sumsq) {
      for (int g=0; g<G; g++) out(g) += acc[g];
      std::fill(acc.begin(), acc.end(), 0.0);
    }
  }

  // sum statistics over threads and reset them: counters, clip energy, balance
  // and profile times are summed, max_rank and max_check_error are maxima. Local
  // to this processor (the caller reduces over MPI ranks); call it between
  // sweeps, not while Solve runs.
  Stats TakeStats()
  {
    Stats total;
    for (auto &w : scratch) {
      total.nodes += w.stats.nodes;
      total.solves += w.stats.solves;
      total.check_solves += w.stats.check_solves;
      total.max_rank = std::max(total.max_rank, w.stats.max_rank);
      total.max_check_error = std::max(total.max_check_error, w.stats.max_check_error);
      total.fixup_applied += w.stats.fixup_applied;
      total.fixup_failed += w.stats.fixup_failed;
      total.check_values += w.stats.check_values;
      total.check_negative += w.stats.check_negative;
      total.clamp_inflow += w.stats.clamp_inflow;
      total.clamp_time += w.stats.clamp_time;
      total.rebalanced += w.stats.rebalanced;
      total.rebalance_failed += w.stats.rebalance_failed;
      total.clip_energy += w.stats.clip_energy;
      total.balance += w.stats.balance;
      total.t_expand += w.stats.t_expand;
      total.t_solves += w.stats.t_solves;
      total.t_compress += w.stats.t_compress;
      total.t_check += w.stats.t_check;
      w.stats = Stats();
    }
    return total;
  }
};

} // namespace tensor_sweep
