/**
 * Unit checks of the element-causal tensor sweep (tt_sector_kernel.hpp and
 * global_tt.hpp). Runs serially or in parallel; the global tensor checks only
 * run on one processor.
 *
 *  1. SectorGrid: 2 sectors in 1D and 4 in 2D, each a product grid, with
 *     consistent local and full grid indices.
 *  2. Fiber and Expand agree with the decompressed tensor.
 *  3. Tensor sweep agrees with allium's dense sweep in 1D and 2D, with inflow
 *     and reflective boundaries, steady and with time absorption, for both
 *     node solves (CROSS and FULL).
 *  4. A repeated sweep (warm started cross) gives the same solution.
 *  5. In parallel: the received ghost tensors agree with the dense solution on
 *     the face neighbor elements, and a lagged sweep with exact ghost data is a
 *     fixed point (parallel block Jacobi consistency).
 *  6. Serial: the TT matrix H agrees with AdvectionOperator without reflection
 *     and has a small residual H psi - b for the dense solution with reflection.
 */

#include "checks.hpp"
#include "global_tt.hpp"
#include "multigroup.hpp"

namespace
{

using namespace tensor_sweep;

// smooth group- and space-dependent opacity, as in tensor_sweep.cpp
class TestOpacity : public MultiGroupCoefficient
{
public:
  using MultiGroupCoefficient::MultiGroupCoefficient;
  // sigma_g(x) = (1 + 2x^2 + y)(0.5 + 4g/G) for group g (0-based, G = GetVDim())
  // at the physical point of reference point ip in the element of trans. The
  // point is mapped into a zero-padded 3-vector so y = 0 in 1D. Positive, no
  // side effects.
  double Eval(int g, mfem::ElementTransformation &trans, const mfem::IntegrationPoint &ip) override
  {
    // xd views the first dim entries of x = (x, y, 0)
    mfem::Vector x(3);
    x = 0.0;
    mfem::Vector xd(x, 0, trans.GetSpaceDim());
    trans.Transform(ip, xd);
    return (1.0 + 2.0*x(0)*x(0) + x(1)) * (0.5 + 4.0*g/GetVDim());
  }
};

// l2 norm of a distributed vector, summed over all ranks (collective)
double GlobalNorm(const mfem::Vector &v) { return std::sqrt(mfem::InnerProduct(MPI_COMM_WORLD, v, v)); }

// relative global difference ||a - b|| / ||b||
// (a is taken by value and overwritten by a - b; collective over all ranks)
double Relative(mfem::Vector a, const mfem::Vector &b)
{
  a -= b;
  return GlobalNorm(a) / GlobalNorm(b);
}

// angular quadrature of the test: n-point Legendre in 1D, in 2D the product
// quadrature with n polar and 2n azimuthal points (as in tensor_sweep.cpp)
std::unique_ptr<AngularQuadrature> MakeQuadrature(int dim, int n)
{
  if (dim == 1) return std::make_unique<LegendreQuadrature>(n, 1);
  return std::make_unique<ProductQuadrature>(2, n, 2*n);
}

// SectorGrid structure for quadrature quad: sector count, product structure,
// inverse maps, and the factorization Omega = (mu, sqrt(1 - mu^2) cos(phi))
// Returns true if the grid has expected_sectors sectors, is a full product grid,
// every angle appears exactly once, and all indexings are consistent.
bool CheckSectorGrid(const AngularQuadrature &quad, std::size_t expected_sectors)
{
  SectorGrid grid(quad);
  bool ok = grid.sets.size() == expected_sectors && grid.full_product;
  // count[a]: how often angle a occurs in the sector grids (must be once)
  std::vector<int> count(quad.Size(), 0);
  for (std::size_t s=0; s<grid.sets.size(); s++) {
    ok = ok && grid.sets[s].size() == std::size_t(grid.n_az[s]*grid.n_pol[s]);
    for (int ipol=0; ipol<grid.n_pol[s]; ipol++) {
      for (int iaz=0; iaz<grid.n_az[s]; iaz++) {
        // Angle and the inverse maps (set_of, iaz_of, ipol_of) must agree
        const int a = grid.Angle(s, iaz, ipol);
        count[a]++;
        ok = ok && grid.set_of[a] == int(s) && grid.iaz_of[a] == iaz && grid.ipol_of[a] == ipol;
        // all angles of a sector share the signs of their components
        for (int d=0; d<quad.Dimension(); d++) {
          ok = ok && (quad.GetOmega(a)(d) > 0) == (quad.GetOmega(grid.sets[s][0])(d) > 0);
        }
      }
    }
  }
  for (const auto c : count) ok = ok && c == 1;
  // full grid indices of different angles differ and reproduce the direction
  std::set<std::pair<int, int>> seen;
  for (int a=0; a<quad.Size(); a++) {
    const int iaz = grid.FullAzimuth(a), ipol = grid.FullPolar(a);
    ok = ok && seen.insert({iaz, ipol}).second;
    const double mu = grid.pol_values[ipol];
    ok = ok && std::fabs(quad.GetOmega(a)(0) - mu) < 1e-12;
    if (quad.Dimension() == 2) {
      ok = ok && std::fabs(quad.GetOmega(a)(1) - std::sqrt(1.0 - mu*mu)*grid.az_values[iaz]) < 1e-12;
    }
  }
  return ok;
}

// max relative difference of Fiber and Expand and the decompressed tensor for a random TT
// (sizes 3 x 4 x 5 x 6, ranks 1-2-3-2-1, entries uniform in [-1, 1), fixed seed 7).
// Returns max |difference| / max |entry| over all entries; round-off sized when correct.
double CheckFiber()
{
  // random TT: resize each core to (r_left, n, r_right) and fill it
  ElementTT tt({3, 4, 5, 6});
  boba::random::RandomContext rng(7);
  const boba::Array<std::size_t, 5> ranks = {1, 2, 3, 2, 1};
  for (std::size_t d=0; d<4; d++) {
    tt.cores[d].resize({ranks[d], tt.sizes()[d], ranks[d+1]});
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    for (std::size_t k=0; k<tt.cores[d].size(); k++) tt.cores[d].data()[k] = u(rng);
  }
  // reference: BoBa's full decompression; Expand's layout is column major (i, p, j, g)
  const auto full = tt.decompress();
  std::vector<double> expanded;
  Expand(tt, expanded);
  double err = 0.0, ref = 0.0;
  mfem::Vector fiber;
  // compare every entry, through the dof fiber of (i, p, g) and the expansion
  for (std::size_t i=0; i<3; i++) {
    for (std::size_t p=0; p<4; p++) {
      for (std::size_t g=0; g<6; g++) {
        Fiber(tt, i, p, g, fiber);
        for (std::size_t j=0; j<5; j++) {
          err = std::max(err, std::fabs(fiber(j) - full({i, p, j, g})));
          err = std::max(err, std::fabs(expanded[i + 3*(p + 4*(j + 5*g))] - full({i, p, j, g})));
          ref = std::max(ref, std::fabs(full({i, p, j, g})));
        }
      }
    }
  }
  return err / ref;
}

// Errors of one sweep problem, see Run. Entries that do not apply stay 0.
struct Errors
{
  double sweep = 0.0;      // tensor vs dense sweep
  double resweep = 0.0;    // warm started second sweep vs dense
  double ghost = 0.0;      // received ghost tensors vs dense face neighbor data
  double lagged = 0.0;     // lagged sweep with exact ghosts vs dense
  double operator_ = 0.0;  // H vs AdvectionOperator (no reflection)
  double eta_dense = 0.0;  // ||H psi_dense - b|| / ||b||
};

// Solves one problem on [0,1]^dim with the dense and the tensor sweep.
// dim: 1 or 2; order: DG order; reflect: reflective boundary at x = 0 (and
// y = 0 in 2D); time_absorption: tau = 1/(c dt), 0 for steady state; method:
// node solve of the kernel. Fixed sizes: 12 elements (1D) or 4 x 4 (2D), 6
// groups, quadrature order 4, cross and rounding tolerance 1e-10.
// Returns the relative errors (ghost only meaningful in parallel, operator_
// and eta_dense only computed serially). Collective over MPI_COMM_WORLD.
Errors Run(int dim, int order, bool reflect, double time_absorption, TTSectorKernel::Method method)
{
  // mesh, L2 space, quadrature and sector grid (as in tensor_sweep.cpp)
  const int refinement = (dim == 1) ? 12 : 4;
  const int G = 6;
  const double tol = 1e-10;
  auto serial_mesh = (dim == 1) ? mfem::Mesh::MakeCartesian1D(refinement, 1.0)
    : mfem::Mesh::MakeCartesian2D(refinement, refinement, mfem::Element::QUADRILATERAL, true, 1.0, 1.0, false);
  mfem::ParMesh mesh(MPI_COMM_WORLD, serial_mesh);
  mfem::L2_FECollection fec(order, dim, mfem::BasisType::GaussLobatto);
  mfem::ParFiniteElementSpace fes(&mesh, &fec);
  auto quad = MakeQuadrature(dim, 4);
  SectorGrid grid(*quad);

  // boundary attributes: 1D left = 1, right = 2; 2D bottom = 1, right = 2,
  // top = 3, left = 4. The x = 0 (and y = 0) boundaries reflect when requested
  BoundaryConditionMap bc;
  if (dim == 1) bc = {{1, reflect ? REFLECTIVE : INFLOW}, {2, INFLOW}};
  else bc = {{1, reflect ? REFLECTIVE : INFLOW}, {2, INFLOW}, {3, INFLOW}, {4, reflect ? REFLECTIVE : INFLOW}};

  // non-separable source and inflow, so the tensors have nontrivial ranks
  auto energy_grid = MultiGroupEnergyGrid::MakeLogSpaced(0.1, 10.0, G);
  TestOpacity sigma(G);
  // volume source q(x, Omega, E) > 0 at physical point x, direction Omega, energy E
  FunctionPhaseSpaceCoefficient q([](const mfem::Vector &x, const mfem::Vector &Omega, double E) {
    return std::exp(-E*(1.0 + 0.5*Omega(0) + 0.3*Omega(1))) * (1.0 + std::sin(M_PI*(x(0) + 0.5*x(1)))) / E;
  });
  // inflow boundary value psi_in(x, Omega, E) > 0 on the INFLOW faces
  FunctionPhaseSpaceCoefficient inflow([](const mfem::Vector &x, const mfem::Vector &Omega, double E) {
    return (1.0 + Omega(0)*Omega(0)) * E*E * std::exp(-E) * (1.0 + x(1));
  });
  // right hand side b (source plus inflow face terms) in the psi(g, a, dof) layout
  TransportVectorExtents ext(G, quad->Size(), fes.GetVSize());
  mfem::Vector source(TotalExtent(ext));
  FormTransportSource(fes, *quad, energy_grid, q, inflow, source);
  ConstTransportVectorView source_view(source.GetData(), ext);

  // dense reference: allium's Sn sweep psi_dense = L^{-1} b
  InverseAdvectionOperator Linv(fes, *quad, sigma, bc);
  if (time_absorption > 0) Linv.SetTimeAbsorption(time_absorption);
  mfem::Vector psi_dense(TotalExtent(ext)), psi_tt;
  psi_dense = 0.0;
  Linv.Mult(source, psi_dense);

  // tensor kernel on the same local matrices, one sweep node per (element, sector);
  // the source callback copies the dofs of element e from b
  SweepScheduler sched(mesh, *quad, bc, grid.sets);
  TTSectorKernel kernel(fes, *quad, Linv.GetLocalMatrices(), sched, grid);
  kernel.source = [&](int e, int a, int g, mfem::Vector &rhs) {
    mfem::Array<int> dofs;
    fes.GetElementDofs(e, dofs);
    for (int i=0; i<dofs.Size(); i++) rhs(i) = source_view(g, a, dofs[i]);
  };
  kernel.time_dependent = time_absorption > 0;
  kernel.time_absorption = time_absorption;
  kernel.cross_tolerance = tol;
  kernel.round_tolerance = tol;
  kernel.method = method;

  // first (exact dependency) sweep vs dense
  Errors out;
  sched.Sweep(kernel);
  kernel.ToDense(psi_tt);
  out.sweep = Relative(psi_tt, psi_dense);

  // ghost tensors (sent during the exact sweep) vs dense face neighbor data
  const int nghost = mesh.GetNFaceNeighborElements();
  double ghost_err2 = 0.0, ghost_ref2 = 0.0;
  {
    // per (g, a): copy the dense solution into a grid function and exchange it,
    // which gives the dense values on the face neighbor (ghost) elements
    mfem::ParGridFunction gf(&fes);
    ConstTransportVectorView dense(psi_dense.GetData(), ext);
    mfem::Array<int> dofs;
    mfem::Vector fiber;
    for (int g=0; g<G; g++) {
      for (int a=0; a<quad->Size(); a++) {
        for (int i=0; i<fes.GetVSize(); i++) gf(i) = dense(g, a, i);
        gf.ExchangeFaceNbrData();
        const auto &fnbr = gf.FaceNbrData();
        for (int ge=0; ge<nghost; ge++) {
          // a ghost tensor is only received in sectors where the ghost element is upwind
          const auto &tt = kernel.GhostTensor(ge, grid.set_of[a]);
          if (tt.cores[0].size() == 0) continue;
          // accumulate the squared error of the ghost tensor's dof fiber
          fes.GetFaceNbrElementVDofs(ge, dofs);
          Fiber(tt, grid.iaz_of[a], grid.ipol_of[a], g, fiber);
          for (int i=0; i<dofs.Size(); i++) {
            ghost_err2 += std::pow(fiber(i) - fnbr(dofs[i]), 2);
            ghost_ref2 += std::pow(fnbr(dofs[i]), 2);
          }
        }
      }
    }
  }
  // global relative error; stays 0 when no rank has ghost tensors (serial)
  double sums[2] = {ghost_err2, ghost_ref2};
  MPI_Allreduce(MPI_IN_PLACE, sums, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  if (sums[1] > 0) out.ghost = std::sqrt(sums[0] / sums[1]);

  // warm started repeat: the stored tensors are the initial guesses
  sched.Sweep(kernel);
  kernel.ToDense(psi_tt);
  out.resweep = Relative(psi_tt, psi_dense);

  // lagged sweep: the ghost tensors of the converged sweep are exact, so
  // ignoring the GHOST dependencies must reproduce the same solution
  sched.Sweep(kernel, true);
  kernel.ToDense(psi_tt);
  out.lagged = Relative(psi_tt, psi_dense);

  // serial only (global_tt.hpp): TT matrix H, b and the dense solution as global
  // TTs (near-exact TT-SVD), the TT residual of the dense solution, and without
  // reflection H x vs allium's AdvectionOperator applied to psi_dense
  if (mfem::Mpi::WorldSize() == 1) {
    auto H = AssembleTransportTTM(fes, *quad, grid, Linv.GetLocalMatrices(), sched, bc, time_absorption > 0, time_absorption);
    auto b = DenseToGlobal(source, *quad, grid, fes, G, 1e-14);
    auto x = DenseToGlobal(psi_dense, *quad, grid, fes, G, 1e-14);
    out.eta_dense = RelativeResidual(H, x, b);
    if (!reflect) {
      AdvectionOperator L(Linv);
      mfem::Vector Hx, Lx(TotalExtent(ext));
      GlobalToDense(H * x, *quad, grid, Hx);
      L.Mult(psi_dense, Lx);
      out.operator_ = Relative(Hx, Lx);
    }
  }
  return out;
}

} // namespace

// Runs all checks listed at the top of the file: the sector grid and fiber
// checks, then Run for every (method, case) pair, with tolerances 1e-14 (fiber),
// 1e-8 (sweep errors, cross tolerance 1e-10) and 1e-12 (TT residual, operator).
// Returns 0 if every check passed, else 1 (see checks.hpp).
int main(int argc, char **argv)
{
  mfem::Mpi::Init(argc, argv);
  const int rank = mfem::Mpi::WorldRank();
  // accumulates the result of all checks, see checks.hpp
  bool check = true;

  // only rank 0 prints; every rank computes the same verdict from reduced errors
  std::ostringstream discard;
  auto *cout_buf = std::cout.rdbuf();
  if (rank != 0) std::cout.rdbuf(discard.rdbuf());

  // checks 1 and 2: sector grids of a 1D and a 2D quadrature, Fiber / Expand
  {
    auto quad1 = MakeQuadrature(1, 8);
    auto quad2 = MakeQuadrature(2, 4);
    const bool sector_grid_1d = CheckSectorGrid(*quad1, 2);
    const bool sector_grid_2d = CheckSectorGrid(*quad2, 4);
    pass_or_fail_bool(check, sector_grid_1d);
    pass_or_fail_bool(check, sector_grid_2d);
    const double fiber_error = CheckFiber();
    pass_or_fail(check, fiber_error, 1e-14);
  }

  // checks 3 to 6: every case with both node solves. The ghost check only applies
  // in parallel, the global TT checks only serially
  // (dim, order, reflect, time absorption)
  const std::vector<std::tuple<int, int, bool, double>> cases = {
    {1, 1, false, 0.0}, {1, 2, true, 5.0}, {2, 1, false, 0.0}, {2, 1, true, 0.0}, {2, 2, true, 10.0}};
  const double tol = 1e-8;
  for (const auto method : {TTSectorKernel::CROSS, TTSectorKernel::FULL})
  for (const auto &[dim, order, reflect, tau] : cases) {
    std::cout << "dim = " << dim << ", order = " << order << ", reflect = " << reflect
              << ", time absorption = " << tau << ", method = " << (method == TTSectorKernel::FULL ? "full" : "cross") << "\n";
    const auto err = Run(dim, order, reflect, tau, method);
    pass_or_fail(check, err.sweep, tol);
    pass_or_fail(check, err.resweep, tol);
    pass_or_fail(check, err.lagged, tol);
    if (mfem::Mpi::WorldSize() > 1) pass_or_fail(check, err.ghost, tol);
    if (mfem::Mpi::WorldSize() == 1) {
      pass_or_fail(check, err.eta_dense, 1e-12);
      if (!reflect) pass_or_fail(check, err.operator_, 1e-12);
    }
  }

  // restore rank > 0's output before returning
  std::cout.rdbuf(cout_buf);
  return final_check(check);
}
