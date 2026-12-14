/**
 * Element-causal tensor DG sweep for a multigroup transport problem
 *
 *   Omega.grad psi + (sigma_g + tau) psi = q   (tau: optional time absorption 1/(c dt))
 *
 * on [0,1]^d, d = 1 or 2, with upwind DG in space and an Sn product quadrature
 * split into sectors. The angular flux on each element and sector is a tensor
 * train over [azimuth, polar, dof, group] built by cross (see tt_sector_kernel.hpp).
 * The result is checked against allium's dense Sn sweep on the same discretization.
 *
 * Checks (tolerances scale with --cross_tolerance):
 *  - error: tensor sweep vs dense sweep, relative l2 over all (g, a, dof);
 *  - relative_residual: ||L psi_tt - q|| / ||q|| with allium's AdvectionOperator
 *    (skipped with --reflect, AdvectionOperator lacks the reflected inflow term);
 *  - with --global_tt: the assembled global TT vs the element tensors, the TT
 *    residual eta_HO of the dense and tensor solutions, and H vs AdvectionOperator.
 * Runs in parallel except with --global_tt.
 */

#include "checks.hpp"
#include "global_tt.hpp"
#include "multigroup.hpp"

// group- and space-dependent total opacity sigma_g(x) = (1 + 2x^2 + y)(0.5 + 4g/G),
// smooth in x and g so the element tensors have small group ranks
class TestOpacity : public MultiGroupCoefficient
{
public:
  using MultiGroupCoefficient::MultiGroupCoefficient;
  // Opacity of group g (0-based, G = GetVDim() groups) at the physical point of
  // the reference point ip in the element of trans. The point is mapped into a
  // zero-padded 3-vector so that x(1) (= y) is 0 in 1D and the formula above
  // serves both dimensions. Strictly positive (>= 0.5); no side effects.
  double Eval(int g, mfem::ElementTransformation &trans, const mfem::IntegrationPoint &ip) override
  {
    // x = (x, y, 0) in 2D, (x, 0, 0) in 1D: xd is a view of the first dim entries
    mfem::Vector x(3);
    x = 0.0;
    mfem::Vector xd(x, 0, trans.GetSpaceDim());
    trans.Transform(ip, xd);
    const double G = GetVDim();
    return (1.0 + 2.0*x(0)*x(0) + x(1)) * (0.5 + 4.0*g/G);
  }
};

// Driver: parses the options, builds the mesh, DG space, quadrature and sector
// grid, solves the problem once by allium's dense sweep (the reference) and
// --sweeps times by the tensor sector sweep, prints errors, residuals and cost
// statistics, and with --global_tt (or --amen / --amen_jacobi) assembles the
// global TT and the transport TT matrix H, compares residuals, and optionally
// solves H psi = b by BoBa's AMEn for a timing / accuracy comparison.
// Returns 0 if every check passed, else 1 (see checks.hpp; same on all ranks).
int main(int argc, char **argv)
{
  mfem::Mpi::Init(argc, argv);
  const int rank = mfem::Mpi::WorldRank();
  // accumulates the result of all checks (pass_or_fail), see checks.hpp
  bool check = true;

  //
  // Options and their defaults
  //
  // discretization: dimension, elements per dimension, DG order, quadrature size, groups
  int dim = 1;
  int refinement = 8;
  int order = 1;
  int angle_order = 8;
  int num_energy_groups = 16;
  // tensor sweep: cross / rounding tolerance (also scales the check tolerances),
  // time absorption, reflective boundaries, repeated sweeps, node solve method
  double cross_tolerance = 1e-10;
  double time_absorption = 0.0;
  bool reflect = false;
  int sweeps = 1;
  int method = 1;
  // global TT diagnostics (serial) and the AMEn comparison
  bool global = false;
  bool amen = false;
  double amen_tolerance = 1e-8;
  // AMEn sweep limit and enrichment rank (BoBa defaults 20 and 4); a larger sweep
  // limit gives AMEn a fair chance in the sweep vs AMEn timing comparison
  int amen_max_sweeps = 20;
  int amen_kickrank = 4;
  // also solve the element block Jacobi preconditioned system (P H) psi = P b by AMEn
  bool amen_jacobi = false;
  bool amen_verbose = false; // BoBa's per sweep AMEn output
  // AMEn baseline options (see RunAMEn): sparse operator, the local problem size from
  // which AMEn solves matrix-free by GMRES (0: BoBa's default, -1: always direct), and
  // the local GMRES (0: Eigen GMRES, 1: BoBa GMRES) and its iteration limit
  bool amen_sparse = false;
  int amen_direct_max = 0;
  int amen_local_method = 0;
  int amen_local_iters = 30;

  // command line (BoBa's argparser), parsed and validated by parse_check
  ::boba::argparser args(argc, argv);
  args.add_optional_argument(dim, "-d", "--dim", "Spatial dimension, 1 or 2.");
  args.add_optional_argument(refinement, "-r", "--refinement", "Elements in each dimension.");
  args.add_optional_argument(order, "-p", "--order", "DG polynomial order.");
  args.add_optional_argument(angle_order, "-a", "--angle_order", "Polar points (1D) or polar and azimuthal points (2D).");
  args.add_optional_argument(num_energy_groups, "-g", "--num_energy_groups", "Number of energy groups.");
  args.add_optional_argument(cross_tolerance, "-t", "--cross_tolerance", "Tolerance of the element cross and rounding.");
  args.add_optional_argument(time_absorption, "-c", "--time_absorption", "Time absorption 1/(c dt), 0 for steady state.");
  args.add_optional_argument(reflect, "-f", "--reflect", "Reflective boundary at x = 0 (and y = 0 in 2D).");
  args.add_optional_argument(method, "-m", "--method", "Node solve: 0 cross, 1 full solve and TT-SVD.");
  args.add_optional_argument(sweeps, "-s", "--sweeps", "Number of repeated sweeps, later sweeps reuse the tensors as cross initial guesses.");
  args.add_optional_argument(global, "-gt", "--global_tt", "Assemble the global [azimuth, polar, spatial, group] tensor and its TT residual (serial).");
  args.add_optional_argument(amen, "-am", "--amen", "Also solve the global TT system by AMEn (implies --global_tt).");
  args.add_optional_argument(amen_tolerance, "-at", "--amen_tolerance", "AMEn convergence tolerance.");
  args.add_optional_argument(amen_max_sweeps, "-ax", "--amen_max_sweeps", "Maximum number of AMEn sweeps.");
  args.add_optional_argument(amen_kickrank, "-ak", "--amen_kickrank", "AMEn residual enrichment rank (kickrank).");
  args.add_optional_argument(amen_verbose, "-av", "--amen_verbose", "Print BoBa's per sweep AMEn progress.");
  args.add_optional_argument(amen_sparse, "-as", "--amen_sparse", "AMEn on the sparse TT matrix (cores stay sparse in its contractions).");
  args.add_optional_argument(amen_direct_max, "-ad", "--amen_direct_max", "AMEn max_direct_solve_size: larger local problems are solved matrix-free by GMRES (0: BoBa default, -1: always direct).");
  args.add_optional_argument(amen_local_method, "-alm", "--amen_local_method", "AMEn local GMRES (solve3d_2ml method): 0 Eigen GMRES, 1 BoBa GMRES (dense operator cores only), 2 GMRES operator path (required for --amen_sparse).");
  args.add_optional_argument(amen_local_iters, "-ali", "--amen_local_iters", "AMEn local GMRES iteration limit.");
  args.add_optional_argument(amen_jacobi, "-aj", "--amen_jacobi", "Also run AMEn on the element block Jacobi preconditioned system (implies --global_tt).");
  args.parse_check();
  MFEM_VERIFY(dim == 1 || dim == 2, "dim must be 1 or 2");
  // --amen and --amen_jacobi are independent (separate runs keep one variant's
  // failure from hiding the other); both need the global TT system
  global = global || amen || amen_jacobi;
  MFEM_VERIFY(!global || mfem::Mpi::WorldSize() == 1, "--global_tt requires one processor");

  //
  // Mesh, DG space, quadrature
  //
  // uniform Cartesian mesh of [0,1]^dim (quadrilaterals in 2D), distributed over the ranks
  auto serial_mesh = (dim == 1) ? mfem::Mesh::MakeCartesian1D(refinement, 1.0)
    : mfem::Mesh::MakeCartesian2D(refinement, refinement, mfem::Element::QUADRILATERAL, true, 1.0, 1.0, false);
  mfem::ParMesh mesh(MPI_COMM_WORLD, serial_mesh);
  serial_mesh.Clear();
  // discontinuous L2 space with Gauss-Lobatto nodes (element dofs are contiguous)
  mfem::L2_FECollection fec(order, dim, mfem::BasisType::GaussLobatto);
  mfem::ParFiniteElementSpace fes(&mesh, &fec);

  // Gauss-Legendre in 1D, product quadrature in 2D; both split into product-grid
  // sectors (2 half ranges in 1D, 4 quadrants in 2D) by SectorGrid
  std::unique_ptr<AngularQuadrature> quad;
  if (dim == 1) quad = std::make_unique<LegendreQuadrature>(angle_order, 1);
  else quad = std::make_unique<ProductQuadrature>(2, angle_order, 2*angle_order);
  tensor_sweep::SectorGrid grid(*quad);

  // boundary attributes: 1D 1 = left, 2 = right; 2D 1 = bottom (y = 0), 2 = right,
  // 3 = top, 4 = left (x = 0). With --reflect, x = 0 (and y = 0) reflect, the rest is inflow
  BoundaryConditionMap bc;
  if (dim == 1) bc = {{1, reflect ? REFLECTIVE : INFLOW}, {2, INFLOW}};
  else bc = {{1, reflect ? REFLECTIVE : INFLOW}, {2, INFLOW}, {3, INFLOW}, {4, reflect ? REFLECTIVE : INFLOW}};

  // groups log spaced on [0.1, 10] and the opacity above
  auto energy_grid = MultiGroupEnergyGrid::MakeLogSpaced(0.1, 10.0, num_energy_groups);
  TestOpacity sigma(num_energy_groups);

  // dense vectors use allium's psi(g, a, dof) layout of extents (G, Nangle, local dofs)
  const auto G = num_energy_groups;
  const auto Nangle = quad->Size();
  TransportVectorExtents ext(G, Nangle, fes.GetVSize());
  const auto global_elements = mesh.GetGlobalNE();
  if (rank == 0) {
    std::cout << "dim = " << dim << ", elements = " << global_elements << ", order = " << order
              << ", angles = " << Nangle << ", groups = " << G << ", sectors = " << grid.sets.size()
              << ", sector grid = " << grid.n_az[0] << " x " << grid.n_pol[0] << "\n";
  }

  //
  // Source with inflow boundary terms, non-separable in (x, Omega, E)
  //
  // volume source q(x, Omega, E): non-separable, so the element tensors have
  // nontrivial ranks in every mode
  FunctionPhaseSpaceCoefficient q([](const mfem::Vector &x, const mfem::Vector &Omega, double E) {
    return std::exp(-E*(1.0 + 0.5*Omega(0) + 0.3*Omega(1))) * (1.0 + std::sin(M_PI*(x(0) + 0.5*x(1)))) / E;
  });
  // Inflow boundary value psi_in(x, Omega, E) on the INFLOW faces: x is the
  // physical point, Omega the direction, E the energy. Depends on all three
  // arguments so the boundary terms are not separable either; positive.
  FunctionPhaseSpaceCoefficient inflow([](const mfem::Vector &x, const mfem::Vector &Omega, double E) {
    return (1.0 + Omega(0)*Omega(0)) * E*E * std::exp(-E) * (1.0 + x(1));
  });
  // assembled right hand side b = q + inflow face terms, psi(g, a, dof) layout
  mfem::Vector source(TotalExtent(ext));
  FormTransportSource(fes, *quad, energy_grid, q, inflow, source);
  ConstTransportVectorView source_view(source.GetData(), ext);

  // l2 norm of a distributed vector (sum over all ranks)
  auto GlobalNorm = [](const mfem::Vector &v) { return std::sqrt(mfem::InnerProduct(MPI_COMM_WORLD, v, v)); };

  //
  // Dense reference sweep
  //
  // allium's dense Sn sweep L^{-1} b, timed; also provides the local DG matrices
  // shared by the tensor kernel and the TT matrix assembly below
  InverseAdvectionOperator Linv(fes, *quad, sigma, bc);
  if (time_absorption > 0) Linv.SetTimeAbsorption(time_absorption);
  mfem::Vector psi_dense(TotalExtent(ext));
  psi_dense = 0.0;
  mfem::StopWatch timer;
  timer.Start();
  Linv.Mult(source, psi_dense);
  timer.Stop();
  const double dense_time = timer.RealTime();

  //
  // Tensor sector sweep
  //
  // one sweep node per (element, sector), sharing Linv's local matrices
  SweepScheduler sched(mesh, *quad, bc, grid.sets);
  tensor_sweep::TTSectorKernel kernel(fes, *quad, Linv.GetLocalMatrices(), sched, grid);
  // the source is evaluated pointwise in (e, a, g) as the cross requests it
  kernel.source = [&](int e, int a, int g, mfem::Vector &rhs) {
    mfem::Array<int> dofs;
    fes.GetElementDofs(e, dofs);
    for (int i=0; i<dofs.Size(); i++) rhs(i) = source_view(g, a, dofs[i]);
  };
  // kernel options from the command line; the rounding uses the cross tolerance
  kernel.time_dependent = time_absorption > 0;
  kernel.time_absorption = time_absorption;
  kernel.cross_tolerance = cross_tolerance;
  kernel.round_tolerance = cross_tolerance;
  kernel.method = method ? tensor_sweep::TTSectorKernel::FULL : tensor_sweep::TTSectorKernel::CROSS;

  // allium's AdvectionOperator omits reflected inflow terms, so the residual
  // check is only meaningful without reflective boundaries
  AdvectionOperator L(Linv);
  mfem::Vector psi_tt, residual(TotalExtent(ext));
  const double source_norm = GlobalNorm(source);
  const double dense_norm = GlobalNorm(psi_dense);
  // residual of the dense reference: the floor the tensor residual is compared to
  L.Mult(psi_dense, residual);
  residual -= source;
  const double dense_residual = GlobalNorm(residual) / source_norm;
  if (rank == 0) std::cout << "dense relative DG residual = " << dense_residual << "\n";
  // error and relative_residual of the last sweep are the checked values
  double error = 0.0, relative_residual = 0.0;
  for (int sweep=0; sweep<sweeps; sweep++) {
    // one full tensor sweep over all (element, sector) nodes; with CROSS, sweeps
    // after the first start each cross from the stored tensor
    timer.Clear();
    timer.Start();
    sched.Sweep(kernel);
    timer.Stop();
    const double tt_time = timer.RealTime();
    // per-processor counters of this sweep (resets them for the next one)
    auto stats = kernel.TakeStats();

    // error and residual of the expanded tensor solution
    kernel.ToDense(psi_tt);
    L.Mult(psi_tt, residual);
    residual -= source;
    relative_residual = GlobalNorm(residual) / source_norm;
    psi_tt -= psi_dense;
    error = GlobalNorm(psi_tt) / dense_norm;

    // reduce the cost statistics over processors
    long counts[3] = {stats.nodes, stats.solves, stats.check_solves};
    MPI_Allreduce(MPI_IN_PLACE, counts, 3, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
    unsigned long max_rank = stats.max_rank;
    MPI_Allreduce(MPI_IN_PLACE, &max_rank, 1, MPI_UNSIGNED_LONG, MPI_MAX, MPI_COMM_WORLD);
    double max_check = stats.max_check_error;
    MPI_Allreduce(MPI_IN_PLACE, &max_check, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    // stored TT entries vs dense entries, for the storage ratio
    unsigned long entries[2] = {kernel.NumEntries(), static_cast<unsigned long>(TotalExtent(ext))};
    MPI_Allreduce(MPI_IN_PLACE, entries, 2, MPI_UNSIGNED_LONG, MPI_SUM, MPI_COMM_WORLD);

    // report: the dense sweep does one N_p x N_p solve per (element, angle, group)
    if (rank == 0) {
      const double dense_solves = double(global_elements) * Nangle * G;
      std::cout << "sweep " << sweep << ": tt time = " << tt_time << " s (dense " << dense_time << " s)"
                << ", local solves = " << counts[1] << " (" << counts[1] / dense_solves << " of dense)"
                << ", check solves = " << counts[2] << ", max rank = " << max_rank
                << ", storage = " << double(entries[0]) / entries[1] << " of dense"
                << ", max sampled local error = " << max_check << "\n";
      std::cout << "  relative error vs dense = " << error << ", relative DG residual = " << relative_residual << "\n";
    }
  }

  //
  // Global tensor [azimuth, polar, spatial, group] and the TT residual of the
  // transport operator, optionally compared with an unpreconditioned AMEn solve
  // of the same TT system (reported only, AMEn is not checked)
  //
  // checked values of this phase (stay 0 without --global_tt)
  double global_error = 0.0, eta_dense = 0.0, eta_sweep = 0.0, operator_error = 0.0;
  if (global) {
    using namespace tensor_sweep;
    // relative l2 difference ||a - b|| / ||b|| (serial: this phase runs on one rank)
    auto Relative = [](mfem::Vector a, const mfem::Vector &b) {
      a -= b;
      return a.Norml2() / b.Norml2();
    };

    // global TT of the tensor sweep solution: the element tensors embedded in
    // their (sector, element) blocks and summed with rounding
    timer.Clear();
    timer.Start();
    auto psi_global = AssembleGlobalTT(kernel, fes, grid, G, cross_tolerance);
    timer.Stop();
    std::cout << "global tensor: ranks = " << psi_global.ranks_string() << ", compression = "
              << psi_global.compression_rate() << ", assembly time = " << timer.RealTime() << " s\n";
    // its decompression must reproduce the element tensors up to the rounding
    mfem::Vector psi_from_global;
    GlobalToDense(psi_global, *quad, grid, psi_from_global);
    kernel.ToDense(psi_tt);
    global_error = Relative(psi_from_global, psi_tt);
    std::cout << "  relative difference to the element tensors = " << global_error << "\n";

    // TT matrix H of the full DG transport operator (with reflected inflow terms)
    timer.Clear();
    timer.Start();
    auto H = AssembleTransportTTM(fes, *quad, grid, Linv.GetLocalMatrices(), sched, bc, time_absorption > 0, time_absorption);
    timer.Stop();
    std::cout << "transport TT matrix: ranks = " << H.ranks_string() << ", assembly time = " << timer.RealTime() << " s\n";

    // right hand side and dense reference solution as global TTs (near-exact TT-SVD)
    const double tt_tolerance = 1e-14;
    auto b = DenseToGlobal(source, *quad, grid, fes, G, tt_tolerance);
    auto psi_dense_global = DenseToGlobal(psi_dense, *quad, grid, fes, G, tt_tolerance);
    std::cout << "  source ranks = " << b.ranks_string() << ", dense solution ranks = "
              << psi_dense_global.ranks_string() << "\n";

    // without reflection H must agree with allium's AdvectionOperator
    if (!reflect) {
      mfem::Vector Hx;
      GlobalToDense(H * psi_dense_global, *quad, grid, Hx);
      L.Mult(psi_dense, residual);
      operator_error = Relative(Hx, residual);
      std::cout << "  relative difference of H to AdvectionOperator = " << operator_error << "\n";
    }
    // TT residuals eta_HO = ||H psi - b|| / ||b||: the dense sweep solves the same
    // system exactly (round-off), the tensor sweep up to its tolerance
    eta_dense = RelativeResidual(H, psi_dense_global, b);
    eta_sweep = RelativeResidual(H, psi_global, b);
    std::cout << "eta_HO: dense sweep = " << eta_dense << ", tensor sweep = " << eta_sweep << "\n";

    // scalar flux contracted from the global TT vs the dense scalar flux (reported only)
    const auto phi_dense = ScalarFlux(psi_dense, *quad, fes.GetVSize(), G);
    auto phi_error = ScalarFlux(psi_global, *quad, grid);
    phi_error -= phi_dense;
    std::cout << "  tensor sweep scalar flux relative error = " << phi_error.FNorm() / phi_dense.FNorm() << "\n";

    // One AMEn solve of op psi = rhs, configured from the command line, reported as
    // `label`. op is a dense TT matrix (GlobalTTM); with --amen_sparse it is converted
    // to BoBa's SparseTensorTrainMatrix first (dropping the exact zeros of the upwind
    // operator's block structure), whose cores stay sparse in AMEn's contractions.
    // --amen_direct_max sets AMEn's max_direct_solve_size: local problems at least
    // that large are solved by matrix-free GMRES (solve3d_2ml, method and iteration
    // limit from --amen_local_method / --amen_local_iters) instead of assembling and
    // factoring the projected local matrix. The solve time excludes the conversion;
    // eta_HO and the error are measured against the original system H psi = b.
    // Arguments: op the system TT matrix (H, or P H), rhs its right hand side
    // (b, or P b), label the name printed with the results. Captures H, b,
    // psi_dense, the AMEn options and timer (reset by the solve) by reference.
    // Prints time, ranks, eta_HO and the error vs the dense sweep; returns nothing
    // and changes no checked value. The initial guess is the all-ones TT
    // and the random context has a fixed seed, so runs are reproducible.
    auto RunAMEn = [&](const GlobalTTM &op, const GlobalTT &rhs, const std::string &label) {
      // AMEn solver options from the command line
      boba::TensorTrainAMEN<double> amen_solver;
      amen_solver.convergence_tolerance = amen_tolerance;
      amen_solver.max_sweeps = amen_max_sweeps;
      amen_solver.kickrank = amen_kickrank;
      amen_solver.verbose = amen_verbose;
      if (amen_direct_max != 0) amen_solver.max_direct_solve_size = amen_direct_max;
      // local GMRES settings; the iteration limit applies to both GMRES variants
      amen_solver.solve3d_2ml_options.method = amen_local_method;
      amen_solver.solve3d_2ml_options.eigen_gmres_max_iterations = amen_local_iters;
      amen_solver.solve3d_2ml_options.inner_iterations = amen_local_iters;
      boba::random::RandomContext rng(1);
      GlobalTT guess(rhs.sizes());
      guess.fill_with(1.0);
      // timed AMEn solve for a dense or sparse operator type A (generic lambda)
      auto solve = [&](const auto &A) {
        timer.Clear();
        timer.Start();
        auto x = amen_solver.solve(A, rhs, guess, rng);
        timer.Stop();
        return x;
      };
      GlobalTT psi_a;
      if (amen_sparse) {
        // drop exact zeros (threshold 0.0) only, so the sparse operator equals op
        const auto op_sparse = boba::from_dense<4, boba::host_space, boba::host_space, double>(op, 0.0);
        std::cout << label << ": sparse operator, compression rate " << op_sparse.compression_rate() << "\n";
        psi_a = solve(op_sparse);
      } else {
        psi_a = solve(op);
      }
      // round the AMEn solution to the sweep's tolerance so its ranks are
      // comparable with the tensor sweep's, then measure against H psi = b
      psi_a.svd_tolerance_relative = cross_tolerance;
      psi_a.svd_tolerance_absolute = 0.0;
      psi_a.round();
      const double eta_a = RelativeResidual(H, psi_a, b);
      mfem::Vector psi_a_dense;
      GlobalToDense(psi_a, *quad, grid, psi_a_dense);
      const double err_a = Relative(psi_a_dense, psi_dense);
      std::cout << label << ": time = " << timer.RealTime() << " s, ranks = " << psi_a.ranks_string()
                << ", eta_HO = " << eta_a << ", relative error vs dense = " << err_a
                << " (operator " << (amen_sparse ? "sparse" : "dense") << ", max_direct_solve_size "
                << amen_solver.max_direct_solve_size << ", local method " << amen_local_method
                << ", local iterations " << amen_local_iters << ")\n";
    };

    // unpreconditioned AMEn on H psi = b
    if (amen) RunAMEn(H, b, "AMEn");

    // AMEn on the left preconditioned system (P H) psi = P b, P = D^{-1} the element
    // block Jacobi TT matrix; eta_HO is reported for the original system H psi = b.
    // The setup time (P, P H, P b) is reported separately from the solve time.
    if (amen_jacobi) {
      timer.Clear();
      timer.Start();
      auto P = AssembleElementJacobiTTM(fes, *quad, grid, Linv.GetLocalMatrices(), sched,
        time_absorption > 0, time_absorption, 1e-12);
      // the TT matrix-matrix and matrix-vector products multiply the ranks; round
      // both back with a tight relative tolerance
      auto PH = P * H;
      PH.svd_tolerance_relative = 1e-12;
      PH.svd_tolerance_absolute = 0.0;
      PH.round();
      auto Pb = P * b;
      Pb.svd_tolerance_relative = 1e-12;
      Pb.svd_tolerance_absolute = 0.0;
      Pb.round();
      timer.Stop();
      const double setup_time = timer.RealTime();
      std::cout << "element block Jacobi: P ranks = " << P.ranks_string() << ", P H ranks = " << PH.ranks_string()
                << ", setup time = " << setup_time << " s\n";
      RunAMEn(PH, Pb, "AMEn (block Jacobi)");
    }
  }

  //
  // Checks and exit code
  //
  // tensor quantities are checked against 100 times the cross tolerance; the
  // dense solution's TT residual and H vs AdvectionOperator against round-off.
  // AMEn results are reported only.
  // checks on rank 0, the verdict is broadcast so every rank returns the same code
  if (rank == 0) {
    pass_or_fail(check, error, 100*cross_tolerance);
    if (!reflect) pass_or_fail(check, relative_residual, 100*cross_tolerance);
    if (global) {
      pass_or_fail(check, global_error, 100*cross_tolerance);
      pass_or_fail(check, eta_dense, 1e-10);
      pass_or_fail(check, eta_sweep, 100*cross_tolerance);
      if (!reflect) pass_or_fail(check, operator_error, 1e-10);
    }
  }
  int passed = check;
  MPI_Bcast(&passed, 1, MPI_INT, 0, MPI_COMM_WORLD);
  check = passed;
  return final_check(check);
}
