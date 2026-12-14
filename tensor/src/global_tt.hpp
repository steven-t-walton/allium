#pragma once

/**
 * Global tensor train of the angular flux on one processor,
 *
 *   I in R^{N_az x N_pol x N_x x G}, modes [azimuth, polar, spatial, group],
 *
 * assembled from the element
 * sector tensors of a TTSectorKernel. Also builds the TT matrix H of the same DG
 * transport operator as the sweep, so that the global residual
 *
 *   eta_HO = ||H I - b||_F / ||b||_F
 *
 * can be evaluated in TT form and H I = b can be solved by AMEn for comparison.
 *
 * Requires a serial mesh, an L2 space with contiguous element dofs, a quadrature
 * whose sectors tile a full product grid (SectorGrid::full_product), and a mesh
 * on which the sign of Omega.n on every face is constant within each sector
 * (the same assumption the sector sweep makes). The spatial cores of H are
 * dense N_x x N_x matrices, so this is meant for moderate problem sizes.
 */

#include "tt_sector_kernel.hpp"

namespace tensor_sweep
{

// the dof mode of the element tensors becomes the spatial mode of the global tensor
// GlobalTT: 4-mode TT vector on the host (cores (r_k, n_k, r_{k+1}), column major);
// GlobalTTM: 4-mode TT matrix (cores (r_k, n_row, n_col, r_{k+1})); HostMatrix: a
// dense host matrix used as a rank one TT matrix factor
using GlobalTT = boba::TensorTrain<4, boba::host_space, double>;
using GlobalTTM = boba::TensorTrainMatrix<4, boba::host_space, double>;
using HostMatrix = boba::Matrix<boba::host_space, double>;

// mode sizes (N_az, N_pol, N_x, G) of the global tensor, N_x = local vector size of fes
/**
 * grid: sector grid, provides the full grid sizes n_az_full and n_pol_full.
 * fes:  spatial (L2) space, N_x = fes.GetVSize().
 * G:    number of energy groups.
 * Returns the mode sizes in Mode order [azimuth, polar, dof, group].
 */
inline boba::Array<std::size_t, 4> GlobalSizes(const SectorGrid &grid, const mfem::FiniteElementSpace &fes, int G)
{
  return {std::size_t(grid.n_az_full), std::size_t(grid.n_pol_full), std::size_t(fes.GetVSize()), std::size_t(G)};
}

// first dof of element e, the element dofs must be contiguous (true for L2
// spaces), so element e owns the spatial index range [FirstDof, FirstDof + N_p)
/**
 * fes: finite element space; e: local element index.
 * Returns the global (local vector) index of the first dof of element e.
 * Aborts (MFEM_VERIFY) if the dofs of e are not consecutive. Allocates a
 * temporary dof array per call.
 */
inline int FirstDof(const mfem::FiniteElementSpace &fes, int e)
{
  mfem::Array<int> dofs;
  fes.GetElementDofs(e, dofs);
  for (int i=0; i<dofs.Size(); i++) MFEM_VERIFY(dofs[i] == dofs[0] + i, "element dofs are not contiguous");
  return dofs[0];
}

/**
 * Global tensor I = sum_{K,o} E_K^o(U_K^o), where E_K^o places the element
 * tensor U_K^o (sizes n_az^o x n_pol^o x N_p x G) into the block of I starting
 * at (az_offset[o], pol_offset[o], FirstDof(K), 0) and is zero elsewhere. The
 * blocks are disjoint, so I holds every element value exactly once.
 * Each embedding adds the element ranks to the running sum, so the sum is
 * rounded with relative tolerance `tolerance` after every addition to keep
 * the ranks bounded. This is a serial diagnostic, not part of the sweep.
 *
 * kernel:    tensor sweep kernel; kernel.Tensor(e, s) is U_K^o (scaled units,
 *            exactly as stored; no group scaling is applied here).
 * fes:       spatial L2 space with contiguous element dofs (see FirstDof).
 * grid:      sector grid with full_product (aborts otherwise); az_offset /
 *            pol_offset give each sector's block in the full angular grid.
 * G:         number of groups (size of the group mode).
 * tolerance: relative SVD tolerance of the rounding (absolute tolerance 0).
 * Returns the assembled global TT. Cost: NE*S additions and roundings.
 * Called from tensor_sweep.cpp with the cross tolerance.
 */
inline GlobalTT AssembleGlobalTT(const TTSectorKernel &kernel, const mfem::FiniteElementSpace &fes,
  const SectorGrid &grid, int G, double tolerance)
{
  MFEM_VERIFY(grid.full_product, "sectors do not tile a product grid");
  // start from the zero tensor with the global mode sizes
  GlobalTT out(GlobalSizes(grid, fes, G));
  out.svd_tolerance_relative = tolerance;
  out.svd_tolerance_absolute = 0.0;
  // embed every (element, sector) tensor at its (azimuth, polar, dof) offset; the
  // group mode is not split, so its offset is 0. Rounding after each addition
  // keeps the ranks of the running sum from growing as the sum of all element ranks
  for (int e=0; e<fes.GetNE(); e++) {
    const std::size_t first = FirstDof(fes, e);
    for (std::size_t s=0; s<grid.sets.size(); s++) {
      out.add_subtrain(kernel.Tensor(e, s), {std::size_t(grid.az_offset[s]), std::size_t(grid.pol_offset[s]), first, 0});
      out.round();
    }
  }
  return out;
}

// global tensor to allium's dense psi(g, a, dof) layout: decompresses the full
// tensor (N_az N_pol N_x G entries) and gathers angle a from (FullAzimuth(a), FullPolar(a))
/**
 * tt:   global tensor (sizes from GlobalSizes).
 * quad: angular quadrature; its angle order defines the dense angle index a.
 * grid: sector grid mapping angle a to its full grid position.
 * out:  output, resized to G * N_angle * N_x and overwritten.
 * Allocates the full decompressed tensor, so it is only for moderate sizes.
 */
inline void GlobalToDense(const GlobalTT &tt, const AngularQuadrature &quad, const SectorGrid &grid, mfem::Vector &out)
{
  // full(iaz, ipol, i, g): dense copy of the TT (the expensive step)
  const auto full = tt.decompress();
  const auto V = tt.sizes()[dof], G = tt.sizes()[group];
  TransportVectorExtents ext(G, quad.Size(), V);
  out.SetSize(TotalExtent(ext));
  TransportVectorView view(out.GetData(), ext);
  // gather: each quadrature angle a reads its (iaz, ipol) slice of the full tensor;
  // grid points that are not angles do not exist when full_product holds
  for (std::size_t g=0; g<G; g++) {
    for (int a=0; a<quad.Size(); a++) {
      const std::size_t iaz = grid.FullAzimuth(a), ipol = grid.FullPolar(a);
      for (std::size_t i=0; i<V; i++) view(g, a, i) = full({iaz, ipol, i, g});
    }
  }
}

// TT-SVD with relative tolerance `tolerance` of a vector in allium's dense
// psi(g, a, dof) layout; the inverse of GlobalToDense up to the tolerance
/**
 * v:         dense vector of size G * N_angle * N_x in allium's TransportVector layout.
 * quad:      angular quadrature (angle order of v).
 * grid:      sector grid with full_product (aborts otherwise).
 * fes:       spatial space (N_x = fes.GetVSize()).
 * G:         number of groups.
 * tolerance: relative SVD tolerance of the compression (absolute tolerance 0).
 * Returns the compressed global TT. Allocates the full N_az x N_pol x N_x x G
 * tensor. Used in tensor_sweep.cpp for the source b and the dense solution.
 */
inline GlobalTT DenseToGlobal(const mfem::Vector &v, const AngularQuadrature &quad, const SectorGrid &grid,
  const mfem::FiniteElementSpace &fes, int G, double tolerance)
{
  MFEM_VERIFY(grid.full_product, "sectors do not tile a product grid");
  const auto sizes = GlobalSizes(grid, fes, G);
  const std::size_t V = sizes[dof];
  TransportVectorExtents ext(G, quad.Size(), V);
  ConstTransportVectorView view(v.GetData(), ext);
  // scatter v into the full 4-mode tensor at (FullAzimuth(a), FullPolar(a), i, g)
  boba::Tensor<4, boba::host_space, double> full(sizes);
  for (int g=0; g<G; g++) {
    for (int a=0; a<quad.Size(); a++) {
      const std::size_t iaz = grid.FullAzimuth(a), ipol = grid.FullPolar(a);
      for (std::size_t i=0; i<V; i++) full({iaz, ipol, i, std::size_t(g)}) = view(g, a, i);
    }
  }
  // TT-SVD of the full tensor
  GlobalTT tt(sizes);
  tt.svd_tolerance_relative = tolerance;
  tt.svd_tolerance_absolute = 0.0;
  tt.compress(full);
  return tt;
}

/**
 * Scalar flux phi(dof, g) = sum_a w_a psi(a, dof, g) contracted from the global
 * tensor without decompression: the quadrature weights are summed against the
 * two angular cores into a vector of size r2, which is then pushed through the
 * dof and group cores. Cost O(N_angle r1 r2 + N_x r2 r3 + N_x r3 G).
 *
 * tt:   global tensor (as stored: the values are not rescaled by group).
 * quad: angular quadrature (weights w_a).
 * grid: sector grid mapping angle a to its full grid indices.
 * Returns the dense V x G matrix phi(i, g). No MPI.
 */
inline mfem::DenseMatrix ScalarFlux(const GlobalTT &tt, const AngularQuadrature &quad, const SectorGrid &grid)
{
  const auto &c0 = tt.cores[azimuth];
  const auto &c1 = tt.cores[polar];
  const auto &c2 = tt.cores[dof];
  const auto &c3 = tt.cores[group];
  const std::size_t r1 = c0.sizes(2), r2 = c1.sizes(2), r3 = c2.sizes(2), V = c2.sizes(1), G = c3.sizes(1);
  // left(b) = sum_a w_a sum_k C0(0, iaz(a), k) C1(k, ipol(a), b)
  std::vector<double> left(r2, 0.0);
  for (int a=0; a<quad.Size(); a++) {
    const std::size_t iaz = grid.FullAzimuth(a), ipol = grid.FullPolar(a);
    for (std::size_t b=0; b<r2; b++) {
      for (std::size_t k=0; k<r1; k++) left[b] += quad.GetWeight(a) * c0({0, iaz, k}) * c1({k, ipol, b});
    }
  }
  // phi(i, g) = sum_c (left^T C2(:, i, c)) C3(c, g, 0)
  mfem::DenseMatrix phi(V, G);
  phi = 0.0;
  for (std::size_t i=0; i<V; i++) {
    for (std::size_t c=0; c<r3; c++) {
      double t = 0.0;
      for (std::size_t b=0; b<r2; b++) t += left[b] * c2({b, i, c});
      for (std::size_t g=0; g<G; g++) phi(i, g) += t * c3({c, g, 0});
    }
  }
  return phi;
}

// scalar flux phi(dof, g) of a vector in allium's dense psi(g, a, dof) layout,
// the dense reference for the TT version above
/**
 * v:    dense vector in TransportVector layout (G, N_angle, V).
 * quad: angular quadrature (weights).
 * V:    number of spatial dofs; G: number of groups.
 * Returns phi(i, g) = sum_a w_a v(g, a, i) as a V x G dense matrix.
 */
inline mfem::DenseMatrix ScalarFlux(const mfem::Vector &v, const AngularQuadrature &quad, int V, int G)
{
  TransportVectorExtents ext(G, quad.Size(), V);
  ConstTransportVectorView view(v.GetData(), ext);
  mfem::DenseMatrix phi(V, G);
  phi = 0.0;
  for (int g=0; g<G; g++) {
    for (int a=0; a<quad.Size(); a++) {
      for (int i=0; i<V; i++) phi(i, g) += quad.GetWeight(a) * view(g, a, i);
    }
  }
  return phi;
}

/**
 * TT matrix of the transport operator applied by the sweep,
 *
 *   H = sum_s sum_d [Omega_d]_s (x) K_{s,d} (x) I_G + sum_g I (x) I (x) M_g (x) e_g e_g^T
 *       [+ tau I (x) I (x) M_t (x) I_G] + reflected inflow terms,
 *
 * where [Omega_d]_s is diagonal over the (azimuth, polar) grid and supported on
 * sector s, and K_{s,d} collects the d component of the gradient and the upwind
 * face terms of sector s. Omega_x = mu is a polar factor and Omega_y =
 * sqrt(1 - mu^2) cos(phi) is a product of polar and azimuthal factors, so every
 * term has TT rank one. A reflective face with normal n couples angle a to its
 * reflection ra; the reflection is a product of azimuthal and polar permutations.
 *
 * Unlike allium's AdvectionOperator, H includes the reflected inflow terms, so
 * H psi = b holds for the sweep solution with reflective boundaries too.
 * Sign conventions follow DGLocalMatrices: a face term (Omega.n) Face(f,i,j)
 * uses the normal out of side i; with the stored normal pointing out of side 0
 * this is +n_d for row side 0 and -n_d for row side 1. The terms are summed
 * and rounded one at a time with BoBa's default relative tolerance (1e-12),
 * which removes only numerically redundant rank; the operator check against
 * AdvectionOperator agrees to ~1e-13 relative.
 *
 * fes: serial L2 space; mats: matrices of the same space (and time mass when
 * time_dependent); sched: scheduler providing the face normals; bc: the same
 * map the scheduler was built with.
 * quad: angular quadrature; grid: its sector grid (full_product required).
 * time_dependent: add the time absorption term tau M_t with tau =
 * time_absorption (in tensor_sweep.cpp: time_absorption > 0).
 *
 * Returns H with row and column mode sizes GlobalSizes(grid, fes, G).
 * Aborts if the quadrature is not a product of grid factors, if Omega.n
 * changes sign within a sector on some face, if a reflection is not a product
 * of azimuthal and polar permutations, or if run on more than one rank.
 * Allocates dense V x V spatial factors for every term.
 */
inline GlobalTTM AssembleTransportTTM(mfem::ParFiniteElementSpace &fes, const AngularQuadrature &quad,
  const SectorGrid &grid, const DGLocalMatrices &mats, const SweepScheduler &sched,
  const BoundaryConditionMap &bc, bool time_dependent, double time_absorption)
{
  MFEM_VERIFY(grid.full_product, "sectors do not tile a product grid");
  MFEM_VERIFY(fes.GetNRanks() == 1, "the global transport TT matrix is serial");
  auto &mesh = *fes.GetMesh();
  const int dim = mesh.Dimension();
  const int G = mats.NumGroups();
  const int S = grid.sets.size();
  const auto sizes = GlobalSizes(grid, fes, G);
  const std::size_t naz = sizes[azimuth], npol = sizes[polar], V = sizes[dof];
  constexpr double tol = 1e-12;

  // direction factors on the full grids: d = 0 (x) is mu, a pure polar factor
  // (azimuthal factor 1); in 2D d = 1 (y) is cos(phi) * sqrt(1 - mu^2)
  // Omega_d = az_factor[d][iaz] * pol_factor[d][ipol]
  std::vector<std::vector<double>> az_factor(dim, std::vector<double>(naz, 1.0));
  std::vector<std::vector<double>> pol_factor(dim);
  for (std::size_t p=0; p<npol; p++) pol_factor[0].push_back(grid.pol_values[p]);
  if (dim == 2) {
    az_factor[1] = grid.az_values;
    for (std::size_t p=0; p<npol; p++) pol_factor[1].push_back(std::sqrt(1.0 - grid.pol_values[p]*grid.pol_values[p]));
  }
  // check that every quadrature direction is reproduced by the factorization
  for (int a=0; a<quad.Size(); a++) {
    for (int d=0; d<dim; d++) {
      const double factored = az_factor[d][grid.FullAzimuth(a)] * pol_factor[d][grid.FullPolar(a)];
      MFEM_VERIFY(std::fabs(factored - quad.GetOmega(a)(d)) < tol, "direction is not a product of grid factors");
    }
  }

  // H starts as the zero TT matrix; terms are added one at a time
  GlobalTTM H(sizes, sizes);
  H.svd_tolerance_absolute = 0.0;
  // H += az (x) pol (x) space (x) energy, a rank one TT matrix
  // (the argument matrices are copied into the TT matrix cores; H is rounded
  // after each addition with its own SVD tolerances)
  auto Add = [&](const HostMatrix &az, const HostMatrix &pol, const HostMatrix &space, const HostMatrix &energy) {
    boba::Array<HostMatrix, 4> m;
    m[azimuth] = az;
    m[polar] = pol;
    m[dof] = space;
    m[group] = energy;
    H += boba::make_ttm_from_matrices<4, boba::host_space, double>(m);
    H.round();
  };
  // n x n identity factor
  auto Identity = [](std::size_t n) {
    HostMatrix I({n, n});
    I.set_to_identity_matrix();
    return I;
  };
  // m x n zero factor
  auto Zero = [](std::size_t m, std::size_t n) {
    HostMatrix Z({m, n});
    Z.fill_with_zeros();
    return Z;
  };
  // [Omega_d]_s, optionally followed by the angular permutations R_az, R_pol
  // Returns the (azimuthal, polar) factor pair: diagonal entries az_factor[d][i]
  // and pol_factor[d][i] on the rows i of sector s's blocks, zero elsewhere. With
  // R_az/R_pol the entry is moved to column R(i), so row angle a couples to the
  // column angle ra (the reflected angle); Omega_d is evaluated at the row angle.
  auto Angular = [&](int s, int d, const std::vector<int> *R_az, const std::vector<int> *R_pol) {
    auto az = Zero(naz, naz);
    auto pol = Zero(npol, npol);
    for (int k=0; k<grid.n_az[s]; k++) {
      const std::size_t i = grid.az_offset[s] + k;
      az({i, std::size_t(R_az ? (*R_az)[i] : i)}) = az_factor[d][i];
    }
    for (int k=0; k<grid.n_pol[s]; k++) {
      const std::size_t i = grid.pol_offset[s] + k;
      pol({i, std::size_t(R_pol ? (*R_pol)[i] : i)}) = pol_factor[d][i];
    }
    return std::make_pair(az, pol);
  };
  // K(dofs of e1, dofs of e2) += scale * B
  // (uses the contiguous dof ranges of FirstDof; B is an N_p x N_p local matrix)
  auto AddBlock = [&](HostMatrix &K, int e1, int e2, const mfem::DenseMatrix &B, double scale) {
    const std::size_t r0 = FirstDof(fes, e1), c0 = FirstDof(fes, e2);
    for (int i=0; i<B.Height(); i++) {
      for (int j=0; j<B.Width(); j++) K({r0 + i, c0 + j}) += scale * B(i, j);
    }
  };

  // sign of Omega.n on face f in sector s, checked to be constant over the sector
  // Returns +1 (outflow from side 0), -1 (inflow into side 0), or 0 if Omega.n
  // vanishes (within tol) for every angle of the sector. Side effect: sets nor
  // to the normal out of side 0 of face f.
  mfem::Vector nor;
  auto Sign = [&](int f, int s) {
    sched.OutwardNormal(f, 0, nor);
    int sign = 0;
    for (const auto a : grid.sets[s]) {
      const double dot = quad.GetOmega(a) * nor;
      const int sa = (dot > tol) - (dot < -tol);
      MFEM_VERIFY(sign == 0 || sa == 0 || sa == sign, "Omega.n changes sign within a sector");
      if (sa != 0) sign = sa;
    }
    return sign;
  };

  // boundary attribute of each face, -1 for interior faces
  std::vector<int> face_attr(mesh.GetNumFaces(), -1);
  for (int be=0; be<mesh.GetNBE(); be++) face_attr[mesh.GetBdrElementFaceIndex(be)] = mesh.GetBdrAttribute(be);

  // streaming and upwind face terms: for each sector and direction component d,
  // K_{s,d} = sum_e Grad(d,e) + upwind face terms weighted by n_d, where the
  // upwind side is fixed per sector because the sign of Omega.n is
  for (int s=0; s<S; s++) {
    for (int d=0; d<dim; d++) {
      auto K = Zero(V, V);
      for (int e=0; e<mesh.GetNE(); e++) AddBlock(K, e, e, mats.Grad(d, e), 1.0);
      // face terms: which side is upwind is decided once per (face, sector)
      for (int f=0; f<mesh.GetNumFaces(); f++) {
        const int sign = Sign(f, s); // also sets nor, the normal out of side 0
        const double nd = nor(d);
        const auto &info = mesh.GetFaceInformation(f);
        const int e1 = info.element[0].index;
        if (info.IsInterior()) {
          const int e2 = info.element[1].index;
          // sign > 0: e1 upwind (outflow term on e1, inflow term on e2), sign < 0: e2 upwind
          if (sign > 0) {
            AddBlock(K, e1, e1, mats.Face(f, 0, 0), nd);
            AddBlock(K, e2, e1, mats.Face(f, 1, 0), -nd);
          } else if (sign < 0) {
            AddBlock(K, e1, e2, mats.Face(f, 0, 1), nd);
            AddBlock(K, e2, e2, mats.Face(f, 1, 1), -nd);
          }
        } else if (sign > 0) {
          // boundary outflow; boundary inflow is data in the source
          AddBlock(K, e1, e1, mats.Face(f, 0, 0), nd);
        }
      }
      const auto [az, pol] = Angular(s, d, nullptr, nullptr);
      Add(az, pol, K, Identity(G));
      // the streaming operator is group independent: identity in the group mode
    }
  }

  // reflected inflow: + (Omega_a.n) Face(f,0,0) psi(ra) on inflow angles of reflective faces,
  // grouped by the reflection map
  std::map<std::vector<int>, std::vector<int>> faces_of_map;
  // key: the full angle map a -> ra of a reflective face (determined by its
  // normal), value: the faces sharing that map; one set of TT terms per map
  for (int f=0; f<mesh.GetNumFaces(); f++) {
    if (face_attr[f] < 0 || bc.at(face_attr[f]) != REFLECTIVE) continue;
    sched.OutwardNormal(f, 0, nor);
    std::vector<int> map(quad.Size());
    for (int a=0; a<quad.Size(); a++) map[a] = quad.GetReflectedAngleIndex(a, nor);
    faces_of_map[map].push_back(f);
  }
  for (const auto &[map, faces] : faces_of_map) {
    // factor the angle map a -> ra into full grid permutations R_az and R_pol
    std::vector<int> R_az(naz, -1), R_pol(npol, -1);
    for (int a=0; a<quad.Size(); a++) {
      auto &raz = R_az[grid.FullAzimuth(a)];
      auto &rpol = R_pol[grid.FullPolar(a)];
      MFEM_VERIFY(raz < 0 || raz == grid.FullAzimuth(map[a]), "reflection is not an azimuthal permutation");
      MFEM_VERIFY(rpol < 0 || rpol == grid.FullPolar(map[a]), "reflection is not a polar permutation");
      raz = grid.FullAzimuth(map[a]);
      rpol = grid.FullPolar(map[a]);
    }
    // one term per (sector, component): K holds the side-0 face blocks of all
    // faces with this map that are inflow for sector s, weighted by n_d, and the
    // angular factor maps the inflow row angle a to the outgoing column angle ra
    for (int s=0; s<S; s++) {
      for (int d=0; d<dim; d++) {
        auto K = Zero(V, V);
        bool any = false;
        // only the inflow sector of each face receives the reflected flux
        for (const auto f : faces) {
          if (Sign(f, s) >= 0) continue;
          const int e1 = mesh.GetFaceInformation(f).element[0].index;
          AddBlock(K, e1, e1, mats.Face(f, 0, 0), nor(d));
          any = true;
        }
        if (!any) continue;
        const auto [az, pol] = Angular(s, d, &R_az, &R_pol);
        Add(az, pol, K, Identity(G));
      }
    }
  }

  // opacity weighted mass, one term per group since sigma_g(x) is not separable,
  // and the group independent time absorption
  for (int g=0; g<G; g++) {
    auto M = Zero(V, V);
    for (int e=0; e<mesh.GetNE(); e++) AddBlock(M, e, e, mats.Mass(g, e), 1.0);
    auto E = Zero(G, G);
    E({std::size_t(g), std::size_t(g)}) = 1.0;
    // M_g (x) e_g e_g^T, identity in angle
    Add(Identity(naz), Identity(npol), M, E);
  }
  // tau M_t, identity in angle and group
  if (time_dependent) {
    auto M = Zero(V, V);
    for (int e=0; e<mesh.GetNE(); e++) AddBlock(M, e, e, mats.TimeMass(e), time_absorption);
    Add(Identity(naz), Identity(npol), M, Identity(G));
  }
  return H;
}

// eta_HO = ||H x - b||_F / ||b||_F, evaluated without truncation of H x - b
/**
 * H: TT matrix of the transport operator (AssembleTransportTTM).
 * x: TT vector to test, b: TT right hand side, both with H's mode sizes.
 * Returns the relative Frobenius residual. The exact product H x has ranks
 * rank(H) * rank(x), plus rank(b) after the subtraction; nothing is rounded.
 */
inline double RelativeResidual(const GlobalTTM &H, const GlobalTT &x, const GlobalTT &b)
{
  auto r = H * x;
  r -= b;
  return boba::norm_frobenius(r) / boba::norm_frobenius(b);
}

/**
 * Element block Jacobi preconditioner of H as a TT matrix, P = D^{-1}, where D is
 * the element diagonal part of the transport operator: for element e, angle a and
 * group g the local matrix the sweep solves,
 *
 *   A_{e,a,g} = sum_d Omega_d(a) Grad(d, e) + sum_{outflow faces f} (Omega.n) Face(f)
 *               + Mass(g, e) [+ tau TimeMass(e)],
 *
 * i.e. H without the upwind inflow coupling between elements (and without the
 * reflected inflow terms). D is block diagonal in space and diagonal in angle and
 * group, so
 *
 *   P = sum_a [e_az e_az^T] (x) [e_pol e_pol^T] (x) (sum_g BlockDiag_e(A_{e,a,g}^{-1}) (x) e_g e_g^T),
 *
 * one TT matrix term per angle with ranks (1, 1, 1, G, 1): the space core holds the
 * inverse element blocks of every group, the group core selects the group. The
 * terms are summed and rounded one at a time with relative tolerance `tolerance`.
 * P applied to a vector solves every (element, angle, group) block independently,
 * the elementwise (no sweep) counterpart of the sweep; the preconditioned operator
 * P H = I - D^{-1} U has all eigenvalues 1 (D^{-1} U, the upwind coupling, is
 * nilpotent in the sweep order), so P removes the local (collision, time
 * absorption, streaming within an element) conditioning but not the directional
 * coupling between elements.
 *
 * Serial; the space core is a dense V x V matrix per group, so this is meant for
 * the moderate sizes of the AMEn comparison.
 *
 * fes, quad, grid, mats, sched: as for AssembleTransportTTM (serial, full_product).
 * time_dependent, time_absorption: add tau TimeMass(e) to every block.
 * tolerance: relative SVD tolerance of the rounding of P (absolute 0);
 *            tensor_sweep.cpp passes 1e-12.
 * Returns P. Cost: one dense inversion per (angle, element, group); every term
 * allocates a dense 1 x V x V x G space core.
 */
inline GlobalTTM AssembleElementJacobiTTM(mfem::ParFiniteElementSpace &fes, const AngularQuadrature &quad,
  const SectorGrid &grid, const DGLocalMatrices &mats, const SweepScheduler &sched,
  bool time_dependent, double time_absorption, double tolerance)
{
  MFEM_VERIFY(grid.full_product, "sectors do not tile a product grid");
  MFEM_VERIFY(fes.GetNRanks() == 1, "the global Jacobi TT matrix is serial");
  auto &mesh = *fes.GetMesh();
  const int dim = mesh.Dimension();
  const int G = mats.NumGroups();
  const auto sizes = GlobalSizes(grid, fes, G);
  const std::size_t naz = sizes[azimuth], npol = sizes[polar], V = sizes[dof];

  GlobalTTM P(sizes, sizes); // zero
  P.svd_tolerance_relative = tolerance;
  P.svd_tolerance_absolute = 0.0;
  mfem::DenseMatrix A;
  mfem::Vector nor;
  for (int a=0; a<quad.Size(); a++) {
    const auto &Omega = quad.GetOmega(a);
    // rank one in (azimuth, polar): the angle's grid point
    GlobalTTM term(sizes, sizes);
    term.cores[azimuth].resize({1, naz, naz, 1});
    term.cores[azimuth].fill_with_zeros();
    term.cores[azimuth]({0, std::size_t(grid.FullAzimuth(a)), std::size_t(grid.FullAzimuth(a)), 0}) = 1.0;
    term.cores[polar].resize({1, npol, npol, 1});
    term.cores[polar].fill_with_zeros();
    term.cores[polar]({0, std::size_t(grid.FullPolar(a)), std::size_t(grid.FullPolar(a)), 0}) = 1.0;
    // space core (1, V, V, G): block diagonal inverse element matrices of group g
    // in slice g; group core (G, G, G, 1): selects group g
    term.cores[dof].resize({1, V, V, std::size_t(G)});
    term.cores[dof].fill_with_zeros();
    term.cores[group].resize({std::size_t(G), std::size_t(G), std::size_t(G), 1});
    term.cores[group].fill_with_zeros();
    for (int g=0; g<G; g++) term.cores[group]({std::size_t(g), std::size_t(g), std::size_t(g), 0}) = 1.0;
    for (int e=0; e<mesh.GetNE(); e++) {
      // angle dependent part, as in TTSectorKernel::LocalSolve
      const std::size_t r0 = FirstDof(fes, e);
      mfem::DenseMatrix A0(mats.Grad(0, e).Height());
      A0 = 0.0;
      // A0 = sum_d Omega_d Grad(d, e) + outflow face blocks (side idx of each face)
      for (int d=0; d<dim; d++) A0.Add(Omega(d), mats.Grad(d, e));
      for (const auto f : sched.ElementFaces(e)) {
        const auto idx = sched.ElementSide(e, f);
        sched.OutwardNormal(f, idx, nor);
        const double dot = Omega * nor;
        if (dot > 0) A0.Add(dot, mats.Face(f, idx, idx));
      }
      if (time_dependent) A0.Add(time_absorption, mats.TimeMass(e));
      // per group: add the opacity weighted mass, invert in place and store the
      // inverse as the diagonal block of element e in group slice g of the space core
      for (int g=0; g<G; g++) {
        A = A0;
        A.Add(1.0, mats.Mass(g, e));
        A.Invert();
        for (int i=0; i<A.Height(); i++) {
          for (int j=0; j<A.Width(); j++)
            term.cores[dof]({0, r0 + i, r0 + j, std::size_t(g)}) = A(i, j);
        }
      }
    }
    // accumulate the rank (1, 1, 1, G, 1) term and round to keep P's ranks small
    P += term;
    P.round();
  }
  return P;
}

} // namespace tensor_sweep
