#pragma once

/**
 * Angular moments and SMM closures of the tensor sweep solution, contracted
 * directly from the element tensors of TTSectorKernel, so psi is never expanded.
 *
 * All quantities are angular sums sum_a f(Omega_a) w_a psi(g, a, j) for an
 * element tensor U(iaz, ipol, j, g) of one sector. With the left vectors
 * L_a = C0(:, iaz_a, :) C1(:, ipol_a, :) (size r2), the angular sum is the left
 * vector l = sum_a f(Omega_a) w_a L_a contracted with the dof and group cores.
 * Cost per element and sector O(N_a r1 r2 + N_p r2 r3 G) per weight function f.
 *
 * The kernel solves for psi_g / s_g (see tensor_green.cpp), so every function
 * takes the group weights s_g: true psi_g = s_g * tensor group g.
 *
 * Core layout (BoBa, column major): core k of an element tensor has shape
 * (r_k, n_k, r_{k+1}) with r_0 = r_4 = 1, addressed as core({left, i, right}).
 * The mode order is [azimuth, polar, dof, group] (enum Mode in
 * tt_sector_kernel.hpp), so the ranks are named r1 (azimuth-polar), r2
 * (polar-dof) and r3 (dof-group) below. In the callers (tensor_green.cpp) the
 * weight vector `scale` is tt_true_scale: s_g for groups with a nonzero right
 * hand side and 0 otherwise, so groups with scale(g) = 0 contribute nothing.
 */

#include "tt_sector_kernel.hpp"
#include "smm_source.hpp"
#include "smm_integrators.hpp"
#include "moment_integrators.hpp"
#include "lumping.hpp"

namespace tensor_sweep
{

// l = sum over the angles a of sector s of f(a) w_a L_a, with f(a) = 0 to skip a
/**
 * Weighted angular left vector of one element/sector tensor.
 *
 *   l(b) = sum_{ipol, iaz} f(a) w_a sum_k C0(0, iaz, k) C1(k, ipol, b),
 *   a = grid.Angle(s, iaz, ipol),
 *
 * i.e. the azimuthal and polar cores contracted against the angular weight
 * function f times the quadrature weight w_a.
 *
 * tt:   element tensor U_K^s of sector s (modes azimuth, polar, dof, group).
 * grid: sector grid; maps the local position (iaz, ipol) of sector s to the
 *       quadrature index a.
 * quad: angular quadrature, provides the weights w_a (and Omega_a inside f).
 * s:    sector index of tt.
 * f:    callable int a -> double, the angular weight f(Omega_a); angles with
 *       f(a) w_a == 0 are skipped (used e.g. for outgoing-only half ranges).
 * l:    output, resized to r2 = C1.sizes(2) and overwritten.
 *
 * Cost O(N_a^s r1 r2). No allocation beyond resizing l. Assumes the leading
 * rank of the azimuthal core is 1.
 */
template <typename F>
void WeightedLeft(const ElementTT &tt, const SectorGrid &grid, const AngularQuadrature &quad, int s,
  F &&f, std::vector<double> &l)
{
  const auto &c0 = tt.cores[azimuth];
  const auto &c1 = tt.cores[polar];
  const std::size_t r1 = c0.sizes(2), r2 = c1.sizes(2);
  l.assign(r2, 0.0);
  // loop over the sector's (polar, azimuth) grid; every grid point is one ordinate
  for (int ipol=0; ipol<grid.n_pol[s]; ipol++) {
    for (int iaz=0; iaz<grid.n_az[s]; iaz++) {
      const int a = grid.Angle(s, iaz, ipol);
      // combined weight f(Omega_a) w_a; zero weights (masked angles) cost nothing
      const double fw = f(a) * quad.GetWeight(a);
      if (fw == 0.0) continue;
      // L_a(b) = sum_k C0(0, iaz, k) C1(k, ipol, b): the rank-r1 index k is summed,
      // then fw * L_a is accumulated into l
      for (std::size_t b=0; b<r2; b++) {
        double v = 0.0;
        for (std::size_t k=0; k<r1; k++) v += c0({0, std::size_t(iaz), k}) * c1({k, std::size_t(ipol), b});
        l[b] += fw * v;
      }
    }
  }
}

// t(j, c) = sum_b l(b) C2(b, j, c), stored as t[j*r3 + c]
/**
 * Contracts a left vector with the dof core of an element tensor.
 *
 * tt: element tensor; only its dof core C2 (shape r2 x N_p x r3) is used.
 * l:  left vector of size r2, usually from WeightedLeft.
 * t:  output, resized to N_p * r3 and overwritten, row major in (j, c):
 *     t[j*r3 + c] = sum_b l(b) C2(b, j, c).
 *
 * The group core is not applied, so t(j, :) still has to be contracted with
 * C3(:, g, 0) to get the angular sum of group g at dof j. Cost O(N_p r2 r3).
 */
inline void ContractDof(const ElementTT &tt, const std::vector<double> &l, std::vector<double> &t)
{
  const auto &c2 = tt.cores[dof];
  const std::size_t r2 = c2.sizes(0), n = c2.sizes(1), r3 = c2.sizes(2);
  t.assign(n*r3, 0.0);
  // sum over the rank index b between the polar and dof cores
  for (std::size_t j=0; j<n; j++)
    for (std::size_t c=0; c<r3; c++)
      for (std::size_t b=0; b<r2; b++) t[j*r3 + c] += l[b] * c2({b, j, c});
}

// gray dof values out(j) = sum_g s_g [l C2(:, j, :) C3(:, g, 0)]
/**
 * Gray (group summed, true units) dof values of a weighted angular sum.
 *
 * tt:    element tensor (stored in scaled units psi_g / s_g).
 * scale: group weights s_g, size G; multiplies each scaled group back to
 *        true units before summing over groups.
 * l:     weighted left vector of size r2 (WeightedLeft with the desired f).
 * out:   output, resized to N_p and overwritten:
 *        out(j) = sum_g s_g sum_a f(a) w_a psi~(a, j, g), the element-local dof
 *        values (in the element's own dof order) of the gray moment.
 *
 * The group sum is applied first to the group core (right(c) = sum_g s_g
 * C3(c, g, 0)), so the cost is O(r3 G + N_p r2 r3). Uses thread_local scratch
 * vectors, so it is safe to call from several OpenMP threads.
 */
inline void GrayValues(const ElementTT &tt, const mfem::Vector &scale, const std::vector<double> &l,
  mfem::Vector &out)
{
  const auto &c3 = tt.cores[group];
  const std::size_t r3 = c3.sizes(0), G = c3.sizes(1);
  thread_local std::vector<double> t, right;
  // right(c) = sum_g s_g C3(c, g, 0): the scaled group sum folded into the last core
  right.assign(r3, 0.0);
  for (std::size_t c=0; c<r3; c++)
    for (std::size_t g=0; g<G; g++) right[c] += scale(g) * c3({c, g, 0});
  // t(j, c) = l^T C2(:, j, c)
  ContractDof(tt, l, t);
  const std::size_t n = t.size() / r3;
  out.SetSize(n);
  // out(j) = sum_c t(j, c) right(c), the rank index r3 is summed
  for (std::size_t j=0; j<n; j++) {
    double v = 0.0;
    for (std::size_t c=0; c<r3; c++) v += t[j*r3 + c] * right[c];
    out(j) = v;
  }
}

// squared l2 norm of each true group of the tensor, added to norms2(g)
/**
 * Adds the squared Euclidean norm of every group slice of one element tensor,
 *
 *   norms2(g) += s_g^2 sum_{iaz, ipol, j} U(iaz, ipol, j, g)^2,
 *
 * computed from the cores without expanding U: the Gram matrices of the
 * leading cores are propagated left to right (A over azimuth, B over polar,
 * C over dof) and finally contracted with the group core column g twice.
 * This is the unweighted coefficient norm (no quadrature or mass weights).
 *
 * tt:     element tensor in scaled units.
 * scale:  group weights s_g, size G.
 * norms2: in/out accumulator of size G (not resized or zeroed here).
 *
 * Cost O(N_az r1^2 + N_pol r1^2 r2^2 + N_p r2^2 r3^2 + G r3^2); allocates the
 * three Gram matrices. Assumes the leading rank of the azimuthal core is 1.
 */
inline void AddGroupNorms2(const ElementTT &tt, const mfem::Vector &scale, mfem::Vector &norms2)
{
  const auto &c0 = tt.cores[azimuth];
  const auto &c1 = tt.cores[polar];
  const auto &c2 = tt.cores[dof];
  const auto &c3 = tt.cores[group];
  const std::size_t n0 = c0.sizes(1), r1 = c0.sizes(2), n1 = c1.sizes(1), r2 = c1.sizes(2);
  const std::size_t n2 = c2.sizes(1), r3 = c2.sizes(2), G = c3.sizes(1);
  // Gram matrices of the contracted leading cores
  std::vector<double> A(r1*r1, 0.0), B(r2*r2, 0.0), C(r3*r3, 0.0);
  // A(a, b) = sum_iaz C0(0, iaz, a) C0(0, iaz, b)
  for (std::size_t i=0; i<n0; i++)
    for (std::size_t a=0; a<r1; a++)
      for (std::size_t b=0; b<r1; b++) A[a*r1 + b] += c0({0, i, a}) * c0({0, i, b});
  // B(p, q) = sum_ipol sum_{a,b} A(a, b) C1(a, ipol, p) C1(b, ipol, q); zero
  // entries of A are skipped
  for (std::size_t i=0; i<n1; i++)
    for (std::size_t a=0; a<r1; a++)
      for (std::size_t b=0; b<r1; b++) {
        if (A[a*r1 + b] == 0.0) continue;
        for (std::size_t p=0; p<r2; p++)
          for (std::size_t q=0; q<r2; q++) B[p*r2 + q] += A[a*r1 + b] * c1({a, i, p}) * c1({b, i, q});
      }
  // C(p, q) = sum_j sum_{a,b} B(a, b) C2(a, j, p) C2(b, j, q): the same step over the dof mode
  for (std::size_t i=0; i<n2; i++)
    for (std::size_t a=0; a<r2; a++)
      for (std::size_t b=0; b<r2; b++) {
        if (B[a*r2 + b] == 0.0) continue;
        for (std::size_t p=0; p<r3; p++)
          for (std::size_t q=0; q<r3; q++) C[p*r3 + q] += B[a*r2 + b] * c2({a, i, p}) * c2({b, i, q});
      }
  // group g is not summed: ||U(:, :, :, g)||^2 = C3(:, g, 0)^T C C3(:, g, 0),
  // multiplied by s_g^2 to convert to true units
  for (std::size_t g=0; g<G; g++) {
    double v = 0.0;
    for (std::size_t p=0; p<r3; p++)
      for (std::size_t q=0; q<r3; q++) v += C[p*r3 + q] * c3({p, g, 0}) * c3({q, g, 0});
    norms2(g) += scale(g) * scale(g) * v;
  }
}

// global l2 norms of the true groups, as the GroupNorms of the expanded solution
/**
 * Global Euclidean norm of every true group of the tensor solution,
 *
 *   norms(g) = s_g sqrt( sum_{ranks} sum_{K, s} ||U_K^s(:, :, :, g)||^2 ),
 *
 * equal to the GroupNorms lambda of tensor_green.cpp applied to the expanded
 * dense psi (used there for the tt_contract path and as a norms check).
 *
 * kernel: tensor sweep kernel holding the element tensors kernel.Tensor(e, s).
 * NE:     number of local elements.
 * S:      number of sectors (grid.sets.size()).
 * scale:  group weights s_g, size G.
 * norms:  output, resized to G and overwritten.
 *
 * Side effects: OpenMP parallel region over elements; MPI_Allreduce over
 * MPI_COMM_WORLD (collective: every rank must call it).
 */
inline void GroupNorms(const TTSectorKernel &kernel, int NE, int S, const mfem::Vector &scale, mfem::Vector &norms)
{
  norms.SetSize(scale.Size());
  norms = 0.0;
  // the element tensors are independent: one partial sum per thread, reduced after
  // the loop (the contraction was serial before, using one thread of each rank)
  #pragma omp parallel
  {
    mfem::Vector part(scale.Size());
    part = 0.0;
    #pragma omp for schedule(dynamic, 16) nowait
    for (int e=0; e<NE; e++)
      for (int s=0; s<S; s++) AddGroupNorms2(kernel.Tensor(e, s), scale, part);
    #pragma omp critical
    norms += part;
  }
  // sum the squared norms over ranks, then take the square root per group
  MPI_Allreduce(MPI_IN_PLACE, norms.GetData(), norms.Size(), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  for (int g=0; g<norms.Size(); g++) norms(g) = std::sqrt(norms(g));
}

// multigroup moments [E_g, F_g] in allium's MomentVectorLayout (as DiscreteToMoment)
/**
 * Multigroup zeroth and first angular moments of the tensor solution,
 *
 *   moments(g, 0, i) = s_g sum_a w_a psi~(a, i, g)              (scalar flux)
 *   moments(g, m, i) = s_g sum_a w_a Omega_a(m-1) psi~(a, i, g)  (m = 1..dim)
 *
 * summed over all sectors, the same result as allium's DiscreteToMoment of
 * the expanded solution.
 *
 * kernel: tensor sweep kernel (element tensors in scaled units).
 * grid:   sector grid of the kernel.
 * quad:   angular quadrature (weights, directions, dimension).
 * fes:    scalar L2 space; element e's tensor dof j maps to global dof
 *         fes.GetElementDofs(e)[j].
 * scale:  group weights s_g, size G; groups with scale(g) == 0 are skipped.
 * ext:    MomentVectorExtents, expected (G, dim+1, fes.GetVSize()).
 * moments: output, resized to TotalExtent(ext) and overwritten.
 *
 * Purely local (no MPI). Cost per element and sector (dim+1) times one
 * WeightedLeft + ContractDof + O(G N_p r3). Assumes the tensor dof mode size
 * equals the number of element dofs.
 */
inline void MultigroupMoments(const TTSectorKernel &kernel, const SectorGrid &grid, const AngularQuadrature &quad,
  const mfem::FiniteElementSpace &fes, const mfem::Vector &scale, const MomentVectorExtents &ext, mfem::Vector &moments)
{
  const int dim = quad.Dimension(), S = grid.sets.size(), G = scale.Size();
  moments.SetSize(TotalExtent(ext));
  moments = 0.0;
  MomentVectorView view(moments.GetData(), ext);
  mfem::Array<int> dofs;
  std::vector<double> l, t;
  for (int e=0; e<fes.GetNE(); e++) {
    fes.GetElementDofs(e, dofs);
    // every sector contributes its angles to the element's moments
    for (int s=0; s<S; s++) {
      const auto &tt = kernel.Tensor(e, s);
      const auto &c3 = tt.cores[group];
      const std::size_t r3 = c3.sizes(0);
      // moment m: weight 1 (m = 0) or the direction component Omega_{m-1} (m >= 1)
      for (int m=0; m<=dim; m++) {
        WeightedLeft(tt, grid, quad, s, [&](int a) { return m == 0 ? 1.0 : quad.GetOmega(a)(m-1); }, l);
        ContractDof(tt, l, t);
        // the groups stay separate: contract t(j, :) with group core column g
        // and scale back to true units
        for (int g=0; g<G; g++) {
          if (scale(g) == 0.0) continue;
          for (int j=0; j<dofs.Size(); j++) {
            double v = 0.0;
            for (std::size_t c=0; c<r3; c++) v += t[j*r3 + c] * c3({c, std::size_t(g), 0});
            view(g, m, dofs[j]) += scale(g) * v;
          }
        }
      }
    }
  }
}

/**
 * Consistent SMM source (ConsistentLDGSMMOperator or ConsistentP1SMMOperator)
 * evaluated from the element tensors instead of the gray angular flux.
 *
 * The second moment tensor and the outgoing face closures are angular sums of
 * the gray flux, contracted per element and sector; the moment matrices act
 * on the gray moments [phi, J], which are the group sums of the contracted
 * multigroup moments. Mult(psi) of the base class is not used.
 *
 * Members inherited from ConsistentSMMOperatorBase and used here: fes, vfes,
 * quad, alpha, lumping, bc_map, the source moments Q0/Q1 (computed by the base
 * constructor from source_vec_gray, Q1 already multiplied by 3), the trace
 * spaces trace_fes/trace_vfes, the closure grid functions beta/tensor and the
 * Marshak/reflective boundary attribute markers.
 */
class TTConsistentSMMSource : public ConsistentSMMOperatorBase
{
  using HypreParMatrixPtr = std::unique_ptr<mfem::HypreParMatrix>;
  // true: LDG moment discretization, false: P1
  bool ldg;
  // fixed LDG trace direction (random vector of size dim, seed 12345)
  mfem::Vector ldg_beta;
  HypreParMatrixPtr D, Ma, DT;      // LDG
  HypreParMatrixPtr F11, F21, F22;  // P1, with D
  // local element -> face table (transpose of the face -> all elements table)
  std::unique_ptr<const mfem::Table> element_to_face;
  // face index -> boundary element index, for boundary faces
  std::unordered_map<int, int> face_to_bdr_el;

public:
  // ldg = true for the LDG moment discretization, false for P1. The LDG trace
  // direction is BlockLDGDiscretization's (Randomize(12345), private there).
  /**
   * Assembles the moment matrices of the consistent SMM operator.
   *
   * fes, vfes:       scalar and vector (dim components) L2 spaces of phi and J.
   * quad:            angular quadrature.
   * psi_ext_gray:    extents of a gray (G = 1) psi vector, passed to the base.
   * bc_map:          boundary attribute -> condition; Marshak (INFLOW) and
   *                  REFLECTIVE attributes select the boundary integrators.
   * source_vec_gray: gray angular source, its moments become Q0 and Q1.
   * alpha:           penalty / Marshak parameter of the moment discretization.
   * lumping:         lumping flags (IsGradientLumped, IsFaceLumped).
   * ldg:             LDG (D, Ma, DT) or P1 (F11, F21, F22, D) matrices.
   *
   * Side effects: ParallelAssemble of every form (MPI collective over the
   * mesh communicator); builds the element -> face table and the boundary
   * face map used by FaceClosures.
   */
  TTConsistentSMMSource(mfem::ParFiniteElementSpace &fes, mfem::ParFiniteElementSpace &vfes,
    const AngularQuadrature &quad, const TransportVectorExtents &psi_ext_gray, const BoundaryConditionMap &bc_map,
    const mfem::Vector &source_vec_gray, double alpha, int lumping, bool ldg)
    : ConsistentSMMOperatorBase(fes, vfes, quad, psi_ext_gray, bc_map, source_vec_gray, alpha, lumping), ldg(ldg)
  {
    auto &mesh = *fes.GetParMesh();
    const bool lump_grad = IsGradientLumped(lumping), lump_face = IsFaceLumped(lumping);
    // wraps a face integrator in QuadratureLumpedIntegrator when faces are lumped
    // (ownership of bfi passes to the wrapper or to the form)
    auto lumped = [&](mfem::BilinearFormIntegrator *bfi) -> mfem::BilinearFormIntegrator * {
      return lump_face ? new QuadratureLumpedIntegrator(bfi) : bfi;
    };
    // assemble + finalize a (mixed) bilinear form and return the parallel matrix
    auto assemble = [](auto &form) {
      form.Assemble();
      form.Finalize();
      return HypreParMatrixPtr(form.ParallelAssemble());
    };
    mfem::ConstantCoefficient neg_one(-1.0);
    if (ldg) {
      // as ConsistentLDGSMMOperator
      ldg_beta.SetSize(mesh.Dimension());
      ldg_beta.Randomize(12345);
      mfem::ConstantCoefficient alpha_c(alpha);
      // Ma (fes x fes): interior penalty alpha/2 plus Marshak boundary mass alpha
      mfem::ParBilinearForm Maform(&fes);
      Maform.AddInteriorFaceIntegrator(lumped(new PenaltyIntegrator(alpha/2, false)));
      Maform.AddBdrFaceIntegrator(lumped(new mfem::BoundaryMassIntegrator(alpha_c)), marshak_bdr_attrs);
      Ma = assemble(Maform);
      // D (vfes -> fes): LDG trace term with direction ldg_beta
      mfem::ParMixedBilinearForm Dform(&vfes, &fes);
      Dform.AddInteriorFaceIntegrator(lumped(new LDGTraceIntegrator(&ldg_beta)));
      D = assemble(Dform);
      // DT (fes -> vfes): -gradient plus the transposed LDG trace term
      mfem::ParMixedBilinearForm Gform(&fes, &vfes);
      mfem::BilinearFormIntegrator *bfi = new mfem::GradientIntegrator(neg_one);
      if (lump_grad) bfi = new QuadratureLumpedIntegrator(bfi);
      Gform.AddDomainIntegrator(bfi);
      Gform.AddInteriorFaceIntegrator(lumped(new mfem::TransposeIntegrator(new LDGTraceIntegrator(&ldg_beta))));
      DT = assemble(Gform);
    } else {
      // as ConsistentP1SMMOperator
      // F11 (vfes x vfes): vector jump-jump terms, 1/(2 alpha) inside and on Marshak
      // faces, 1/alpha on reflective faces
      mfem::ParBilinearForm F11form(&vfes);
      F11form.AddInteriorFaceIntegrator(lumped(new DGVectorJumpJumpIntegrator(1.0/2/alpha)));
      F11form.AddBdrFaceIntegrator(lumped(new DGVectorJumpJumpIntegrator(1.0/2/alpha)), marshak_bdr_attrs);
      F11form.AddBdrFaceIntegrator(lumped(new DGVectorJumpJumpIntegrator(1.0/alpha)), reflect_bdr_attrs);
      F11 = assemble(F11form);
      // D (vfes -> fes): transposed -gradient plus jump-average face terms
      // (weight 0.5 on Marshak boundaries); applied transposed in Assemble
      mfem::ParMixedBilinearForm Dform(&vfes, &fes);
      mfem::BilinearFormIntegrator *bfi = new mfem::TransposeIntegrator(new mfem::GradientIntegrator(neg_one));
      if (lump_grad) bfi = new QuadratureLumpedIntegrator(bfi);
      Dform.AddDomainIntegrator(bfi);
      Dform.AddInteriorFaceIntegrator(lumped(new DGJumpAverageIntegrator));
      Dform.AddBdrFaceIntegrator(lumped(new DGJumpAverageIntegrator(0.5)), marshak_bdr_attrs);
      D = assemble(Dform);
      // F21 (vfes -> fes): the jump-average face terms alone
      mfem::ParMixedBilinearForm F21form(&vfes, &fes);
      F21form.AddInteriorFaceIntegrator(lumped(new DGJumpAverageIntegrator));
      F21form.AddBdrFaceIntegrator(lumped(new DGJumpAverageIntegrator(0.5)), marshak_bdr_attrs);
      F21 = assemble(F21form);
      // F22 (fes x fes): interior penalty alpha/2 plus Marshak boundary mass alpha/2
      mfem::ConstantCoefficient alpha_c(alpha/2);
      mfem::ParBilinearForm F22form(&fes);
      F22form.AddInteriorFaceIntegrator(lumped(new PenaltyIntegrator(alpha/2, false)));
      F22form.AddBdrFaceIntegrator(lumped(new mfem::BoundaryMassIntegrator(alpha_c)), marshak_bdr_attrs);
      F22 = assemble(F22form);
    }
    // element -> face connectivity and boundary face lookup, as in
    // MomentFaceClosuresOperator (used by FaceClosures)
    auto face_to_element = std::unique_ptr<const mfem::Table>(mesh.GetFaceToAllElementTable());
    element_to_face = std::unique_ptr<const mfem::Table>(mfem::Transpose(*face_to_element));
    for (int i=0; i<mesh.GetNBE(); i++) face_to_bdr_el[mesh.GetBdrElementFaceIndex(i)] = i;
  }

  // source = SMM source of the tensor solution, gray_moments = [phi, J] of the
  // same solution (group sum of MultigroupMoments)
  /**
   * Evaluates the consistent SMM source from the element tensors.
   *
   * kernel:       tensor sweep kernel with the current element tensors.
   * grid:         sector grid of the kernel.
   * scale:        group weights s_g, size G (true psi_g = s_g * tensor group g).
   * gray_moments: [phi (fes.GetVSize()), J (vfes.GetVSize())], gray moments of
   *               the same solution; read only (const_cast only to wrap it).
   * source:       output of size vfes.GetVSize() + fes.GetVSize()), ordered
   *               [J part, phi part] (the reverse of gray_moments); it must be
   *               allocated by the caller, the linear forms write into it.
   *
   * The result is
   *   source_phi = f(beta) + Q0 + (moment matrices acting on [phi, J]),
   *   source_J   = 3 (weak div P + face term(tensor)) + Q1 + (...),
   * with P the gray second moment tensor and beta/tensor the outgoing face
   * closures, matching ConsistentLDG/P1SMMOperator::Mult on the expanded psi.
   *
   * Side effects: overwrites the base members beta and tensor (FaceClosures);
   * ExchangeFaceNbrData and HypreParMatrix products are MPI collectives;
   * allocates dim*dim temporary grid functions, freed before return.
   */
  void Assemble(const TTSectorKernel &kernel, const SectorGrid &grid, const mfem::Vector &scale,
    const mfem::Vector &gray_moments, mfem::Vector &source) const
  {
    auto &mesh = *fes.GetParMesh();
    const int dim = mesh.Dimension(), S = grid.sets.size();
    std::vector<double> l;
    mfem::Vector vals;
    mfem::Array<int> dofs;

    // second moment tensor P_de = sum_a w_a Omega_d Omega_e psi_gray, as SecondMomentTensorCoefficient
    // one scalar grid function per component, stored at gfs[d + k*dim]
    mfem::Array<mfem::ParGridFunction *> gfs(dim*dim);
    for (auto &gf : gfs) { gf = new mfem::ParGridFunction(&fes); *gf = 0.0; }
    for (int e=0; e<fes.GetNE(); e++) {
      fes.GetElementDofs(e, dofs);
      for (int s=0; s<S; s++) {
        const auto &tt = kernel.Tensor(e, s);
        // P is symmetric: contract only k >= d and mirror the off-diagonal entries
        for (int d=0; d<dim; d++) {
          for (int k=d; k<dim; k++) {
            // weight Omega_d Omega_k, then group sum with s_g -> gray dof values
            WeightedLeft(tt, grid, quad, s, [&](int a) { return quad.GetOmega(a)(d) * quad.GetOmega(a)(k); }, l);
            GrayValues(tt, scale, l, vals);
            // accumulate the sector's contribution into the element's dofs
            for (int j=0; j<dofs.Size(); j++) {
              (*gfs[d + k*dim])(dofs[j]) += vals(j);
              if (k != d) (*gfs[k + d*dim])(dofs[j]) += vals(j);
            }
          }
        }
      }
    }
    // wrap the components as a matrix coefficient; face neighbor data is needed
    // by the face integrators on shared faces (the coefficients are owned by P,
    // the grid functions are deleted below)
    mfem::MatrixArrayCoefficient P(dim);
    for (int i=0; i<dim; i++) {
      for (int j=0; j<dim; j++) {
        gfs[i*dim + j]->ExchangeFaceNbrData();
        P.Set(i, j, new mfem::GridFunctionCoefficient(gfs[i*dim + j]), true);
      }
    }

    // outgoing face closures into the base members beta (Jout) and tensor (Pout)
    FaceClosures(kernel, grid, scale);
    beta.ExchangeFaceNbrData();
    tensor.ExchangeFaceNbrData();

    // linear forms as ConsistentSMMOperatorBase::Mult
    const bool lump_grad = IsGradientLumped(lumping), lump_face = IsFaceLumped(lumping);
    // wraps a linear form integrator in the lumped version when faces are lumped
    auto lumped = [&](mfem::LinearFormIntegrator *lfi) -> mfem::LinearFormIntegrator * {
      return lump_face ? new QuadratureLumpedLFIntegrator(lfi) : lfi;
    };
    // zeroth moment equation (phi part of source, after the J part): face terms of beta
    mfem::ParLinearForm fform(&fes, source.GetData() + vfes.GetVSize());
    fform.AddInteriorFaceIntegrator(lumped(new CSMMZerothMomentFaceLFIntegrator(beta)));
    fform.AddBdrFaceIntegrator(lumped(new CSMMZerothMomentFaceLFIntegrator(beta)), marshak_bdr_attrs);
    fform.Assemble();
    // first moment equation (J part, front of source): weak divergence of P plus
    // face terms of the closure tensor, all scaled by 3
    mfem::ParLinearForm gform(&vfes, source.GetData());
    mfem::LinearFormIntegrator *lfi = new WeakTensorDivergenceLFIntegrator(P);
    if (lump_grad) lfi = new QuadratureLumpedLFIntegrator(lfi);
    gform.AddDomainIntegrator(lfi);
    gform.AddInteriorFaceIntegrator(lumped(new CSMMFirstMomentFaceLFIntegrator(tensor)));
    gform.AddBdrFaceIntegrator(lumped(new CSMMFirstMomentFaceLFIntegrator(tensor)));
    gform.Assemble();
    gform *= 3.0;
    // add the moments of the external source (Q1 already includes the factor 3)
    fform += Q0;
    gform += Q1;
    for (auto *gf : gfs) delete gf;

    // moment matrix terms acting on the gray moments, as the derived classes' Mult;
    // phi and J are non-owning views into gray_moments, source_J / source_phi into source
    const mfem::Vector phi(const_cast<double *>(gray_moments.GetData()), fes.GetVSize());
    const mfem::Vector J(const_cast<double *>(gray_moments.GetData()) + fes.GetVSize(), vfes.GetVSize());
    mfem::Vector source_J(source, 0, vfes.GetVSize());
    mfem::Vector source_phi(source, vfes.GetVSize(), fes.GetVSize());
    if (ldg) {
      // source_phi += D J + Ma phi, source_J -= DT phi
      D->Mult(1.0, J, 1.0, source_phi);
      DT->Mult(-1.0, phi, 1.0, source_J);
      Ma->Mult(1.0, phi, 1.0, source_phi);
    } else {
      // source_J += F11 J - D^T phi, source_phi += F21 J + F22 phi
      F11->Mult(1.0, J, 1.0, source_J);
      F21->Mult(1.0, J, 1.0, source_phi);
      D->MultTranspose(-1.0, phi, 1.0, source_J);
      F22->Mult(1.0, phi, 1.0, source_phi);
    }
  }

private:
  // outgoing face closures into beta and tensor, as MomentFaceClosuresOperator::Mult:
  // at the trace nodes of each element face, Jout = sum_{Omega.n>0} w (Omega.n) psi,
  // Pout = sum_{Omega.n>0} w Omega (Omega.n) psi, or 2 n sum_{Omega.n>0} w (Omega.n)^2 psi
  // on reflective faces
  /**
   * Fills the base members beta (trace_fes, Jout per face node) and tensor
   * (trace_vfes, Pout per face node and component) from the element tensors.
   *
   * kernel: tensor sweep kernel with the current element tensors.
   * grid:   sector grid of the kernel.
   * scale:  group weights s_g; the closures are of the gray (group summed,
   *         true units) flux.
   *
   * n is the unit normal out of element e (evaluated at the face center), so
   * "outgoing" is relative to e; every face of every local element is visited,
   * and each element writes its own trace dofs. Instead of evaluating psi at
   * each trace node and summing over angles, the angular sums are first
   * contracted to gray element dof values (one WeightedLeft + GrayValues per
   * sector and weight) and then evaluated with the element shape functions,
   * which is equivalent because the trace evaluation is linear in psi.
   *
   * Side effects: overwrites the trace dofs of beta and tensor (mutable base
   * members); no MPI (the caller exchanges face neighbor data).
   */
  void FaceClosures(const TTSectorKernel &kernel, const SectorGrid &grid, const mfem::Vector &scale) const
  {
    auto &mesh = *fes.GetParMesh();
    const int dim = mesh.Dimension(), S = grid.sets.size();
    mfem::Vector nor(dim), shape, vals;
    std::vector<double> l;
    std::vector<mfem::Vector> gJ(S), g2(S), gP(S*dim); // gray dof values per sector
    mfem::Array<int> beta_dof, tensor_dof;
    for (int e=0; e<fes.GetNE(); e++) {
      const auto &psi_el = *fes.GetFE(e);
      shape.SetSize(psi_el.GetDof());
      trace_fes->GetElementDofs(e, beta_dof);
      trace_vfes->GetElementVDofs(e, tensor_dof);
      const auto *faces = element_to_face->GetRow(e);
      for (int f=0; f<element_to_face->RowSize(e); f++) {
        bool reflect = false;
        const auto face = faces[f];
        const auto &info = mesh.GetFaceInformation(face);
        mfem::FaceElementTransformations *trans;
        // same transformation choice as MomentFaceClosuresOperator::Mult
        // (there too a shared face falls through to the else branch below, so
        // its trans is the one of GetFaceElementTransformations)
        if (info.IsShared()) trans = mesh.GetSharedFaceTransformationsByLocalIndex(face, true);
        if (info.IsBoundary()) {
          trans = mesh.GetBdrFaceTransformations(face_to_bdr_el.at(face));
          reflect = bc_map.at(trans->Attribute) == BoundaryCondition::REFLECTIVE;
        } else {
          trans = mesh.GetFaceElementTransformations(face);
        }
        // keep_order: e is element 1 of the face transformation; otherwise the
        // normal is flipped and element 2's local face id / int points are used
        const bool keep_order = e == trans->Elem1No;
        const auto local_face_id = info.element[keep_order ? 0 : 1].local_face_id;
        const auto &tr_el = *trace_fes->GetTraceElement(e, mesh.GetFaceGeometry(face));
        const auto &ir = tr_el.GetNodes();
        // unit normal out of e at the face center (in 1D: -1 or +1 from the
        // reference coordinate of the face point in element 1)
        const auto center = mfem::Geometries.GetCenter(trans->GetGeometryType());
        trans->SetAllIntPoints(&center);
        if (dim == 1) nor(0) = 2*trans->GetElement1IntPoint().x - 1.0;
        else mfem::CalcOrtho(trans->Jacobian(), nor);
        nor.Set((keep_order ? 1.0 : -1.0)/nor.Norml2(), nor);

        // per sector, the gray element dof values of the outgoing angular sums:
        // gJ = sum w (Omega.n)_+ psi, and either g2 = sum w (Omega.n)_+^2 psi
        // (reflective) or gP_d = sum w Omega_d (Omega.n)_+ psi
        for (int s=0; s<S; s++) {
          const auto &tt = kernel.Tensor(e, s);
          // (Omega.n)_+ : only outgoing directions contribute
          auto out_dot = [&](int a) { const double dot = quad.GetOmega(a)*nor; return dot > 0 ? dot : 0.0; };
          WeightedLeft(tt, grid, quad, s, out_dot, l);
          GrayValues(tt, scale, l, gJ[s]);
          if (reflect) {
            WeightedLeft(tt, grid, quad, s, [&](int a) { return out_dot(a)*out_dot(a); }, l);
            GrayValues(tt, scale, l, g2[s]);
          } else {
            for (int d=0; d<dim; d++) {
              WeightedLeft(tt, grid, quad, s, [&](int a) { return quad.GetOmega(a)(d) * out_dot(a); }, l);
              GrayValues(tt, scale, l, gP[s*dim + d]);
            }
          }
        }

        // evaluate at every trace node n of the face: shape functions of e at the
        // node, dotted with the dof values, summed over sectors
        mfem::IntegrationPoint eip;
        for (int n=0; n<ir.GetNPoints(); n++) {
          trans->SetAllIntPoints(&ir.IntPoint(n));
          eip = keep_order ? trans->GetElement1IntPoint() : trans->GetElement2IntPoint();
          psi_el.CalcShape(eip, shape);
          double Jout = 0.0, dot2 = 0.0;
          mfem::Vector Pout(dim);
          Pout = 0.0;
          for (int s=0; s<S; s++) {
            Jout += shape * gJ[s];
            if (reflect) dot2 += shape * g2[s];
            else for (int d=0; d<dim; d++) Pout(d) += shape * gP[s*dim + d];
          }
          // write into e's trace dofs of this face (node n of face local_face_id);
          // within a face block of tensor_dof, component d starts at d*tr_el.GetDof()
          beta(beta_dof[local_face_id*tr_el.GetDof() + n]) = Jout;
          for (int d=0; d<dim; d++) {
            tensor(tensor_dof[local_face_id*tr_el.GetDof()*dim + n + d*tr_el.GetDof()])
              = reflect ? 2.0*dot2*nor(d) : Pout(d);
          }
        }
      }
    }
  }
};

} // namespace tensor_sweep
