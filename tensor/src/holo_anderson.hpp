#pragma once
/**
 * @file holo_anderson.hpp
 * @brief Anderson acceleration (AA) of the HOLO outer iteration of tensor_green.
 *
 * The HOLO outer iteration of tensor_green is a fixed point T = G(T) in the
 * material temperature: the sweep reads only the emission computed from T (plus
 * the time and fixed sources), the HO moments give the SMM closure, and the LO
 * solve returns a new T. Plain HOLO is the Picard iteration T_{k+1} = G(T_k).
 *
 * Type II AA (Walker and Ni 2011) replaces the Picard update by
 *
 *   x_{k+1} = x_k + beta f_k - (dX + beta dF) gamma,
 *   gamma   = argmin_gamma || f_k - dF gamma ||_2,
 *
 * where f_k = G(x_k) - x_k is the fixed point residual and the columns of dX and
 * dF are the last m differences x_i - x_{i-1} and f_i - f_{i-1}. The least squares
 * problem is solved through its m x m normal equations
 * (dF^T dF + mu I) gamma = dF^T f with a Tikhonov shift mu = 1e-10 trace(dF^T dF);
 * all m^2 + m inner products are reduced with one MPI_Allreduce.
 *
 * Choices:
 *  - the norm is the plain l2 norm. A relative weighting of each entry by 1/|x|
 *    would let entries at the temperature floor (1e-8 eV) dominate the fit;
 *  - the vector is the local L2 (DG) temperature dofs. No two ranks share a dof
 *    in an L2 space, so local inner products summed over ranks are exact.
 *
 * Safeguards:
 *  - positivity: if any accelerated entry is <= 0 on any rank, the Picard step
 *    G(x_k) is used instead and the history restarts;
 *  - restart: the history is cleared when ||f|| grows by more than 2x against
 *    the previous iteration (the extrapolation is no longer trustworthy);
 *  - a singular normal equation solve falls back to the Picard step;
 *  - local change limiter (added for the tensor sweep, max_change = theta > 0):
 *    every accelerated entry must lie within a factor 1 + theta of both the
 *    Picard value G(x)_i and the current x_i, i.e. in
 *    [min(x_i, G_i) / (1 + theta), max(x_i, G_i) (1 + theta)]; otherwise the
 *    Picard step is used and the history restarts. With a TT sweep at loose
 *    tolerance the residual is mostly truncation noise, the least squares fit
 *    follows the noise, and an unlimited step can raise a temperature by orders
 *    of magnitude (lattice, tolerance 1e-2: ||radE|| up to 2e4 times dense in
 *    one step). A converging outer iteration never needs such a step.
 *
 * The caller keeps G(x_k), the LO solution consistent with E, whenever it stops
 * iterating; Update is only called to produce the next iterate.
 */
#include "mfem.hpp"
#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <vector>

/**
 * @brief Type II Anderson acceleration of a distributed fixed point x = G(x).
 *
 * Usage per time step: Reset() once, then after every evaluation gx = G(x) call
 * Update(x, gx), which overwrites gx with the next iterate. With depth 0 the
 * object only measures ||G(x) - x|| and always returns the Picard step.
 */
class HoloAnderson
{
public:
	/**
	 * @param depth history length m (number of stored differences); 0 disables
	 *              the acceleration. Depths of 2 to 5 work well (default 3).
	 * @param beta  mixing (damping) factor of the update; 1 is undamped.
	 * @param comm  communicator of the ranks that together hold the vector.
	 * @param max_change local change limiter theta (see the file header); 0
	 *              disables it.
	 */
	HoloAnderson(int depth, double beta, MPI_Comm comm, double max_change = 0.0)
		: m(std::max(depth, 0)), beta(beta), comm(comm), theta(std::max(max_change, 0.0)) { }

	/// Clear the history; call at the start of every time step (the fixed point
	/// map changes between steps, so old differences are meaningless).
	void Reset() { nhist = 0; head = 0; have_prev = false; fnorm = fnorm_prev = 0.0; }

	/**
	 * @brief One AA update.
	 *
	 * @param x  the iterate x_k the last G evaluation started from (local dofs).
	 * @param gx on input G(x_k); on return the next iterate x_{k+1}: the
	 *           accelerated iterate, or G(x_k) unchanged when there is no history
	 *           yet, depth is 0, or the accelerated step is rejected.
	 * @return true if the accelerated step was taken.
	 *
	 * Collective over comm (every rank must call it, with its local part).
	 */
	bool Update(const mfem::Vector &x, mfem::Vector &gx)
	{
		const int n = x.Size();
		// (re)allocate the work vectors and the difference ring on first use
		if (f.Size() != n) {
			f.SetSize(n); x_prev.SetSize(n); f_prev.SetSize(n);
			dX.assign(std::max(m, 1), mfem::Vector(n));
			dF.assign(std::max(m, 1), mfem::Vector(n));
		}

		// residual f_k = G(x_k) - x_k and its global l2 norm
		subtract(gx, x, f);
		fnorm_prev = fnorm;
		fnorm = std::sqrt(mfem::InnerProduct(comm, f, f));

		// restart: a residual that more than doubled means the history no longer
		// describes the map near the current iterate
		if (nhist > 0 and fnorm > 2.0 * fnorm_prev) { restarts++; nhist = 0; head = 0; }
		if (m == 0) return false; // residual measurement only

		// push the newest differences into the ring buffer (slot head), then keep
		// x_k and f_k for the next call
		if (have_prev) {
			subtract(x, x_prev, dX[head]);
			subtract(f, f_prev, dF[head]);
			head = (head + 1) % m;
			nhist = std::min(nhist + 1, m);
		}
		x_prev = x;
		f_prev = f;
		have_prev = true;
		if (nhist == 0) return false; // first iteration: Picard step

		// normal equations (dF^T dF + mu I) gamma = dF^T f. The local upper triangle
		// of the k x k Gram matrix and the k entries of the right hand side are
		// packed into one array and summed over ranks in a single Allreduce:
		// loc[a*k + b] = dF_a . dF_b (b >= a), loc[k*k + a] = dF_a . f
		const int k = nhist;
		std::vector<double> loc(k * k + k, 0.0), glob(k * k + k, 0.0);
		for (int a = 0; a < k; a++) {
			loc[k * k + a] = dF[a] * f;
			for (int b = a; b < k; b++) loc[a * k + b] = dF[a] * dF[b];
		}
		MPI_Allreduce(loc.data(), glob.data(), k * k + k, MPI_DOUBLE, MPI_SUM, comm);

		// symmetric Gram matrix A from the upper triangle, right hand side in gamma
		std::vector<double> A(k * k), gamma(glob.begin() + k * k, glob.end());
		double trace = 0.0;
		for (int a = 0; a < k; a++) {
			for (int b = a; b < k; b++) A[a * k + b] = A[b * k + a] = glob[a * k + b];
			trace += glob[a * k + a];
		}
		// Tikhonov shift for conditioning (nearly parallel differences)
		const double mu = 1e-10 * std::max(trace, 1e-300);
		for (int a = 0; a < k; a++) A[a * k + a] += mu;
		if (!DenseSolve(k, A, gamma)) { rejected++; return false; }

		// accelerated iterate x_new = x + beta f - sum_a gamma_a (dX_a + beta dF_a)
		mfem::Vector xnew(n);
		add(x, beta, f, xnew);
		for (int a = 0; a < k; a++) {
			xnew.Add(-gamma[a], dX[a]);
			xnew.Add(-gamma[a] * beta, dF[a]);
		}

		// positivity: a nonpositive temperature anywhere (any rank) rejects the
		// step (bad = 1); local change limiter: an entry outside
		// [min(x, G) / (1 + theta), max(x, G) (1 + theta)] rejects it too (bad = 2).
		// Either way keep the Picard iterate G(x_k) and restart the history.
		int bad = 0;
		for (int i = 0; i < n and !bad; i++) {
			if (!(xnew(i) > 0.0)) { bad = 1; break; }
			if (theta > 0.0) {
				const double lo = std::min(x(i), gx(i)) / (1.0 + theta);
				const double hi = std::max(x(i), gx(i)) * (1.0 + theta);
				if (xnew(i) < lo or xnew(i) > hi) bad = 2;
			}
		}
		MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX, comm);
		if (bad) {
			if (bad == 2) limited++; else rejected++;
			nhist = 0; head = 0;
			return false;
		}
		gx = xnew;
		accepted++;
		return true;
	}

	/// ||G(x) - x||_2 of the last Update (global over comm)
	double ResidualNorm() const { return fnorm; }
	/// number of accelerated steps taken since construction
	long Accepted() const { return accepted; }
	/// number of accelerated steps rejected (positivity or singular solve)
	long Rejected() const { return rejected; }
	/// number of history restarts caused by residual growth
	long Restarts() const { return restarts; }
	/// number of accelerated steps rejected by the local change limiter
	long Limited() const { return limited; }

private:
	int m;                       ///< history depth
	double beta;                 ///< mixing factor
	MPI_Comm comm;               ///< ranks sharing the vector
	double theta;                ///< local change limiter (0: off)
	int nhist = 0;               ///< number of valid differences in the ring (<= m)
	int head = 0;                ///< ring slot that receives the next difference
	bool have_prev = false;      ///< x_prev, f_prev hold the previous iterate
	double fnorm = 0.0;          ///< ||f_k|| of the current update
	double fnorm_prev = 0.0;     ///< ||f_{k-1}||, for the restart test
	long accepted = 0, rejected = 0, restarts = 0, limited = 0; ///< statistics
	mfem::Vector f, x_prev, f_prev;  ///< f_k, x_{k-1}, f_{k-1}
	std::vector<mfem::Vector> dX, dF; ///< ring of the last m differences

	/**
	 * @brief Solve the small dense system A y = b by Gaussian elimination with
	 * partial pivoting.
	 * @param n size of the system.
	 * @param A n x n matrix, row major (taken by value: it is overwritten).
	 * @param b right hand side; overwritten by the solution y.
	 * @return false if a zero pivot is found (singular A).
	 */
	static bool DenseSolve(int n, std::vector<double> A, std::vector<double> &b)
	{
		// forward elimination
		for (int k = 0; k < n; k++) {
			// pivot: largest entry in column k at or below the diagonal
			int p = k;
			for (int i = k + 1; i < n; i++)
				if (std::abs(A[i * n + k]) > std::abs(A[p * n + k])) p = i;
			if (!(std::abs(A[p * n + k]) > 0)) return false;
			if (p != k) {
				for (int j = 0; j < n; j++) std::swap(A[k * n + j], A[p * n + j]);
				std::swap(b[k], b[p]);
			}
			// eliminate column k below the diagonal
			for (int i = k + 1; i < n; i++) {
				const double l = A[i * n + k] / A[k * n + k];
				for (int j = k; j < n; j++) A[i * n + j] -= l * A[k * n + j];
				b[i] -= l * b[k];
			}
		}
		// back substitution
		for (int k = n - 1; k >= 0; k--) {
			for (int j = k + 1; j < n; j++) b[k] -= A[k * n + j] * b[j];
			b[k] /= A[k * n + k];
		}
		return true;
	}
};
