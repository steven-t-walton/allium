// Copy of allium exe/green.cpp (allium 7d3e8f5) with the dense Sn sweep
// optionally replaced by the element-causal tensor sweep of
// tensor/src/tt_sector_kernel.hpp. Enable it in the input deck with
//   driver = { ..., tensor_sweep = { cross_tolerance = 1e-8 } }
// By default the tensor solution is expanded to the dense psi after each sweep,
// so the rest of the HOLO algorithm is unchanged. With contract = true the
// moments, opacity correction and consistent SMM source are contracted from the
// element tensors (tensor/src/tt_moments.hpp), and the dense psi is never
// stored: the sweep right hand side (emission, fixed source, time source from the
// previous step's tensors) is evaluated per element, and the energy balance is
// contracted. Restarts are not supported in this mode.
// compare = true also sweeps densely and logs the differences (stores psi).
// method = "full" (default) solves every angle and group of a node and compresses
// by TT-SVD; "cross" samples them by DMRG cross. normalize_groups = true (full
// only) rounds every group relative to itself instead of using group scaling.
//
// Additions to allium's green (cluster study, 2026-11; originals in *.orig):
//  - smm.ho_solver.stop: "relative" (default) stops the outer HOLO iteration when
//    the fixed point residual ||T_k - T_{k-1}|| / ||T_k|| < reltol, with a stall
//    exit (stall_its = 3, stall_ratio = 0.01) that logs "outer solver stalled";
//    "first_update" is green's original test (change relative to the first
//    update of the step). smm.lo_solver.stop selects the same for the inner loop.
//  - smm.ho_solver.aa_depth, aa_beta: Anderson acceleration of the outer
//    iteration in T (holo_anderson.hpp);
//    aa_max_change (default 0.5) limits each accelerated temperature to a factor
//    1 + aa_max_change of its Picard and current values (0: no limiter). A stall
//    of the accelerated iteration falls back to Picard for the rest of the step
//    (logged "anderson stalled, picard fallback"); only a Picard stall ends it.
//  - smm.ho_solver.retry_tol (default 1e-3), retry_max (1): a step that ends
//    unconverged above retry_tol is redone with dt/2 (lean TT); sub steps then
//    complete the original step's interval, and the original dt resumes.
//  - smm.floor_E defaults to true (green: false).
//  - driver.fixup defaults to {type = "zero and scale", psi_min = 0} (green: no
//    fixup); "none" disables it. The tensor sweep applies the same fixup to each
//    dense local solve before compression, and clamps the inputs it reads from
//    compressed tensors, the inflow and the lean time source
//    (tensor_sweep.clamp = "none" | "zero" | "zero and rebalance", default
//    "zero" with a fixup; see TTSectorKernel::clamp).
//  - tensor_sweep.clip_moments (default true): negative group energy densities
//    contracted from the tensors are set to zero before the LO solve.
//  - diagnostics: with output.root, per step and per sweep CSV files are written
//    to <root>/diagnostics (steps.csv, sweeps.csv, fields_<n>.csv, see below),
//    memory checkpoints of the setup and per step peak memory are logged.
// The outer tolerance smm.ho_solver.reltol comes from the input deck; the study
// decks of the paper set it to max(1e-6, 0.1 * TT tolerance), so
// that the fixed point test is not asked to go below the TT truncation level.
//
// Layout of the main program (our parts): setup with memory checkpoints, sparse
// fixed source, fixup defaults, tensor sweep setup (LeanRhs, TTSource, Sweep with
// group scaling), outer HOLO loop with Anderson acceleration and stall tests, the
// time step retry, and the per step diagnostics.

#include "mfem.hpp"
#include "yaml-cpp/yaml.h"
#include "sol/sol.hpp"
#include <deque>
#if defined(__linux__)
#include <sys/prctl.h>
#endif
#include <algorithm>
#include <numeric>
#include <filesystem>
#include <fstream>
#include <sys/resource.h>
#ifdef __APPLE__
#include <mach/mach.h>
#endif

#include "bdr_conditions.hpp"
#include "comment_stream.hpp"
#include "io.hpp"
#include "sweep.hpp"
#include "transport_op.hpp"
#include "constants.hpp"
#include "opacity.hpp"
#include "trt_integrators.hpp"
#include "trt_picard.hpp"
#include "trt_linearized.hpp"
#include "lumping.hpp"
#include "tracer.hpp"
#include "block_diag_op.hpp"
#include "moment_discretization.hpp"
#include "multigroup.hpp"
#include "mg_form.hpp"
#include "planck.hpp"
#include "restart.hpp"
#include "smm_source.hpp"
#include "smm_integrators.hpp"
#include "smm_coef.hpp"
#include "coefficient.hpp"
#include "tt_sector_kernel.hpp"
#include "tt_moments.hpp"
#include "holo_anderson.hpp"

// (green's helper) global l2 norm of the local parts x of a distributed vector,
// the same value on every rank; collective over MPI_COMM_WORLD. Our additions use
// it for the relative stopping tests (||T||, ||dT||, ||E||) and the TT error norms.
double Norm(const mfem::Vector &x)
{
	const auto loc = x.Norml2();
	return mfem::GlobalLpNorm(2.0, loc, MPI_COMM_WORLD);
}

// Resident set size of this process in bytes. On Linux PeakRSS is the high water
// mark since the last successful ResetPeakRSS (or process start). Elsewhere it is
// the peak since process start and ResetPeakRSS does nothing and returns false.
// All memory helpers below are local to the calling process (no MPI); the driver
// sums or maximizes them over the ranks itself.
#ifdef __linux__
// value of a kB line of /proc/self/status, in bytes
//   key: line prefix including the colon, e.g. "VmRSS:" or "VmHWM:"
// Returns 1024 * (number after the key), or 0 if no line starts with key.
// Opens and reads /proc/self/status on every call (no caching).
double ProcStatusBytes(const std::string &key)
{
	std::ifstream in("/proc/self/status");
	std::string line;
	while (std::getline(in, line))
		if (line.rfind(key, 0) == 0) return 1024.0 * std::stod(line.substr(key.size()));
	return 0.0;
}
#endif

// Current resident set size of this process [bytes]: VmRSS of /proc/self/status
// on Linux, the Mach task's resident_size on macOS, 0 elsewhere (or if the query
// fails). Pages shared with other processes are counted in full (see CurrentPSS).
double CurrentRSS()
{
#if defined(__linux__)
	return ProcStatusBytes("VmRSS:");
#elif defined(__APPLE__)
	mach_task_basic_info info;
	mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
	if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &count) != KERN_SUCCESS) return 0.0;
	return info.resident_size;
#else
	return 0.0;
#endif
}

// Proportional set size of this process [bytes]: resident pages, with every page
// shared by n processes (shared libraries, MPI shared memory segments) counted as
// 1/n. Summed over ranks it is the physical memory of the run, unlike the RSS sum,
// which counts shared pages once per rank. Linux >= 4.14 (smaps_rollup); else 0.
double CurrentPSS()
{
#if defined(__linux__)
	std::ifstream in("/proc/self/smaps_rollup");
	std::string line;
	while (std::getline(in, line))
		if (line.rfind("Pss:", 0) == 0) return 1024.0 * std::stod(line.substr(4));
#endif
	return 0.0;
}

// Anonymous memory backed by transparent huge pages (2 MB) [bytes]. With THP set to
// "always" (it differs between nodes of a partition), a partly used 2 MB page is
// resident in full, which inflates RSS and PSS by tens of MB per process (2026-11-25).
double CurrentAnonHugePages()
{
#if defined(__linux__)
	std::ifstream in("/proc/self/smaps_rollup");
	std::string line;
	while (std::getline(in, line))
		if (line.rfind("AnonHugePages:", 0) == 0) return 1024.0 * std::stod(line.substr(14));
#endif
	return 0.0;
}

// Peak resident set size of this process [bytes]. Linux: VmHWM of
// /proc/self/status, the high water mark since process start or since the last
// ResetPeakRSS, so the driver measures the peak of each time step. Elsewhere:
// getrusage's ru_maxrss (bytes on macOS, kB on other systems, converted here),
// the peak since process start, which cannot be reset.
double PeakRSS()
{
#if defined(__linux__)
	return ProcStatusBytes("VmHWM:");
#else
	rusage usage;
	getrusage(RUSAGE_SELF, &usage);
#if defined(__APPLE__)
	return usage.ru_maxrss; // bytes on macOS
#else
	return 1024.0 * usage.ru_maxrss;
#endif
#endif
}

// Reset the peak RSS (VmHWM) of this process to its current RSS, so the next
// PeakRSS returns the peak from now on. Side effect: writes "5" to
// /proc/self/clear_refs (Linux >= 4.0; this affects only the high water mark,
// not the page mapping). Returns true if the write succeeded; false if it failed
// or on other systems, where nothing is done. The driver logs the result as
// "per step peak" (true: the per step peak columns of steps.csv are per step).
bool ResetPeakRSS()
{
#ifdef __linux__
	// writing 5 resets the peak RSS to the current RSS (Linux >= 4.0)
	std::ofstream out("/proc/self/clear_refs");
	out << "5";
	out.flush();
	return bool(out);
#else
	return false;
#endif
}

class IterationMonitor {
public:
	mfem::Array<int> iters;
	double max_norm = 0.0;
	IterationMonitor() { iters.Reserve(50); }
	void Register(int it, double norm) {
		iters.Append(it); 
		max_norm = std::max(norm, max_norm);
	}
	friend YAML::Emitter &operator<<(YAML::Emitter &out, 
		const IterationMonitor &monitor)
	{
		// for some reason mfem::Array::Sum isn't const... 
		auto &iters = *const_cast<mfem::Array<int>*>(&monitor.iters); 
		const int sum = iters.Sum(); 
		const double avg = (double)sum/iters.Size(); 
		out << YAML::Key << "it" << YAML::Value << YAML::Flow << YAML::BeginMap; 
			out << YAML::Key << "max" << YAML::Value << iters.Max(); 
			out << YAML::Key << "min" << YAML::Value << iters.Min(); 
			std::stringstream ss; 
			ss << std::fixed << std::setw(3) << std::setprecision(2) << avg; 
			out << YAML::Key << "avg" << YAML::Value << ss.str();  
			out << YAML::Key << "total" << YAML::Value << sum; 
		out << YAML::EndMap; 
		out << YAML::Key << "max norm" << YAML::Key << io::FormatScientific(monitor.max_norm); 
		return out; 
	}
};

double ComputeBalance(
	const InverseAdvectionOperator &Linv, const mfem::Operator &D, 
	const mfem::Operator &emission_form, const mfem::Vector &source, 
	const mfem::Vector &psi, const mfem::Vector &T)
{
	AdvectionOperator L(Linv);
	double local[2]; 
	local[0] = L.ComputeBalance(psi);
	mfem::Vector tmp(emission_form.Height());
	emission_form.Mult(T, tmp);
	local[1] = tmp.Sum();
	D.Mult(source, tmp);
	local[1] += tmp.Sum();
	double global[2];
	MPI_Reduce(local, global, 2, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
	return std::fabs(global[0] - global[1]) / global[1];
}

// fixed transport source of FormTransportSource, stored only on the elements
// where it is nonzero (for example the inflow boundary elements)
//
// Replaces green's psi sized source vector (a third copy of psi). The dense sweep
// adds it to psi0 with AddTo; the lean tensor sweep reads blocks directly in
// LeanRhs; the gray sum feeds the consistent SMM source; total enters the lean
// energy balance. Values are linear form entries (integrated against the test
// functions), i.e. right hand side units of the transport equation per group.
// Assumes every rank calls Form (it reduces over MPI_COMM_WORLD).
struct SparseTransportSource
{
	int G = 0;
	std::unordered_map<int, std::vector<double>> blocks; // element -> values at ((a*G + g)*N_p + i)
	mfem::Vector norms; // global l2 norm of each group
	double total = 0.0; // global sum over (g, a, i) of w_a source(g, a, i)

	// also returns the group sum in the gray psi layout
	//
	// Assemble, for every group g and angle a, the linear form of the volume source
	// (DomainLFIntegrator of source_coef) plus the inflow boundary term
	// (BoundaryFlowIntegrator of inflow_coef, as allium's FormTransportSource), and
	// keep the element blocks with a nonzero entry.
	//   fes          scalar DG space of psi (element dof ordering of the blocks)
	//   quad         angular quadrature (angles a, weights w_a)
	//   energy_grid  group bounds and mean energies, set on the coefficients per group
	//   source_coef, inflow_coef  phase space coefficients; their energy and angle are
	//                set here (side effect: they are left at the last g and a)
	//   gray         out: sum over groups, TransportVectorView layout (1, Nomega, dofs)
	// Sets G, blocks (adds to existing blocks, so call once), norms and total.
	// Collective: two MPI_Allreduce calls. Cost: G * Nomega linear form assemblies.
	void Form(mfem::FiniteElementSpace &fes, const AngularQuadrature &quad, const MultiGroupEnergyGrid &energy_grid,
		PhaseSpaceCoefficient &source_coef, PhaseSpaceCoefficient &inflow_coef, mfem::Vector &gray)
	{
		G = energy_grid.Size();
		const int Nomega = quad.Size();
		TransportVectorExtents gray_ext(1, Nomega, fes.GetVSize());
		gray.SetSize(TotalExtent(gray_ext));
		gray = 0.0;
		TransportVectorView gray_view(gray.GetData(), gray_ext);
		norms.SetSize(G);
		norms = 0.0;
		mfem::Array<int> dofs;
		for (int g=0; g<G; g++) {
			source_coef.SetEnergy(energy_grid.LowerBound(g), energy_grid.UpperBound(g), energy_grid.MeanEnergy(g));
			inflow_coef.SetEnergy(energy_grid.LowerBound(g), energy_grid.UpperBound(g), energy_grid.MeanEnergy(g));
			for (int a=0; a<Nomega; a++) {
				const auto &Omega = quad.GetOmega(a);
				source_coef.SetAngle(Omega); inflow_coef.SetAngle(Omega);
				mfem::LinearForm bform(&fes);
				bform.AddDomainIntegrator(new mfem::DomainLFIntegrator(source_coef));
				mfem::VectorConstantCoefficient Q(Omega);
				bform.AddBdrFaceIntegrator(new mfem::BoundaryFlowIntegrator(inflow_coef, Q, -1.0, -0.5));
				bform.Assemble();
				// scatter the assembled form into the element blocks; elements whose
				// entries are all zero for this (g, a) are skipped (a block created for
				// another (g, a) keeps zeros there)
				for (int e=0; e<fes.GetNE(); e++) {
					fes.GetElementDofs(e, dofs);
					const int np = dofs.Size();
					bool nonzero = false;
					for (int i=0; i<np; i++) nonzero = nonzero or bform[dofs[i]] != 0.0;
					if (!nonzero) continue;
					auto &block = blocks[e];
					block.resize(Nomega*G*np, 0.0);
					for (int i=0; i<np; i++) {
						const double v = bform[dofs[i]];
						block[(a*G + g)*np + i] = v;
						gray_view(0, a, dofs[i]) += v;
						norms(g) += v*v;
						total += quad.GetWeight(a) * v;
					}
				}
			}
		}
		// global group norms and weighted total over all ranks
		MPI_Allreduce(MPI_IN_PLACE, norms.GetData(), G, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
		for (int g=0; g<G; g++) norms(g) = std::sqrt(norms(g));
		MPI_Allreduce(MPI_IN_PLACE, &total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
	}

	/**
	 * Add the source to a dense angular flux vector, psi(g, a, i) += source(g, a, i),
	 * for the elements that have a block (all other entries of the source are zero).
	 * Used by the dense sweep, which then needs no psi sized copy of the source.
	 *
	 * @param fes     space of psi (element dofs as in Form)
	 * @param psi_ext extents (groups, angles, dofs) of psi
	 * @param psi     dense angular flux in the TransportVectorView layout
	 */
	void AddTo(mfem::FiniteElementSpace &fes, const TransportVectorExtents &psi_ext, mfem::Vector &psi) const
	{
		TransportVectorView view(psi.GetData(), psi_ext);
		const int Nomega = psi_ext.extent(1);
		mfem::Array<int> dofs;
		for (const auto &[e, block] : blocks) {
			fes.GetElementDofs(e, dofs);
			const int np = dofs.Size();
			for (int a=0; a<Nomega; a++)
				for (int g=0; g<G; g++)
					for (int i=0; i<np; i++) view(g, a, dofs[i]) += block[(a*G + g)*np + i];
		}
	}
};

enum OpacityIntegrationType {
	EXPLICIT = 0, 
	OUTER = 1, 
	INNER = 2, 
};

// stores references to gray opacities and related mass matrices 
// Update evaluates all relevant gray opacities and re-assembles mass matrix 
// planck opacity is evaluated if update_planck = true 
class GrayOpacityManager
{
private:
	ProjectedCoefficient &abs, &total, &planck;
	mfem::BilinearForm &Mabs;
	bool update_planck;
public:
	GrayOpacityManager(
		ProjectedCoefficient &abs, ProjectedCoefficient &total, 
		ProjectedCoefficient &planck, mfem::BilinearForm &Mabs, bool update_planck)
		: abs(abs), total(total), planck(planck), Mabs(Mabs), update_planck(update_planck)
	{ }
	void Update()
	{
		abs.Project();
		// re-assemble mass matrix 
		Mabs = 0.0; // set all entries to zero 
		// assemble into existing sparsity pattern 
		Mabs.Assemble(); 
		total.Project();
		if (update_planck)
			planck.Project();
	}
};

int main(int argc, char *argv[]) {
#if defined(__linux__)
	// TT_THP_DISABLE=1: no transparent huge pages for this process (before anything
	// is allocated), so memory measurements do not depend on the node's THP setting
	if (const char *thp = std::getenv("TT_THP_DISABLE"); thp and std::string(thp) == "1")
		prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0);
#endif
	mfem::StopWatch wall_timer; 
	wall_timer.Start(); 
	// initialize MPI 
	// automatically calls MPI_Finalize 
	mfem::Mpi::Init(argc, argv); 
	// must call hypre init for BoomerAMG now? 
	mfem::Hypre::Init(); 
	// memory checkpoints before the logged ones exist (per rank, summed over ranks at
	// "before fixed source"): they split the per rank baseline memory into the MPI
	// and library footprint, the mesh and the spaces and operators
	std::vector<std::pair<std::string, double>> early_rss, early_pss;
	early_rss.emplace_back("after MPI init", CurrentRSS());
	early_pss.emplace_back("after MPI init", CurrentPSS());
	const double thp_init = CurrentAnonHugePages();

	const auto rank = mfem::Mpi::WorldRank(); 
	const bool root = rank == 0; 

	// stream for output to terminal
	mfem::OutStream par_out(std::cout);
	// enable only for root so non-root procs don't clutter cout 
	if (rank!=0) par_out.Disable();

	// make mfem print everything with 
	// yaml comment preceeding 
	// helps keep output yaml parse-able 
	CommentStreamBuf comm_buf(mfem::out, '#'); 

	if (root) {
		mfem::out << "                       ___    ___                           \n";
		mfem::out << "                      /\\_ \\  /\\_ \\    __                    \n";
		mfem::out << "  ____    ___     __  \\//\\ \\ \\//\\ \\  /\\_\\    ___     ___    \n";
		mfem::out << " /',__\\  /'___\\ /'__`\\  \\ \\ \\  \\ \\ \\ \\/\\ \\  / __`\\ /' _ `\\  \n";
		mfem::out << "/\\__, `\\/\\ \\__//\\ \\L\\.\\_ \\_\\ \\_ \\_\\ \\_\\ \\ \\/\\ \\L\\ \\ /\\ \\/\\ \n";
		mfem::out << "\\/\\____/\\ \\____\\ \\__/\\._\\/\\____\\/\\____\\\\ \\_\\ \\____/\\ \\_\\ \\_\\\n";
		mfem::out << " \\/___/  \\/____/\\/__/\\/_/\\/____/\\/____/ \\/_/\\/___/  \\/_/\\/_/\n";
		mfem::out << "\n                         a thermal radiative transfer solver\n"; 
		mfem::out << std::endl; 
	}

	// parse cmdline arguments 
	std::string input_file, lua_cmds; 
	int par_ref = 0, ser_ref = 0, max_cycles_override = 0; 
	std::string device_config = "cpu";
	mfem::OptionsParser args(argc, argv); 
	args.AddOption(&input_file, "-i", "--input", "input file name", true); 
	args.AddOption(&lua_cmds, "-l", "--lua", "lua commands to run", false); 
	args.AddOption(&ser_ref, "-sr", "--serial_refinements", "additional uniform refinements in serial"); 
	args.AddOption(&par_ref, "-pr", "--parallel_refinements", "additional uniform refinements in parallel"); 
	args.AddOption(&max_cycles_override, "-mc", "--max_cycles", "limit cycles"); 
	args.AddOption(&device_config, "-d", "--device", "configuration string to pass to mfem::Device");
	args.Parse(); 
	if (!args.Good()) {
		args.PrintUsage(par_out); 
		return 1; 
	}
	if (root) { 
		args.PrintOptions(mfem::out); 
		mfem::out << std::endl; 
	}

	// setup backend 
	mfem::Device device(device_config);
	if (root) device.Print(mfem::out);

	// YAML output 
	YAML::Emitter out(par_out);
	out.SetDoublePrecision(8); 
	out << YAML::BeginMap; 

	// --- load lua file --- 
	sol::state lua; 
	lua.open_libraries(); // allows using standard libraries (e.g. math) in input
	lua.script_file(input_file); // load from first cmd line argument 

	// overwrite input script with lua commands provided 
	// through cmdline 
	if (!lua_cmds.empty()) {
		lua.script(lua_cmds); 
	}

	// print git commit, branch, tag if available from CMake 
	io::PrintGitString(out);
	// output name of input file 
	out << YAML::Key << "input file" << YAML::Value << io::ResolveRelativePath(input_file); 

	// --- print physical constants --- 
	out << YAML::Key << "physical constants" << YAML::Value << YAML::BeginMap; 
		out << YAML::Key << "speed of light" << YAML::Value << constants::SpeedOfLight; 
		out << YAML::Key << "radiation constant" << YAML::Value << constants::RadiationConstant; 
		out << YAML::Key << "planck" << YAML::Value << constants::Planck; 
	out << YAML::EndMap; 

	// store ipcress file data 
	// constructed in energy block 
	std::unique_ptr<IpcressData> ipcress_data;

	// --- load energy grid --- 
	// do this first since materials depend on energy 
	// discretization 
	sol::table energy_table = lua["energy"];
	if (!energy_table.valid()) MFEM_ABORT("must provide energy table");
 	out << YAML::Key << "energy" << YAML::Value << YAML::BeginMap;
	MultiGroupEnergyGrid energy_grid = io::CreateEnergyGrid(energy_table, out, ipcress_data, root);
	out << YAML::EndMap; // end energy block 
	const auto G = energy_grid.Size(); // number of groups 

	// print ipcress metadata to YAML 
	if (ipcress_data) {
		io::PrintIpcressInformation(out, *ipcress_data);
	}

	// --- extract list of materials --- 
	std::vector<std::string> attr_list; 
	sol::table materials = lua["materials"]; 
	if (materials.valid()) {
		for (const auto &material : materials) {
			auto key = material.first.as<std::string>(); 
			attr_list.push_back(key); 
		}
	} else { MFEM_ABORT("materials not defined"); }

	// get data from lua 
	auto nattr = attr_list.size(); 
	mfem::Vector cv_list(nattr), density_list(nattr); 
	// must store the lua object so data doesn't go out of scope 
	// for the source coefficients 
	std::vector<sol::object> lua_source_objs(nattr); 
	mfem::Array<OpacityCoefficient*> total_list(nattr); 
	mfem::Array<PhaseSpaceCoefficient*> source_list(nattr); 
	io::OpacityFactory opac_fact(energy_grid, out, root);
	if (ipcress_data) opac_fact.SetIpcressData(*ipcress_data);
	out << YAML::Key << "materials" << YAML::Value << YAML::BeginMap; 
	for (auto i=0; i<attr_list.size(); i++) {
		sol::table data = materials[attr_list[i].c_str()]; 
		if (!data.valid()) MFEM_ABORT("material named " << attr_list[i] << " not found"); 
		out << YAML::Key << attr_list[i] << YAML::Value << YAML::BeginMap;
		out << YAML::Key << "attribute" << YAML::Value << i+1; 
		out << YAML::Key << "opacity" << YAML::Key << YAML::BeginMap; 
		sol::table total = data["total"]; 
		total_list[i] = opac_fact.CreateOpacity(total);
		out << YAML::EndMap;
		cv_list(i) = data["heat_capacity"]; 
		density_list(i) = data["density"].get_or(1.0); 
		lua_source_objs[i] = data["source"]; 
		if (lua_source_objs[i].get_type() == sol::type::number) {
			auto source_val = lua_source_objs[i].as<double>(); 
			source_list[i] = new ConstantPhaseSpaceCoefficient(source_val); 
		} else if (lua_source_objs[i].get_type() == sol::type::function) {
			io::LuaPhaseFunction lua_source = lua_source_objs[i].as<sol::function>(); 
			auto source_func = [lua_source](const mfem::Vector &x, const mfem::Vector &Omega) {
				return lua_source(x(0), x(1), x(2), Omega(0), Omega(1), Omega(2)); 
			};
			source_list[i] = new FunctionGrayCoefficient(source_func); 
		}

		out << YAML::Key << "heat capacity" << YAML::Value << cv_list(i); 
		out << YAML::Key << "density" << YAML::Value << density_list(i); 
		out << YAML::Key << "source" << YAML::Value; 
		if (lua_source_objs[i].get_type() == sol::type::number) {
			out << lua_source_objs[i].as<double>(); 
		} else {
			out << "function"; 
		}
		out << YAML::EndMap; 
	}
	out << YAML::EndMap; 

	// map string material id to integer
	// start from 1 since MFEM expects attributes to be >0
	std::unordered_map<std::string,int> attr_map; 
	for (int i=0; i<attr_list.size(); i++) {
		attr_map[attr_list[i]] = i+1; 
	}

	// --- extract list of boundary conditions --- 
	std::vector<std::string> bdr_attr_list; 
	sol::table bcs = lua["boundary_conditions"]; 
	if (bcs.valid()) {
		for (const auto &bc : bcs) {
			auto key = bc.first.as<std::string>(); 
			bdr_attr_list.push_back(key); 
		}
	} else { MFEM_ABORT("boundary conditions not defined"); }

	// get values 
	auto nbattr = bdr_attr_list.size(); 
	mfem::Array<mfem::Coefficient*> inflow_base_list(nbattr);
	mfem::Array<PhaseSpaceCoefficient*> inflow_list(nbattr); 
	BoundaryConditionMap bc_map;
	out << YAML::Key << "boundary conditions" << YAML::Value << YAML::BeginMap; 
	for (auto i=0; i<bdr_attr_list.size(); i++) {
		sol::table data = bcs[bdr_attr_list[i].c_str()]; 
		std::string type = data["type"]; 
		io::ValidateOption<std::string>("boundary_conditions::type", type, {"inflow", "reflective", "vacuum"}, root); 
		double value;
		if (type == "inflow") {
			value = data["value"]; 
			inflow_base_list[i] = new mfem::ConstantCoefficient(value);
			inflow_list[i] = new PlanckEmissionPSCoefficient(*inflow_base_list[i]);
			bc_map[i+1] = BoundaryCondition::INFLOW;
		} else if (type == "reflective") {
			inflow_list[i] = nullptr; 
			inflow_base_list[i] = nullptr; 
			bc_map[i+1] = BoundaryCondition::REFLECTIVE;
		} 
		else if (type == "vacuum") {
			inflow_list[i] = nullptr; 
			inflow_base_list[i] = nullptr; 
			bc_map[i+1] = BoundaryCondition::INFLOW;
		}

		out << YAML::Key << bdr_attr_list[i] << YAML::Value << YAML::BeginMap;
			out << YAML::Key << "attribute" << YAML::Value << i+1; 
			out << YAML::Key << "type" << YAML::Value << type; 
			if (inflow_list[i]) out << YAML::Key << "value" << YAML::Value << value; 
		out << YAML::EndMap; 
	}
	out << YAML::EndMap; 

	// map string to bdr attribute integer 
	// start from 1 since MFEM expects >0
	std::unordered_map<std::string,int> bdr_attr_map; 
	for (int i=0; i<bdr_attr_list.size(); i++) {
		bdr_attr_map[bdr_attr_list[i]] = i+1; 
	}

	// --- make mesh and solution spaces --- 
	sol::table mesh_node = lua["mesh"]; 
	auto ser_mesh = io::CreateMesh(mesh_node, out, root); 

	// --- assign materials to elements --- 
	sol::function geom_func = lua["material_map"]; 
	io::SetMeshAttributes(ser_mesh, geom_func, attr_map, root); 
	// --- assign boundary conditions to boundary elements --- 
	sol::function bdr_func = lua["boundary_map"]; 
	io::SetMeshBdrAttributes(ser_mesh, bdr_func, bdr_attr_map, root); 

	// apply serial refinements 
	// allow increasing lua refinement inputs with cmdline inputs -pr and -sr 
	ser_ref += mesh_node["serial_refinements"].get_or(0); 
	for (int sr=0; sr<ser_ref; sr++) {
		ser_mesh.UniformRefinement(); 
	}
	// need at minimum WorldSize() elements in serial mesh 
	if (ser_mesh.GetNE() < mfem::Mpi::WorldSize() and root) {
		MFEM_ABORT("serial mesh with " << ser_mesh.GetNE() << " elements too small to decompose on " 
			<< mfem::Mpi::WorldSize() << " processors"); 
	}
	const auto dim = ser_mesh.Dimension(); 

	// --- create parallel mesh --- 
	mfem::ParMesh mesh(MPI_COMM_WORLD, ser_mesh); 
	par_ref += mesh_node["parallel_refinements"].get_or(0); 
	for (int pr=0; pr<par_ref; pr++) {
		mesh.UniformRefinement(); 
	}
	early_rss.emplace_back("after parallel mesh", CurrentRSS());
	early_pss.emplace_back("after parallel mesh", CurrentPSS());
	mesh.ExchangeFaceNbrData(); // create parallel communication data needed for sweep 
	mesh.SetAttributes(); 
	// print info about mesh 
	io::PrintMeshCharacteristics(out, mesh, ser_ref, par_ref);
	out << YAML::EndMap; 

	io::PrintParallelInformation(out, MPI_COMM_WORLD);

	// --- load algorithmic parameters --- 
	sol::table driver = lua["driver"]; 
	const int log_verbosity = driver["log_verbosity"].get_or(1);
	const int fe_order = driver["fe_order"]; 
	const int sigma_fe_order = driver["sigma_fe_order"].get_or(fe_order); 
	const int gray_sigma_fe_order = driver["gray_sigma_fe_order"].get_or(sigma_fe_order);
	std::string basis_type_str = io::GetAndValidateOption(driver, "basis_type", 
		{"lobatto", "legendre", "positive"}, "lobatto", root); 

	// --- build solution space --- 
	// DG space for transport solution 
	int basis_type; 
	if (basis_type_str == "legendre") {
		basis_type = mfem::BasisType::GaussLegendre; 
	} else if (basis_type_str == "lobatto") {
		basis_type = mfem::BasisType::GaussLobatto; 
	} else if (basis_type_str == "positive") {
		basis_type = mfem::BasisType::Positive; 
	}
	mfem::L2_FECollection fec(fe_order, dim, basis_type); 
	mfem::L2_FECollection fec0(0, dim); 
	mfem::ParFiniteElementSpace fes(&mesh, &fec); // scalar finite element space 
	mfem::ParFiniteElementSpace fes0(&mesh, &fec0); 
	mfem::ParFiniteElementSpace vfes(&mesh, &fec, dim); // vector finite element space, dim copies of fes 
	fes.ExchangeFaceNbrData(); // create parallel degree of freedom maps used in sweep 
	early_rss.emplace_back("after spaces", CurrentRSS());
	early_pss.emplace_back("after spaces", CurrentPSS());
	mfem::ParFiniteElementSpace fes_mg(&mesh, &fec, G);
	mfem::ParFiniteElementSpace fes0_mg(&mesh, &fec0, G);

	// piecewise constant used for plotting and storing cross section data 
	mfem::L2_FECollection sigma_fec(sigma_fe_order, dim, mfem::BasisType::Positive); 
	mfem::ParFiniteElementSpace sigma_fes(&mesh, &sigma_fec, G); // G copies 
	mfem::L2_FECollection gray_sigma_fec(gray_sigma_fe_order, dim, mfem::BasisType::Positive);
	mfem::ParFiniteElementSpace gray_sigma_fes(&mesh, &gray_sigma_fec);

	// --- create coefficients for input material data ---
	// list of attributes in order of total_list 
	mfem::Array<int> attrs(nattr); 
	for (int i=0; i<nattr; i++) { attrs[i] = i+1; }
	PWOpacityCoefficient total_coef(attrs, total_list); 

	// heat capacity 
	for (int i=0; i<cv_list.Size(); i++) cv_list(i) *= density_list(i); 
	mfem::PWConstCoefficient heat_capacity(cv_list); 
	mfem::PWConstCoefficient density(density_list); 

	// volumetric source 
	PWPhaseSpaceCoefficient source(attrs, source_list); 
	mfem::Array<int> battrs(nbattr); 
	for (int i=0; i<nbattr; i++) { battrs[i] = i+1; }
	PWPhaseSpaceCoefficient inflow(battrs, inflow_list); 

	// --- angular quadrature rule --- 
	sol::optional<sol::table> sn_table_avail = lua["sn"]; 
	if (!sn_table_avail) MFEM_ABORT("must define angular quadrature table");
	sol::table sn_table = sn_table_avail.value();
	auto quad = std::unique_ptr<AngularQuadrature>(io::CreateAngularQuadrature(sn_table, out, dim, root));
	const auto Nomega = quad->Size(); 

	// size of psi 
	TransportVectorExtents psi_ext(G, Nomega, fes.GetVSize());
	const auto psi_size = TotalExtent(psi_ext); 
	const auto psi_size_global = mesh.ReduceInt(psi_size); 

	// size of phi 
	MomentVectorExtents phi_ext(G, 1, fes.GetVSize()); 
	const auto phi_size = TotalExtent(phi_ext); 
	const auto phi_size_global = mesh.ReduceInt(phi_size); 

	// size of moment vector
	MomentVectorExtents moment_ext(G, dim+1, fes.GetVSize());
	const auto moment_size = TotalExtent(moment_ext);

	// temporal parameters 
	const double final_time = driver["final_time"]; 

	// allocate time step control parameters 
	double time = 0.0;
	int cycle = 0, output_cycle = 0;

	// get time step update objects 
	// if function or table not provided, time step is constant at value specified by 
	// "time step" unless overwritten by restart time step 
	double time_step;
	sol::optional<sol::function> time_step_func_avail = driver["time_step_function"]; 
	sol::optional<sol::table> time_step_table_avail = driver["time_step_table"];
	if (time_step_func_avail and time_step_table_avail) MFEM_ABORT("time step should be specified by function or table");

	// create table reader for time step defined by table 
	std::unique_ptr<utils::InterpolatedTable1D> time_step_table; 

	int max_cycles = driver["max_cycles"].get_or(std::numeric_limits<int>::max()); 
	if (max_cycles_override>0) max_cycles = max_cycles_override; 
	const int lump = driver["lump"].get_or(0); 

	// --- output algorithmic options used --- 
	out << YAML::Key << "driver" << YAML::Value << YAML::BeginMap; 
		out << YAML::Key << "fe order" << YAML::Value << fe_order; 
		out << YAML::Key << "opacity fe order" << YAML::Value << sigma_fe_order; 
		out << YAML::Key << "gray opacity fe order" << YAML::Value << gray_sigma_fe_order;
		out << YAML::Key << "basis type" << YAML::Value << basis_type_str; 
		out << YAML::Key << "psi size" << YAML::Value << psi_size_global;

	// time mass matrix for psi 
	SNTimeMassMatrix Mpsi(fes, psi_ext, IsMassLumped(lump)); 
	// cv/dt matrix for temperature 
	mfem::BilinearForm Mcv(&fes); 
	if (lump)
		Mcv.AddDomainIntegrator(new QuadratureLumpedIntegrator(new mfem::MassIntegrator(heat_capacity))); 
	else
		Mcv.AddDomainIntegrator(new mfem::MassIntegrator(heat_capacity)); 
	Mcv.Assemble(); 
	Mcv.Finalize(); 

	// kinetic to continuum operators 
	DiscreteToMoment D(*quad, psi_ext, phi_ext); // compute Enu 
	DiscreteToMoment Dlin(*quad, psi_ext, moment_ext); // [Enu, Fnu]
	GroupCollapseOperator to_gray_op(phi_ext); // Enu -> gray E 
	GroupCollapseOperator to_gray_op_moments(moment_ext); // moments_nu -> gray moments 
	GroupCollapseOperator<TransportVectorLayout> to_gray_op_psi(psi_ext); // psi_nu -> gray psi 

	// --- allocate solution vectors ---
	// moment algorithm time integrates 
	//   intensity 
	//   temperature 
	//   gray LO flux 
	//   gray LO energy density 
	// NOTE: RADE is really int I dOmega not 1/c int I dOmega 
	enum SolutionIndex {
		PSI = 0, 
		TEMP = 1, 
		RADF = 2, 
		RADE = 3,
		NVARS = 4
	};
	// tensor_sweep.contract without compare: the dense psi is not stored, the psi
	// blocks of x and x0 are empty and the previous step is kept as element tensors
	sol::optional<sol::table> tt_opts = driver["tensor_sweep"];
	const bool tt_lean = tt_opts and tt_opts.value()["contract"].get_or(false)
		and !tt_opts.value()["compare"].get_or(false);
	// isotropic initial psi_g in the phi layout, the time source of the first step
	mfem::Vector tt_prev_iso;
	mfem::Array<int> offsets(SolutionIndex::NVARS+1);
	offsets[0] = 0;
	offsets[SolutionIndex::PSI+1] = tt_lean ? 0 : psi_size;
	offsets[SolutionIndex::TEMP+1] = fes.GetVSize(); 
	offsets[SolutionIndex::RADE+1] = fes.GetVSize();
	offsets[SolutionIndex::RADF+1] = vfes.GetVSize();
	offsets.PartialSum(); 

	// allocate storage 
	mfem::BlockVector x(offsets), x0(offsets); 

	// get references to data in x, x0
	mfem::Vector psi(x.GetBlock(SolutionIndex::PSI), 0, offsets[SolutionIndex::PSI+1]);
	mfem::Vector psi0(x0.GetBlock(SolutionIndex::PSI), 0, offsets[SolutionIndex::PSI+1]);
	mfem::ParGridFunction T(&fes, x.GetBlock(SolutionIndex::TEMP), 0); 
	mfem::ParGridFunction T0(&fes, x0.GetBlock(SolutionIndex::TEMP), 0); 
	mfem::ParGridFunction F(&vfes, x.GetBlock(SolutionIndex::RADF), 0); 
	mfem::ParGridFunction F0(&vfes, x0.GetBlock(SolutionIndex::RADF), 0); 	
	mfem::ParGridFunction E(&fes, x.GetBlock(SolutionIndex::RADE), 0); 
	mfem::ParGridFunction E0(&fes, x0.GetBlock(SolutionIndex::RADE), 0); 

	// coefficients representing solution vectors 
	mfem::GridFunctionCoefficient Tcoef(&T); 
	mfem::GridFunctionCoefficient Ecoef(&E);

	// store multigroup E, F from transport 
	mfem::Vector moments_nu(moment_size);
	mfem::ParGridFunction Enu(&fes_mg, moments_nu, 0); // multigroup energy density, reference to moments_nu
	mfem::Vector Fnu(moments_nu, phi_size, phi_size*dim); // multigroup flux, reference to moments_nu
	// coefficients representing Enu, Fnu
	ZerothMomentCoefficient Enu_coef(fes, phi_ext, Enu);
	FirstMomentCoefficient Fnu_coef(fes, moment_ext, moments_nu);

	// store gray E,F from transport 
	mfem::Vector moments_ho(fes.GetVSize() * (dim+1));
	// reference into block vector 
	mfem::ParGridFunction Eho(&fes, moments_ho, 0);
	mfem::ParGridFunction Fho(&vfes, moments_ho, fes.GetVSize());
	// coefficient representing gray HO E and F  
	mfem::GridFunctionCoefficient Eho_coef(&Eho);
	mfem::VectorGridFunctionCoefficient Fho_coef(&Fho);

	// piecewise constant temperature 
	mfem::ParGridFunction Tpw(&fes0), Epw(&fes0), Trad(&fes); 
	mfem::GridFunctionCoefficient Epw_coef(&Epw);
	RadiationTemperatureCoefficient Trad_coef(Ecoef, constants::SpeedOfLight);

	// --- load initial conditions ---
	// two options are supported
	// 1) load from a restart file from a previous simulation 
	// 2) equilibrium between radiation and material temperature function 
	// input from lua 
	sol::optional<sol::table> restart_table_avail = driver["restart"];
	bool force_restart_dt = false;
	double restart_time_step;
	if (restart_table_avail) {
		MFEM_VERIFY(!tt_lean, "restart is not supported with tensor_sweep.contract");
		sol::table restart_table = restart_table_avail.value();
		const std::string restart_file = restart_table["path"];
		const int id = restart_table["id"].get_or(0);
		force_restart_dt = restart_table["use_restart_dt"].get_or(true);
		// loads data, grabs cycle, time, time_step from restart file 
		LoadFromRestart(MPI_COMM_WORLD, restart_file, id, x, output_cycle, cycle, time, restart_time_step);
		x0 = x;
		// account for cycle != 0 in max cycles 
		if (max_cycles < std::numeric_limits<int>::max() - cycle)
			max_cycles += cycle;

		out << YAML::Key << "restart" << YAML::Value << YAML::BeginMap;
			out << YAML::Key << "path" << YAML::Value << restart_file;
			out << YAML::Key << "id" << YAML::Value << id;
			out << YAML::Key << "use restart dt" << YAML::Value << force_restart_dt;
			out << YAML::Key << "output cycle" << YAML::Value << output_cycle; 
			out << YAML::Key << "cycle" << YAML::Value << cycle; 
			out << YAML::Key << "time" << YAML::Value << time; 
			out << YAML::Key << "time step size" << YAML::Value << restart_time_step;
		out << YAML::EndMap;
	} 

	else {
		// project initial condition 
		sol::function ic_lua = lua["initial_condition"]; 
		if (!ic_lua.valid()) { MFEM_ABORT("must supply initial condition function"); }
		auto ic_func = [&ic_lua](const mfem::Vector &x) {
			double pos[3]; 
			for (int d=0; d<x.Size(); d++) { pos[d] = x(d); }
			return ic_lua(pos[0], pos[1], pos[2]); 
		};
		mfem::FunctionCoefficient ic_coef(ic_func);
		Tpw.ProjectCoefficient(ic_coef);
		T.ProjectGridFunction(Tpw);  
		T0 = T; 

		// radiation initial condition
		// assume radiation and material in equilibrium 
		// => psi_g = 1/4pi B_g(T0)
		PlanckEmissionPSCoefficient planck_coef(Tcoef);
		if (tt_lean) {
			// psi_g is isotropic: project each group once, phi_g = SumWeights psi_g
			tt_prev_iso.SetSize(phi_size);
			MomentVectorView iso(tt_prev_iso.GetData(), phi_ext);
			mfem::Array<int> dofs;
			mfem::Vector vals;
			// element wise projection of the group Planck function B_g(T0)/(4 pi)
			// (iso holds group g in moment slot 0 of the phi layout)
			for (int g=0; g<G; g++) {
				planck_coef.SetEnergy(energy_grid.LowerBound(g), energy_grid.UpperBound(g), energy_grid.MeanEnergy(g));
				for (int e=0; e<fes.GetNE(); e++) {
					fes.GetElementDofs(e, dofs);
					vals.SetSize(dofs.Size());
					fes.GetFE(e)->Project(planck_coef, *fes.GetElementTransformation(e), vals);
					for (int i=0; i<dofs.Size(); i++) iso(g, 0, dofs[i]) = vals(i);
				}
			}
			Enu = tt_prev_iso;
			Enu *= quad->SumWeights();
		} else {
			ProjectPsi(fes, *quad, energy_grid, planck_coef, psi0);
			psi = psi0;
			D.Mult(psi, Enu);
		}
		to_gray_op.Mult(Enu, E);
		E0 = E;
		F = 0.0; 
		F0 = 0.0;
	}
	Epw.ProjectGridFunction(E);
	Trad.ProjectCoefficient(Trad_coef);

	// output information about time step size in driver block
	// set initial dt based on input, first entry in table, or the restart dt 
	out << YAML::Key << "time integration" << YAML::Value << YAML::BeginMap; 
		out << YAML::Key << "initial time" << YAML::Value << time;
		out << YAML::Key << "final time" << YAML::Value << final_time; 
		out << YAML::Key << "time step" << YAML::Key << YAML::BeginMap; 
			out << YAML::Key << "type" << YAML::Value; 
			if (time_step_func_avail) {
				time_step = (force_restart_dt) ? restart_time_step : driver["time_step"];
				out << "function"; 
			}
			else if (time_step_table_avail) {
				out << "table";
				time_step_table.reset(io::CreateInterpolatedTable(time_step_table_avail.value(), out, root));
				time_step = (force_restart_dt) ? restart_time_step : time_step_table->Eval(time);
			}
			else {
				time_step = (force_restart_dt) ? restart_time_step : driver["time_step"];
				out << "constant"; 
			}
			out << YAML::Key << "initial value" << YAML::Value << time_step; 
		out << YAML::EndMap; 
	out << YAML::EndMap; 

	// allocate data for total opacity 
	ProjectedVectorCoefficient total(sigma_fes, total_coef);

	// project initial opacity 
	total_coef.SetTemperature(Tcoef); 
	total_coef.SetDensity(density); 
	total.Project();

	// --- opacity weighting operators --- 
	// energy density weighted 
	OpacityGroupCollapseCoefficient sigmaE_coef(total, Enu_coef);
	// rosseland weighted 
	RosselandSpectrumMGCoefficient rosseland_coef(energy_grid.Bounds(), Tcoef);
	OpacityGroupCollapseCoefficient sigmaR_coef(total, rosseland_coef);
	InverseOpacityGroupCollapseCoefficient sigmaRinv_coef(total, rosseland_coef);
	// planck weighted 
	PlanckSpectrumMGCoefficient planck_coef(energy_grid.Bounds(), Tcoef);
	OpacityGroupCollapseCoefficient sigmaP_coef(total, planck_coef);
	// flux collapse
	RowL1NormVectorCoefficient flux_collapse_coef(Fnu_coef);
	OpacityGroupCollapseCoefficient sigmaF_coef(total, flux_collapse_coef);
	// second derivative weighted 
	PlanckSecondDerivativeSpectrumMGCoefficient planck2_coef(energy_grid.Bounds(), Tcoef);
	OpacityGroupCollapseCoefficient sigmaP2_coef(total, planck2_coef);

	// compute and store initial gray opacities 
	ProjectedCoefficient totalE(gray_sigma_fes, sigmaE_coef);
	ProjectedCoefficient totalR(gray_sigma_fes, sigmaR_coef);
	ProjectedCoefficient totalRinv(gray_sigma_fes, sigmaRinv_coef);
	ProjectedCoefficient totalP(gray_sigma_fes, sigmaP_coef);
	ProjectedCoefficient totalP2(gray_sigma_fes, sigmaP2_coef); 
	ProjectedCoefficient totalF(gray_sigma_fes, sigmaF_coef);
	totalE.Project();
	totalR.Project();
	totalRinv.Project();
	totalP.Project();
	totalP2.Project();
	totalF.Project();

	// memory checkpoints (memory profiling of the setup): resident set size summed
	// over ranks after each setup phase, printed in the "memory" block of the log.
	// Collective: every rank must call it at the same point.
	std::vector<std::pair<std::string, double>> mem_checkpoints, pss_checkpoints;
	auto MemCheckpoint = [&](const std::string &name) {
		double m[2] = {CurrentRSS(), CurrentPSS()};
		MPI_Allreduce(MPI_IN_PLACE, m, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
		mem_checkpoints.emplace_back(name, m[0]);
		pss_checkpoints.emplace_back(name, m[1]);
	};
	// memory in transparent huge pages after MPI init, summed over ranks (logged below)
	double thp_init_sum = thp_init;
	MPI_Allreduce(MPI_IN_PLACE, &thp_init_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
	// the early per rank checkpoints, summed over ranks, then the regular ones
	for (std::size_t k=0; k<early_rss.size(); k++) {
		double m[2] = {early_rss[k].second, early_pss[k].second};
		MPI_Allreduce(MPI_IN_PLACE, m, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
		mem_checkpoints.emplace_back(early_rss[k].first, m[0]);
		pss_checkpoints.emplace_back(early_rss[k].first, m[1]);
	}
	MemCheckpoint("before fixed source");

	// form fixed source term: only the nonzero element blocks are stored, for the
	// dense and the tensor sweep alike (green stores a psi sized source vector,
	// a third copy of psi that is zero outside the source and inflow elements).
	// The values are those of FormTransportSource (same integrators per group and
	// angle); tt_source_gr is their group sum in the gray psi layout.
	mfem::Vector tt_source_gr;
	SparseTransportSource tt_source;
	tt_source.Form(fes, *quad, energy_grid, source, inflow, tt_source_gr);

	MemCheckpoint("after fixed source");
	// size of the lean source: elements with a nonzero fixed or inflow source store
	// a dense block over all (angle, group, dof), summed over ranks
	double lean_source[2] = {double(tt_source.blocks.size()), 0.0};
	for (const auto &[e, block] : tt_source.blocks) lean_source[1] += block.size() * sizeof(double);
	MPI_Allreduce(MPI_IN_PLACE, lean_source, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

	// build sweep operator 
	InverseAdvectionOperator Linv(fes, *quad, total, bc_map, lump); 
	sol::optional<sol::table> sweep_opts_avail = driver["sweep_opts"]; 
	if (sweep_opts_avail) {
		sol::table sweep_opts = sweep_opts_avail.value();
		io::SetSweepOptions(sweep_opts, Linv, root);
		out << YAML::Key << "sweep options" << YAML::Value << sweep_opts;
	}
	out << YAML::Key << "lumping type" << YAML::Value << YAML::BeginMap; 
		out << YAML::Key << "mass" << YAML::Value << IsMassLumped(lump); 
		out << YAML::Key << "gradient" << YAML::Value << IsGradientLumped(lump); 
		out << YAML::Key << "faces" << YAML::Value << IsFaceLumped(lump); 
	out << YAML::EndMap; 
	if (sweep_opts_avail) out << YAML::Key << "sweep options" << YAML::Value << sweep_opts_avail.value(); 

	std::unique_ptr<io::NegativeFluxFixup> nff;
	// negative flux fixup of the sweep, applied by the dense sweep and by the tensor
	// sweep (before compression). Default: zero and scale with psi_min = 0, as in
	// allium's TRT inputs (green itself has no default); driver.fixup = "none"
	// turns it off. Three cases for driver.fixup:
	//   a string: must be "none", no fixup (nff stays empty);
	//   nil/absent: insert the default table, then build it below like a user table;
	//   a table: passed to allium's CreateNegativeFluxFixup unchanged.
	sol::object fixup_obj = driver["fixup"];
	if (fixup_obj.is<std::string>()) {
		const std::string fixup_str = fixup_obj.as<std::string>();
		if (fixup_str != "none") MFEM_ABORT("driver.fixup must be a table or \"none\"");
		out << YAML::Key << "negative flux fixup" << YAML::Value << "none";
	}
	else if (!fixup_obj.valid() or fixup_obj.get_type() == sol::type::lua_nil)
		driver["fixup"] = lua.create_table_with("type", "zero and scale", "psi_min", 0.0);
	sol::optional<sol::table> fixup_avail = driver["fixup"];
	if (fixup_avail) {
		sol::table fixup = fixup_avail.value(); 
		nff.reset(io::CreateNegativeFluxFixup(fixup, root));
		Linv.SetFixupOperator(*nff); 
		out << YAML::Key << "negative flux fixup" << YAML::Value << fixup; 
	}
	Linv.SetTimeAbsorption(1.0/time_step/constants::SpeedOfLight);

	// tensor sweep: shares Linv's local matrices, so opacity updates through
	// Linv.AssembleLocalMatrices() also apply to it
	std::unique_ptr<tensor_sweep::SectorGrid> sector_grid;
	std::unique_ptr<SweepScheduler> tt_sched;
	std::unique_ptr<tensor_sweep::TTSectorKernel> tt_kernel;
	const double *tt_rhs = nullptr; // right hand side read by the kernel during a sweep
	// groups are decoupled in the sweep, so each group is solved for psi_g / s_g with
	// s_g the norm of its right hand side; otherwise the relative cross and rounding
	// tolerances only resolve groups near the largest one (multigroup fluxes span
	// many orders of magnitude)
	mfem::Vector tt_group_scale(G);
	tt_group_scale = 1.0;
	mfem::Vector tt_solution_norms; // group norms of the last tensor sweep solution
	int tt_passes = 0; // sweeps used by the last call of Sweep
	// true psi_g = tt_true_scale(g) * tensor group g (0 for groups with zero right hand side)
	mfem::Vector tt_true_scale(G);
	tt_true_scale = 0.0;
	// without the dense psi (tt_lean) the sweep right hand side is evaluated per element:
	// emission (set to the current em_source), fixed source, and the time source from the
	// previous step's tensors (true psi_g = tt_prev_scale(g) * group g), or from
	// tt_prev_iso on the first step
	const mfem::Vector *tt_em = nullptr;
	std::vector<tensor_sweep::ElementTT> tt_prev;
	mfem::Vector tt_prev_scale;
	int tt_prev_version = 0; // incremented whenever tt_prev changes
	// true right hand side of element e, angle a, group g. With a tensor sweep clamp
	// (TTSectorKernel::clamp) the previous step's tensors are clipped at zero where
	// they are expanded for the time source, as the dense psi0 is nonnegative after
	// the dense fixup; if delta is given, the resulting increase of 1^T rhs (>= 0,
	// true units) is added to it.
	//   e      local element index
	//   a      quadrature index of the angle (allium's ordering)
	//   g      group index
	//   rhs    out: resized to N_p, element dof order,
	//          rhs = tau TimeMass(e) psi_prev(g, a) + em_g / SumWeights + q_fixed(e, a, g)
	//          with tau = 1/(c dt) (the kernel's time_absorption)
	//   delta  optional in/out accumulator of the clipping increase (see above)
	// Assumptions: tt_kernel, sector_grid and tt_em are set (tt_lean sweep only);
	// tt_prev is empty on the first step (isotropic tt_prev_iso is used then).
	// Thread safe for concurrent calls from the kernel's OpenMP threads: all work
	// space is thread_local. Side effect: a per thread cache of the time source of
	// the last node (element, sector), keyed by (node, tt_prev_version, tau), so
	// that the expansion of the previous tensor is done once per node and not once
	// per (angle, group); bump tt_prev_version whenever tt_prev changes.
	auto LeanRhs = [&](int e, int a, int g, mfem::Vector &rhs, double *delta = nullptr) {
		thread_local mfem::Array<int> dofs;
		fes.GetElementDofs(e, dofs);
		const int np = dofs.Size();
		const double tau = tt_kernel->time_absorption;
		ConstMomentVectorView em(tt_em->GetData(), phi_ext);
		rhs.SetSize(np);
		if (tt_prev.empty()) {
			// first step: the initial psi_g is isotropic (equilibrium Planck), stored
			// once per group in tt_prev_iso; time source tau TimeMass psi_g, no clipping
			// (the projected Planck function is used as is)
			thread_local mfem::Vector prev;
			prev.SetSize(np);
			ConstMomentVectorView iso(tt_prev_iso.GetData(), phi_ext);
			for (int i=0; i<np; i++) prev(i) = iso(g, 0, dofs[i]);
			Linv.GetLocalMatrices().TimeMass(e).Mult(prev, rhs);
			rhs *= tau;
		} else {
			// the sweep asks for all angles and groups of a node in a row, so form the
			// time source tau TimeMass psi_prev of the whole node once: expand the
			// previous tensor (see tensor_sweep::Expand) and apply TimeMass to its dof mode
			const auto &grid = *sector_grid;
			const int s = grid.set_of[a], node = e*grid.sets.size() + s;
			const std::size_t block = grid.n_az[s]*grid.n_pol[s];
			thread_local int cached_node = -1, cached_version = -1;
			thread_local double cached_tau = 0.0;
			// full: expansion of the previous tensor; time: tau TimeMass psi_prev of every
			// fiber; time_delta: per fiber (iaz, ipol, g), the balance added by clipping
			thread_local std::vector<double> full, time, time_delta;
			const bool clip = tt_kernel->clamp != tensor_sweep::TTSectorKernel::CLAMP_NONE;
			if (cached_node != node or cached_version != tt_prev_version or cached_tau != tau) {
				tensor_sweep::Expand(tt_prev[node], full);
				time.resize(full.size());
				const auto &M = Linv.GetLocalMatrices().TimeMass(e);
				time_delta.assign(block*G, 0.0);
				if (clip) {
					// 1^T (M psi) = sum_j colsum_j(M) psi_j, so clipping psi_j < 0 adds
					// -colsum_j psi_j to the balance of that fiber (scaled below)
					thread_local std::vector<double> colsum;
					colsum.assign(np, 0.0);
					for (int j=0; j<np; j++) for (int i=0; i<np; i++) colsum[j] += M(i, j);
					for (int h=0; h<G; h++)
						for (int j=0; j<np; j++)
							for (std::size_t f=0; f<block; f++) {
								double &v = full[f + block*(j + np*h)];
								if (v < 0.0) {
									time_delta[f + block*h] -= colsum[j] * v;
									v = 0.0;
								}
							}
					// to the units of the time source: tau times the previous group scale
					for (int h=0; h<G; h++)
						for (std::size_t f=0; f<block; f++) time_delta[f + block*h] *= tau * tt_prev_scale(h);
				}
				// time source of the node: per group h, the expansion is a column major
				// (block x np) matrix (fibers x dofs), so time_h = (tau s_h) full_h M^T
				// applies TimeMass to the dof index of every fiber at once
				using Map = Eigen::Map<Eigen::MatrixXd>;
				using ConstMap = Eigen::Map<const Eigen::MatrixXd>;
				for (int h=0; h<G; h++)
					Map(time.data() + block*np*h, block, np).noalias() = (tau * tt_prev_scale(h))
						* ConstMap(full.data() + block*np*h, block, np) * ConstMap(M.Data(), np, np).transpose();
				cached_node = node;
				cached_version = tt_prev_version;
				cached_tau = tau;
			}
			// read the fiber of angle a (local grid position iaz + n_az ipol in its
			// sector) and group g; its dofs are block apart
			const std::size_t fiber = grid.iaz_of[a] + grid.n_az[s]*grid.ipol_of[a];
			const double *u = time.data() + fiber + block*np*g;
			for (int i=0; i<np; i++) rhs(i) = u[block*i];
			if (delta) *delta += time_delta[fiber + block*g];
		}
		// isotropic emission: em_source holds the group emission in the phi layout,
		// psi gets 1/SumWeights of it per angle (as D^T in the dense path)
		for (int i=0; i<np; i++) rhs(i) += em(g, 0, dofs[i]) / quad->SumWeights();
		// fixed volume and inflow source, only on elements that have a block
		const auto it = tt_source.blocks.find(e);
		if (it != tt_source.blocks.end())
			for (int i=0; i<np; i++) rhs(i) += it->second[(a*G + g)*np + i];
	};
	// global l2 norm of each group of the lean right hand side
	//   norms  out: size G, ||rhs_g||_2 over all elements, angles and dofs (true units)
	// One full pass of LeanRhs over (e, a, g), serial on this rank, then an
	// MPI_Allreduce (collective). Used only by the CROSS method, which does not visit
	// every (e, a, g) and so cannot accumulate the norms during the sweep.
	auto LeanRhsNorms = [&](mfem::Vector &norms) {
		norms.SetSize(G);
		norms = 0.0;
		mfem::Vector rhs;
		for (int e=0; e<fes.GetNE(); e++)
			for (int a=0; a<Nomega; a++)
				for (int g=0; g<G; g++) {
					LeanRhs(e, a, g, rhs);
					norms(g) += rhs * rhs;
				}
		MPI_Allreduce(MPI_IN_PLACE, norms.GetData(), G, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
		for (int g=0; g<G; g++) norms(g) = std::sqrt(norms(g));
	};
	// per thread sums of squares of each group of the true right hand side over
	// the source calls of a sweep; FULL calls the source once per (e, a, g), so
	// these give the right hand side group norms without a separate pass
	MemCheckpoint("after dense sweep operator");
	std::vector<mfem::Vector> tt_rhs_sums(omp_get_max_threads(), mfem::Vector(G));
	sol::optional<sol::table> tt_avail = driver["tensor_sweep"];
	// --- tensor sweep setup (driver.tensor_sweep present) ---
	// Builds the sector partition of the quadrature (one TT per element and sector,
	// modes azimuth x polar x DG dof x group), a sweep scheduler over the sectors,
	// and the TTSectorKernel that solves and compresses each node. Reads the
	// tensor_sweep options, installs the source callbacks and logs the settings.
	// Without tensor_sweep, tt_kernel stays empty and Sweep uses the dense Linv.
	if (tt_avail) {
		sol::table tt_table = tt_avail.value();
		sector_grid = std::make_unique<tensor_sweep::SectorGrid>(*quad);
		tt_sched = std::make_unique<SweepScheduler>(mesh, *quad, bc_map, sector_grid->sets);
		tt_kernel = std::make_unique<tensor_sweep::TTSectorKernel>(
			fes, *quad, Linv.GetLocalMatrices(), *tt_sched, *sector_grid);
		// tolerances (relative): cross_tolerance for DMRG cross (CROSS) and its SVD
		// truncation; round_tolerance (default: cross_tolerance) for the TT-SVD of
		// every element tensor, the "TT tolerance" of the study
		tt_kernel->cross_tolerance = tt_table["cross_tolerance"].get_or(1e-8);
		tt_kernel->round_tolerance = tt_table["round_tolerance"].get_or(tt_kernel->cross_tolerance);
		// the driver's negative flux fixup is applied to every dense local solve of the
		// tensor sweep before the node is compressed, as in the dense sweep
		if (nff) tt_kernel->fixup = &static_cast<const NegativeFluxFixupOperator&>(*nff);
		// clamp of the inputs read from compressed tensors, the inflow traces and the
		// lean time source (see TTSectorKernel::clamp): "zero" (default with a fixup)
		// clips them, "zero and rebalance" also restores the unclipped element
		// balance, "none" (default without a fixup) leaves them as they are.
		// "zero" is the default because the rebalance is ill conditioned where it
		// matters: in cold cells and at fronts the unclipped balance is noise and
		// near zero, and scaling to it removed real inflow (lattice scan, tt 1e-4:
		// T error 4e-2 vs 2.7e-4 with "zero"), while the energy "zero" adds was
		// <= 3e-9 of the element balance (scan windows, 2026-11-18).
		const std::string clamp_str = io::GetAndValidateOption<std::string>(tt_table, "clamp",
			{"none", "zero", "zero and rebalance"}, nff ? "zero" : "none", root);
		tt_kernel->clamp = (clamp_str == "zero") ? tensor_sweep::TTSectorKernel::CLAMP_ZERO
			: (clamp_str == "zero and rebalance") ? tensor_sweep::TTSectorKernel::CLAMP_ZERO_AND_REBALANCE
			: tensor_sweep::TTSectorKernel::CLAMP_NONE;
		// node solve method: "full" (every fiber solved densely, then TT-SVD) or
		// "cross" (sampled by DMRG cross); normalize_groups: see the header comment
		const std::string method = tt_table["method"].get_or(std::string("full"));
		MFEM_VERIFY(method == "full" or method == "cross", "tensor_sweep.method must be full or cross");
		tt_kernel->method = (method == "full") ? tensor_sweep::TTSectorKernel::FULL : tensor_sweep::TTSectorKernel::CROSS;
		tt_kernel->normalize_groups = tt_table["normalize_groups"].get_or(false);
		// group norms of each sweep: "accumulate" (default) sums the squares of the dense
		// local solutions during the sweep (one reduction of 2G values with the right hand
		// side norms); "contract" computes them from the cores of every element tensor
		// after the sweep (the previous method). TT_GROUP_NORMS_CHECK=1 computes both and
		// logs their largest relative difference (for testing).
		{
			const std::string gn = tt_table["group_norms"].get_or(std::string("accumulate"));
			MFEM_VERIFY(gn == "accumulate" or gn == "contract", "tensor_sweep.group_norms must be accumulate or contract");
			tt_kernel->accumulate_group_norms = (gn == "accumulate");
		}
		// backward Euler: every element system gets tau TimeMass, tau = 1/(c dt);
		// updated with the time step (end of step and retry)
		tt_kernel->time_dependent = true;
		tt_kernel->time_absorption = 1.0/time_step/constants::SpeedOfLight;
		// source of the tensor sweep: the true right hand side divided by the group
		// scale s_g (the kernel solves for psi_g / s_g). delta (clipped time source,
		// lean mode only) is scaled the same way, so the kernel's rebalance works in
		// its own units.
		//   e, a, g  element, angle (quadrature index) and group requested by the kernel
		//   rhs      out: N_p values in element dof order, rhs_true / s_g (rhs is
		//            already sized by the kernel in the dense path; LeanRhs resizes it)
		//   delta    optional clipping increase (lean only), scaled by 1 / s_g
		// Dense path: rhs_true is read from tt_rhs (psi layout), which Sweep points at
		// the vector being swept (emission + psi0). Side effect: adds ||rhs_true||^2
		// of this call to tt_rhs_sums[thread](g), from which Sweep gets the right hand
		// side group norms of a FULL sweep. Called concurrently from OpenMP threads.
		auto TTSource = [&](int e, int a, int g, mfem::Vector &rhs, double *delta) {
			if (tt_lean) LeanRhs(e, a, g, rhs, delta);
			else {
				ConstTransportVectorView view(tt_rhs, psi_ext);
				thread_local mfem::Array<int> dofs;
				fes.GetElementDofs(e, dofs);
				for (int i=0; i<dofs.Size(); i++) rhs(i) = view(g, a, dofs[i]);
			}
			// plain loop, mfem::Vector arithmetic has per call overhead at N_p = 4
			double *r = rhs.GetData(), sum = 0.0;
			const double scale = 1.0 / tt_group_scale(g);
			for (int i=0; i<rhs.Size(); i++) {
				sum += r[i] * r[i];
				r[i] *= scale;
			}
			if (delta) *delta *= scale;
			tt_rhs_sums[omp_get_thread_num()](g) += sum;
		};
		// TTSource is local to this block, so the callbacks, which outlive it, hold
		// copies of it (by value); TTSource itself only refers to objects of main
		tt_kernel->source = [TTSource](int e, int a, int g, mfem::Vector &rhs) { TTSource(e, a, g, rhs, nullptr); };
		// the clipped variant reports the time source's clipping (lean mode reads the
		// previous step's tensors; otherwise the time source is the dense psi0)
		if (tt_lean)
			tt_kernel->source_clipped = [TTSource](int e, int a, int g, mfem::Vector &rhs, double &delta) {
				double d = 0.0;
				TTSource(e, a, g, rhs, &d);
				delta += d;
			};
		// echo the effective tensor sweep settings in the YAML log; "sectors" is
		// the number of angular sectors (quadrants in 2D) of the quadrature
		out << YAML::Key << "tensor sweep" << YAML::Value << YAML::BeginMap;
			out << YAML::Key << "method" << YAML::Value << method;
			out << YAML::Key << "normalize groups" << YAML::Value << tt_kernel->normalize_groups;
			out << YAML::Key << "group norms" << YAML::Value << (tt_kernel->accumulate_group_norms ? "accumulate" : "contract");
			out << YAML::Key << "clamp" << YAML::Value << clamp_str;
			out << YAML::Key << "cross tolerance" << YAML::Value << tt_kernel->cross_tolerance;
			out << YAML::Key << "round tolerance" << YAML::Value << tt_kernel->round_tolerance;
			out << YAML::Key << "sectors" << YAML::Value << sector_grid->sets.size();
		out << YAML::EndMap;
	}
	MemCheckpoint("after tensor sweep setup");
	// in place sweep psi <- Linv psi, dense or tensor
	// with tensor_sweep.compare = true, also sweeps densely and logs the difference
	const bool tt_compare = tt_avail and tt_avail.value()["compare"].get_or(false);
	// with tensor_sweep.contract = true, moments and SMM closures are contracted from
	// the element tensors; without compare psi is never expanded (tt_lean)
	const bool tt_contract = tt_avail and tt_avail.value()["contract"].get_or(false);
	// tensor_sweep.clip_moments (default true): set negative group energy densities
	// (zeroth moments) contracted from the tensors to zero before the LO solve. The
	// truncation leaves negative noise in cold cells, which pushed the LO energy
	// balance into failed local Newton solves and E floors at loose tolerance, made
	// the fixed point map discontinuous and stalled the outer iteration (hohlraum
	// 1e-4: steps accepted at residual 1e-2, errors up to 2e-3). The moments were the
	// one read path from the tensors the clamp did not cover; with the clip, no step
	// stalls. At 1e-6 the clip changes the
	// solution by ~2e-10. Conservation is carried by the LO equations; the clip only
	// changes the HO moments entering the closure, by the truncation noise.
	const bool tt_clip_moments = tt_avail and tt_avail.value()["clip_moments"].get_or(true);
	if (tt_avail) out << YAML::Key << "tensor sweep clip moments" << YAML::Value << tt_clip_moments;
	// expand the tensor solution into the dense psi layout
	//   v  out: psi_size vector in the TransportVectorView layout (g, a, dof), in
	//      true units: the kernel's scaled group g times tt_true_scale(g)
	// Requires a completed tensor sweep and a psi sized v (not available in tt_lean,
	// where psi is empty). Local, no MPI.
	auto ExpandTT = [&](mfem::Vector &v) {
		tt_kernel->ToDense(v);
		TransportVectorView view(v.GetData(), psi_ext);
		for (int g=0; g<G; g++)
			for (int a=0; a<Nomega; a++)
				for (int i=0; i<fes.GetVSize(); i++) view(g,a,i) *= tt_true_scale(g);
	};
	double tt_error = 0.0;
	int tt_worst_group = 0;
	// accumulates the time spent in diagnostics (comparisons, errors, balance,
	// output) during a time step, so that it can be excluded from the solve time.
	// Diagnostic blocks are bracketed by diag_timer.Start() and Stop() and must not nest.
	mfem::StopWatch diag_timer;
	double tt_dense_sweep_time = 0.0; // time of the dense comparison sweep (compare = true)
	// One HO transport solve psi = L^{-1} q, in place.
	//   v  in: the dense right hand side q in the psi layout (emission + psi0);
	//         empty in tt_lean (the kernel evaluates q per element via LeanRhs)
	//      out: the solution psi, unless tt_contract (then the solution lives only in
	//         the element tensors, true psi_g = tt_true_scale(g) * tensor group g;
	//         v is overwritten only when compare also expands it)
	// Without a tensor sweep: allium's dense sweep Linv.Mult(v, v).
	// With a tensor sweep:
	//   - normalize_groups (FULL): one sweep, no group scaling;
	//   - otherwise group scaling: the kernel solves for psi_g / s_g with
	//     s_g = tt_group_scale(g), an estimate of ||psi_g|| (previous sweep's solution
	//     norms, or an infinite medium estimate on the first sweep), repeated up to 3
	//     passes while the scaled solution norms ||psi_g|| / s_g of the groups spread
	//     by more than a factor 10.
	//   - compare: also sweeps densely (timed as a diagnostic) and sets tt_error,
	//     the largest relative l2 error over groups, and tt_worst_group.
	// Side effects: sets tt_group_scale, tt_true_scale, tt_solution_norms (kept for
	// the next call), tt_passes, tt_rhs (pointer into a local vector, valid only
	// during the call), tt_rhs_sums, tt_dense_sweep_time; the kernel's tensors.
	// Collective: sweeps exchange ghost data and the norms are MPI_Allreduce'd, so
	// every rank must call it.
	auto Sweep = [&](mfem::Vector &v) {
		if (!tt_kernel) { Linv.Mult(v, v); return; }
		mfem::Vector dense;
		// compare: dense reference sweep of the same right hand side first (v is
		// still q here), timed separately and counted as diagnostics
		if (tt_compare) {
			diag_timer.Start();
			mfem::StopWatch dense_timer;
			dense_timer.Start();
			dense.SetSize(v.Size());
			Linv.Mult(v, dense);
			tt_dense_sweep_time = dense_timer.RealTime();
			diag_timer.Stop();
		}
		// global l2 norm of each group of w
		// (w: dense psi layout; norms: out, size G; collective MPI_Allreduce)
		auto GroupNorms = [&](const mfem::Vector &w, mfem::Vector &norms) {
			ConstTransportVectorView view(w.GetData(), psi_ext);
			norms.SetSize(G);
			norms = 0.0;
			for (int g=0; g<G; g++)
				for (int a=0; a<Nomega; a++)
					for (int i=0; i<fes.GetVSize(); i++) norms(g) += view(g,a,i)*view(g,a,i);
			MPI_Allreduce(MPI_IN_PLACE, norms.GetData(), G, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
			for (int g=0; g<G; g++) norms(g) = std::sqrt(norms(g));
		};
		// The scale should be the norm of the solution group, which differs from the
		// right hand side norm by the group opacity. Use the previous solution norms,
		// an infinite medium estimate on the first sweep, and sweep again (at most 3
		// times) while the groups are badly scaled relative to each other.
		// A group with zero right hand side has zero solution, which the tensor only
		// reproduces to the tolerance relative to the other groups; set it exactly.
		mfem::Vector rhs, rhs_norms;
		if (tt_kernel->method == tensor_sweep::TTSectorKernel::FULL and tt_kernel->normalize_groups) {
			// FULL rounds every group relative to itself and keeps zero groups exactly
			// zero, so it needs no group scaling and one sweep
			tt_group_scale = 1.0;
			tt_true_scale = 1.0;
			if (!tt_lean) rhs = v;
			tt_rhs = rhs.GetData();
			tt_sched->Sweep(*tt_kernel);
			if (!tt_contract) ExpandTT(v);
			tt_passes = 1;
		} else {
			const bool full = tt_kernel->method == tensor_sweep::TTSectorKernel::FULL;
			// keep a copy of q: v may be overwritten by ExpandTT inside the pass loop,
			// and every pass sweeps the same q
			if (!tt_lean) rhs = v;
			// right hand side group norms (decide which groups are zero): CROSS needs a
			// separate pass; FULL accumulates them in TTSource during the sweep
			if (!full) {
				if (tt_lean) LeanRhsNorms(rhs_norms);
				else GroupNorms(rhs, rhs_norms);
			}
			if (tt_solution_norms.Size() == 0) {
				// first sweep: infinite medium estimate psi = rhs / (sigma_g + tau) per element,
				// with sigma_g the ratio of the opacity weighted to the plain mass sums
				const auto &mats = Linv.GetLocalMatrices();
				const double tau = tt_kernel->time_absorption;
				tt_solution_norms.SetSize(G);
				tt_solution_norms = 0.0;
				mfem::Vector r;
				mfem::Array<int> dofs;
				auto Sum = [](const mfem::DenseMatrix &A) { return mfem::Vector(A.GetData(), A.Height()*A.Width()).Sum(); };
				// ||psi_g||^2 ~ sum over (e, a) of ||rhs(e, a, g)||^2 / d_g(e)^2, with
				// d_g(e) = sum(Mass(g, e)) / sum(TimeMass(e)) + tau the element's
				// effective total opacity (TimeMass is the plain mass matrix)
				for (int e=0; e<fes.GetNE(); e++) {
					fes.GetElementDofs(e, dofs);
					const double m = Sum(mats.TimeMass(e));
					for (int g=0; g<G; g++) {
						const double d = Sum(mats.Mass(g, e)) / m + tau;
						for (int a=0; a<Nomega; a++) {
							if (tt_lean) LeanRhs(e, a, g, r);
							else {
								ConstTransportVectorView view(rhs.GetData(), psi_ext);
								r.SetSize(dofs.Size());
								for (int i=0; i<dofs.Size(); i++) r(i) = view(g, a, dofs[i]);
							}
							tt_solution_norms(g) += (r * r) / (d * d);
						}
					}
				}
				MPI_Allreduce(MPI_IN_PLACE, tt_solution_norms.GetData(), G, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
				for (int g=0; g<G; g++) tt_solution_norms(g) = std::sqrt(tt_solution_norms(g));
			}
			// accumulated group norms (FULL only, and only when the tensors are not
			// expanded anyway): taken from the kernel after each sweep
			const bool accumulate = full and tt_contract and tt_kernel->accumulate_group_norms;
			static const bool norms_check = [] { const char *c = std::getenv("TT_GROUP_NORMS_CHECK"); return c and std::string(c) == "1"; }();
			// group scaling passes: s_g from the current solution norm estimate (1 for
			// a zero norm), sweep, then update the norms from this sweep's solution
			for (int pass=0; pass<3; pass++) {
				for (int g=0; g<G; g++) tt_group_scale(g) = (tt_solution_norms(g) > 0) ? tt_solution_norms(g) : 1.0;
				// point TTSource at q (null data in lean mode, unused there) and zero the
				// per thread right hand side sums before the sweep
				tt_rhs = rhs.GetData();
				for (auto &sums : tt_rhs_sums) sums = 0.0;
				{ mfem::Vector discard; tt_kernel->TakeGroupSumSq(discard); } // clear the accumulators
				// the tensor sweep: calls TTSource for every requested (e, a, g) and
				// stores one compressed tensor per (element, sector) in the kernel
				tt_sched->Sweep(*tt_kernel);
				mfem::Vector sol_sumsq; // squared scaled group norms of this sweep (accumulate)
				if (full) {
					// one reduction of [rhs sums, solution sums] (2G values; G when not accumulating)
					mfem::Vector buf(accumulate ? 2*G : G);
					buf = 0.0;
					for (const auto &sums : tt_rhs_sums)
						for (int g=0; g<G; g++) buf(g) += sums(g);
					if (accumulate) {
						tt_kernel->TakeGroupSumSq(sol_sumsq);
						for (int g=0; g<G; g++) buf(G + g) = sol_sumsq(g);
					}
					MPI_Allreduce(MPI_IN_PLACE, buf.GetData(), buf.Size(), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
					rhs_norms.SetSize(G);
					for (int g=0; g<G; g++) rhs_norms(g) = std::sqrt(buf(g));
					if (accumulate)
						for (int g=0; g<G; g++) sol_sumsq(g) = buf(G + g);
				}
				// true scale of each tensor group: s_g, or 0 for a group with zero right
				// hand side, whose exact solution is zero (see the comment above)
				for (int g=0; g<G; g++) tt_true_scale(g) = (rhs_norms(g) > 0) ? tt_group_scale(g) : 0.0;
				// solution group norms of this sweep, in true units, by one of three
				// routes: accumulated during the sweep, contracted from the cores, or
				// from the expanded dense solution (non contract runs expand anyway)
				if (accumulate) {
					// the accumulated sums are in scaled units: true norm = s_g * sqrt(sum)
					tt_solution_norms.SetSize(G);
					for (int g=0; g<G; g++) tt_solution_norms(g) = tt_true_scale(g) * std::sqrt(sol_sumsq(g));
					if (norms_check) {
						// testing: compare with the norms contracted from the compressed tensors
						mfem::Vector contracted;
						tensor_sweep::GroupNorms(*tt_kernel, fes.GetNE(), sector_grid->sets.size(), tt_true_scale, contracted);
						double worst = 0.0;
						for (int g=0; g<G; g++)
							if (contracted(g) > 0) worst = std::max(worst, std::abs(tt_solution_norms(g) - contracted(g)) / contracted(g));
						if (root) std::cerr << "group norms check: max relative difference accumulate vs contract " << worst << std::endl;
					}
				} else if (tt_contract) {
					tensor_sweep::GroupNorms(*tt_kernel, fes.GetNE(), sector_grid->sets.size(), tt_true_scale, tt_solution_norms);
				} else {
					ExpandTT(v);
					GroupNorms(v, tt_solution_norms);
				}
				// the tolerances are relative, so only the spread of the ratios over the
				// groups matters: group g loses about log10(max ratio / ratio_g) digits
				double min_ratio = std::numeric_limits<double>::max(), max_ratio = 0.0;
				for (int g=0; g<G; g++) {
					if (rhs_norms(g) == 0) continue;
					const double ratio = tt_solution_norms(g) / tt_group_scale(g);
					min_ratio = std::min(min_ratio, ratio);
					max_ratio = std::max(max_ratio, ratio);
				}
				// accept the pass when the scaled norms agree to a factor 10 (at most one
				// digit lost in any group); otherwise sweep again with the new norms as s_g
				tt_passes = pass + 1;
				if (max_ratio <= 10.0*min_ratio) break;
		}
		}
		if (tt_compare) diag_timer.Start();
		// the dense comparison needs the expanded solution
		if (tt_contract and tt_compare) ExpandTT(v);
		if (tt_compare) {
			// largest relative error over groups, small groups can matter through
			// opacity weighted collapses
			// sums(2g) = ||psi_tt,g - psi_dense,g||^2, sums(2g+1) = ||psi_dense,g||^2,
			// reduced over ranks; tt_error = max_g sqrt(sums(2g) / sums(2g+1))
			ConstTransportVectorView d(dense.GetData(), psi_ext), t(v.GetData(), psi_ext);
			mfem::Vector sums(2*G);
			sums = 0.0;
			for (int g=0; g<G; g++) {
				for (int a=0; a<Nomega; a++) {
					for (int i=0; i<fes.GetVSize(); i++) {
						sums(2*g) += std::pow(t(g,a,i) - d(g,a,i), 2);
						sums(2*g+1) += std::pow(d(g,a,i), 2);
					}
				}
			}
			MPI_Allreduce(MPI_IN_PLACE, sums.GetData(), 2*G, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
			tt_error = 0.0;
			for (int g=0; g<G; g++) {
				if (sums(2*g+1) > 0 and std::sqrt(sums(2*g) / sums(2*g+1)) > tt_error) {
					tt_error = std::sqrt(sums(2*g) / sums(2*g+1));
					tt_worst_group = g;
				}
			}
			diag_timer.Stop();
		}
	};

	sol::table solver = lua["smm"];
	const auto lo_type = io::GetAndValidateOption<std::string>(solver, "type", {"ldg", "p1"}, root);
	const bool consistent = solver["consistent"].get_or(true);
	const auto opacity_int_type_str = io::GetAndValidateOption<std::string>(solver, "opacity_integration", 
		{"explicit", "outer", "inner"}, "explicit", root);
	OpacityIntegrationType opacity_int_type;
	if (opacity_int_type_str == "explicit") opacity_int_type = EXPLICIT;
	else if (opacity_int_type_str == "outer") opacity_int_type = OUTER;
	else if (opacity_int_type_str == "inner") opacity_int_type = INNER;
	// floor the LO radiation energy after each LO solve (on by default: without a
	// negative flux fixup the DG solution has large regions of negative E)
	const bool floor_radE_LO = solver["floor_E"].get_or(true);
	const bool reset_to_ho = solver["reset_to_ho"].get_or(false);
	const std::string sigmaF_type = io::GetAndValidateOption<std::string>(solver, "sigmaF_weight", 
		{"flux", "rosseland", "rosseland inv"}, "flux", root);
	const bool use_sigmaP = solver["use_sigmaP"].get_or(opacity_int_type != INNER);
	sol::table linear_solver_table = solver["solver"];
	sol::table ho_solver_table = solver["ho_solver"];
	sol::table lo_solver_table = solver["lo_solver"];
	sol::table meb_solver_table = solver["energy_balance_solver"];

	out << YAML::Key << "smm" << YAML::Value << YAML::BeginMap;
		out << YAML::Key << "type" << YAML::Value << lo_type;
		out << YAML::Key << "consistent" << YAML::Value << consistent;
		out << YAML::Key << "opacity integration" << YAML::Value << opacity_int_type_str;
		out << YAML::Key << "sigmaF weight" << YAML::Value << sigmaF_type;
		out << YAML::Key << "floor radE" << YAML::Value << floor_radE_LO;
		out << YAML::Key << "reset to ho" << YAML::Value << reset_to_ho;
		out << YAML::Key << "use sigma planck" << YAML::Value << use_sigmaP;

	// energy balance nonlinear form 
	// cv/dt + sigma B(T)
	mfem::ProductCoefficient Cvdt(1.0/time_step, heat_capacity); 
	DenseBlockDiagonalNonlinearForm meb_form(&fes);
	if (!use_sigmaP)
		meb_form.AddDomainIntegrator(
			new QuadratureLumpedNFIntegrator(new GrayPlanckEmissionNFI(energy_grid.Bounds(), total)));
	else
		meb_form.AddDomainIntegrator(new QuadratureLumpedNFIntegrator(new BlackBodyEmissionNFI(totalP)));
	meb_form.AddDomainIntegrator(new QuadratureLumpedNFIntegrator(new mfem::MassIntegrator(Cvdt)));

	// emission nonlinear form 
	// sigma_g B_g(T) 
	PlanckEmissionNFI planck_int(energy_grid.Bounds(), total);
	PlanckEmissionNonlinearForm emission_form(fes, phi_ext, planck_int, IsMassLumped(lump));

	// gray emission 
	DenseBlockDiagonalNonlinearForm gr_emission_form(&fes);
	if (!use_sigmaP)
		gr_emission_form.AddDomainIntegrator(
			new QuadratureLumpedNFIntegrator(new GrayPlanckEmissionNFI(energy_grid.Bounds(), total)));
	else
		gr_emission_form.AddDomainIntegrator(new QuadratureLumpedNFIntegrator(new BlackBodyEmissionNFI(totalP)));

	// sigmaE absorption mass matrix 
	// used in gray energy balance equation 
	// sigmaE is computed using HO MG energy density as weight function 
	mfem::BilinearForm Mtot_gray(&fes);
	if (IsMassLumped(lump))
		Mtot_gray.AddDomainIntegrator(new QuadratureLumpedIntegrator(new mfem::MassIntegrator(totalE)));
	else
		Mtot_gray.AddDomainIntegrator(new mfem::MassIntegrator(totalE));
	Mtot_gray.UsePrecomputedSparsity();
	Mtot_gray.Assemble(); 
	Mtot_gray.Finalize();

	// time mass matrix for LO energy density 
	mfem::ParBilinearForm Mtime_form_s(&fes);
	if (IsMassLumped(lump)) 
		Mtime_form_s.AddDomainIntegrator(new QuadratureLumpedIntegrator(new mfem::MassIntegrator));
	else
		Mtime_form_s.AddDomainIntegrator(new mfem::MassIntegrator);
	Mtime_form_s.Assemble(); 
	Mtime_form_s.Finalize();
	auto Mtime_s = std::unique_ptr<mfem::HypreParMatrix>(Mtime_form_s.ParallelAssemble());

	// time mass matrix for HO energy density 
	mfem::ParBilinearForm Mtime_form_v(&vfes);
	if (IsMassLumped(lump)) 
		Mtime_form_v.AddDomainIntegrator(new QuadratureLumpedIntegrator(new mfem::VectorMassIntegrator));
	else
		Mtime_form_v.AddDomainIntegrator(new mfem::MassIntegrator);
	Mtime_form_v.Assemble(); 
	Mtime_form_v.Finalize();
	auto Mtime_v = std::unique_ptr<mfem::HypreParMatrix>(Mtime_form_v.ParallelAssemble());

	// --- useful components of moment discretizations --- 
	mfem::Vector nor(dim); 
	nor = 0.0; nor(0) = 1.0; 
	const double alpha = ComputeAlpha(*quad, nor); 

	// solver for local dense matrices 
	// assume diagonal if mass lumped
	std::unique_ptr<mfem::Solver> local_mat_inv; 
	if (IsMassLumped(lump)) 
		local_mat_inv = std::make_unique<DiagonalDenseMatrixInverse>(); 
	else
		local_mat_inv = std::make_unique<mfem::DenseMatrixInverse>(); 

	// LO discretization, source, solver 
	std::unique_ptr<BlockMomentDiscretization> lo_disc;
	std::unique_ptr<mfem::Solver> lo_schur_solver, lo_solver;
	mfem::IterativeSolver *linear_it_solver = nullptr;
	std::unique_ptr<mfem::Operator> gr_source_op;
	std::unique_ptr<mfem::HypreBoomerAMG> amg;

	ProjectedCoefficient *first_moment_opac;
	if (sigmaF_type == "flux") first_moment_opac = &totalF;
	else if (sigmaF_type == "rosseland") first_moment_opac = &totalR;
	else if (sigmaF_type == "rosseland inv") first_moment_opac = &totalRinv;
	// source term 
	TransportVectorExtents psi_ext_gr(1, quad->Size(), fes.GetVSize());
	mfem::Vector source_vec_gr(TotalExtent(psi_ext_gr));
	source_vec_gr = tt_source_gr; // gray fixed source, from the sparse source
	if (lo_type == "ldg") {
		auto *ptr = new BlockLDGDiscretization(fes, vfes, *first_moment_opac, 
			totalE, bc_map, lump);
		ptr->SetAlpha(alpha);
		if (consistent)
			gr_source_op = std::make_unique<ConsistentLDGSMMOperator>(
				*ptr, *quad, psi_ext_gr, source_vec_gr);
		else
			gr_source_op = std::make_unique<IndependentBlockSMMOperator>(fes, vfes, *quad, energy_grid, 
				psi_ext_gr, source, inflow, alpha, bc_map, lump);			
		lo_disc.reset(ptr);

		lo_schur_solver.reset(io::CreateSolver(linear_solver_table, MPI_COMM_WORLD));
		lo_solver = std::make_unique<BlockMomentDiscretization::Solver>(vfes, *lo_schur_solver);

		linear_it_solver = dynamic_cast<mfem::IterativeSolver*>(lo_schur_solver.get());
		if (linear_it_solver) {
			amg = std::make_unique<mfem::HypreBoomerAMG>();
			amg->SetPrintLevel(0);
			linear_it_solver->SetPreconditioner(*amg);
		}
	}
	else if (lo_type == "p1") {
		auto *ptr = new P1Discretization(fes, vfes, *first_moment_opac, 
			totalE, bc_map, lump);
		ptr->SetAlpha(alpha);
		if (!consistent) MFEM_ABORT("only consistent supported for P1");
		gr_source_op = std::make_unique<ConsistentP1SMMOperator>(
			*ptr, *quad, psi_ext_gr, source_vec_gr);
		lo_disc.reset(ptr);

		lo_solver.reset(io::CreateSolver(linear_solver_table, MPI_COMM_WORLD));
	}
	lo_disc->SetScalarTimeAbsorption(1.0/constants::SpeedOfLight/time_step, *Mtime_s);
	lo_disc->SetVectorTimeAbsorption(1.0/constants::SpeedOfLight/time_step, *Mtime_v);

	// NOTE: product operator has temporary storage the size of 
	// one group of psi 
	mfem::ProductOperator source_op(gr_source_op.get(), &to_gray_op_psi, false, false);
	// SMM source contracted from the tensor solution
	std::unique_ptr<tensor_sweep::TTConsistentSMMSource> tt_smm;
	if (tt_contract) {
		MFEM_VERIFY(consistent, "tensor_sweep.contract requires the consistent SMM source");
		tt_smm = std::make_unique<tensor_sweep::TTConsistentSMMSource>(
			fes, vfes, *quad, psi_ext_gr, bc_map, source_vec_gr, alpha, lump, lo_type == "ldg");
	}

	// print solver info 
	out << YAML::Key << "linear solver" << YAML::Value << linear_solver_table;
	const auto ho_solver_opts = io::GetIterativeSolverOptions(ho_solver_table);
	// outer (HO) stopping test, see the outer loop:
	//   stop = "relative" (default): ||T_k - T_{k-1}|| / ||T_k|| < reltol, the fixed
	//     point residual of T = G(T) relative to the solution, and a stall exit when
	//     the best residual improved by less than stall_ratio over stall_its iterations;
	//     with aa_depth > 0 a stall first switches the step to Picard iterations
	//     ("anderson stalled, picard fallback"), and only a Picard stall ends the step;
	//   stop = "first_update": the original test, ||dT_k||/||dT_1|| + ||dE_k||/||dE_1||.
	// aa_depth > 0 enables Anderson acceleration of T (holo_anderson.hpp), mixing aa_beta.
	const std::string ho_stop = io::GetAndValidateOption<std::string>(ho_solver_table, "stop",
		{"relative", "first_update"}, "relative", root);
	const bool ho_relative = ho_stop == "relative";
	// stall window: 3 iterations (one AA window, then one Picard window after the
	// fallback). Outer iteration histories show AA falling
	// geometrically to the TT truncation floor and then wandering, so a longer
	// window (5) only spent iterations at the floor: 3 gave fewer outer iterations
	// and lower accepted residuals than 5, and identical results without stalls.
	const int ho_stall_its = ho_solver_table["stall_its"].get_or(3);
	const double ho_stall_ratio = ho_solver_table["stall_ratio"].get_or(0.01);
	// write the outer residual of every iteration to the per step log ("outer history")
	const bool ho_log_history = ho_solver_table["log_history"].get_or(true);
	// time step retry: a step that ends without converging (Picard stall or max_iter)
	// with outer residual above retry_tol is redone from the start of step state with
	// dt/2, up to retry_max times (dt/2, dt/4, ...); further sub steps then cover the
	// rest of the original step, so the time grid matches a run without retries, and
	// the original dt resumes. retry_tol = 0 disables it. Lean TT only (the start of
	// step state is x and the previous step's tensors; dense and non lean runs transform psi0 in
	// place at the start of the step, so they log "time step not converged, no retry").
	const double ho_retry_tol = ho_solver_table["retry_tol"].get_or(1e-3);
	// one halving: with the moment clip the retry is a safety net; three halvings
	// cost up to 3x per step where the stall did not depend on dt (2026-11-22)
	const int ho_retry_max = ho_solver_table["retry_max"].get_or(1);
	const int aa_depth = ho_solver_table["aa_depth"].get_or(0);
	const double aa_beta = ho_solver_table["aa_beta"].get_or(1.0);
	// local change limiter of the accelerated temperature (HoloAnderson): each dof
	// must stay within a factor 1 + aa_max_change of the Picard and current values;
	// 0 disables it
	const double aa_max_change = ho_solver_table["aa_max_change"].get_or(0.5);
	if (aa_depth > 0 and !ho_relative) MFEM_ABORT("aa_depth > 0 requires ho_solver.stop = \"relative\"");
	// write the effective values back so the YAML log echoes every setting
	ho_solver_table["stop"] = ho_stop;
	ho_solver_table["stall_its"] = ho_stall_its;
	ho_solver_table["stall_ratio"] = ho_stall_ratio;
	ho_solver_table["log_history"] = ho_log_history;
	ho_solver_table["retry_tol"] = ho_retry_tol;
	ho_solver_table["retry_max"] = ho_retry_max;
	ho_solver_table["aa_depth"] = aa_depth;
	ho_solver_table["aa_beta"] = aa_beta;
	ho_solver_table["aa_max_change"] = aa_max_change;
	out << YAML::Key << "ho solver" << YAML::Value << ho_solver_table;
	const auto lo_solver_opts = io::GetIterativeSolverOptions(lo_solver_table);
	// inner (LO) stopping test: "relative" (default) ||dT||/||T|| + ||dE||/||E||, or
	// the original "first_update" ||dT_k||/||dT_1|| + ||dE_k||/||dE_1||
	const std::string lo_stop = io::GetAndValidateOption<std::string>(lo_solver_table, "stop",
		{"relative", "first_update"}, "relative", root);
	const bool lo_relative = lo_stop == "relative";
	lo_solver_table["stop"] = lo_stop;
	out << YAML::Key << "lo solver" << YAML::Value << lo_solver_table;
	// Anderson acceleration of the outer iteration in T (depth 0: off); reset at
	// the start of every time step
	HoloAnderson anderson(aa_depth, aa_beta, MPI_COMM_WORLD, aa_max_change);

	// solution vector for LO system 
	// ordered as [F,E] 
	const auto &lo_offsets = lo_disc->GetOffsets(); 
	mfem::BlockVector moments(x, offsets[SolutionIndex::RADF], lo_offsets);
	mfem::BlockVector moments0(x0, offsets[SolutionIndex::RADF], lo_offsets);

	// solver for low order system 
	auto linear_solver = std::unique_ptr<mfem::Solver>(
		io::CreateSolver(linear_solver_table, MPI_COMM_WORLD));

	// --- solver for energy balance equation --- 
	// local_meb_solver is applied on each element independently 
	// by meb_solver 
	EnergyBalanceNewtonSolver local_meb_solver;
	io::SetIterativeSolverOptions(meb_solver_table, local_meb_solver);
	local_meb_solver.SetPreconditioner(*local_mat_inv);
	DenseBlockDiagonalNonlinearSolver meb_solver(local_meb_solver);
	meb_solver.SetOperator(meb_form); // solves meb_form = (cv/dt + B(.))T 
	out << YAML::Key << "meb solver" << YAML::Value << meb_solver_table;

	// multigroup component of opacity correction: sum_g sigma_g F_g 
	mfem::LinearForm opac_corr_form_ho(&vfes);
	MatrixTransposeVectorProductCoefficient opac_corr_coef_ho(Fnu_coef, total);
	if (IsMassLumped(lump))
		opac_corr_form_ho.AddDomainIntegrator(
			new QuadratureLumpedLFIntegrator(new mfem::VectorDomainLFIntegrator(opac_corr_coef_ho)));
	else 
		opac_corr_form_ho.AddDomainIntegrator(new mfem::VectorDomainLFIntegrator(opac_corr_coef_ho));

	// gray component of opacity correction: bar(sigma) bar(F) 
	mfem::LinearForm opac_corr_form_lo(&vfes);
	mfem::ScalarVectorProductCoefficient opac_corr_coef_lo(lo_disc->GetTotal(), Fho_coef);
	if (IsMassLumped(lump))
		opac_corr_form_lo.AddDomainIntegrator(
			new QuadratureLumpedLFIntegrator(new mfem::VectorDomainLFIntegrator(opac_corr_coef_lo)));
	else
		opac_corr_form_lo.AddDomainIntegrator(new mfem::VectorDomainLFIntegrator(opac_corr_coef_lo));

		out << YAML::EndMap; // end smm output 
	out << YAML::EndMap; // end driver output 

	// --- configure outputs --- 
	mfem::ParGridFunction cvgf(&fes0); cvgf.ProjectCoefficient(heat_capacity); 
	mfem::ParGridFunction density_gf(&fes0); density_gf.ProjectCoefficient(density); 
	mfem::ParGridFunction partition(&fes0); partition = rank; 
	sol::optional<sol::table> output_avail = lua["output"]; 
	std::vector<std::unique_ptr<mfem::DataCollection>> dcs;
	std::unique_ptr<TracerDataCollection> tracer_dc; 
	std::unique_ptr<RestartWriter> restart_dc;
	int output_freq, restart_freq;
	std::deque<double> write_times;
	std::string diag_root; // directory of the per step and per sweep diagnostics files
	// write at the visualization times; with visualization.type = {} only the
	// diagnostics fields_<n>.csv are written
	bool viz_writes = false;
	if (output_avail) {
		out << YAML::Key << "output" << YAML::Value << YAML::BeginMap;
		sol::table output = output_avail.value();
		const std::string output_root = output["root"];
		if (output_root == "" and root) MFEM_ABORT("must supply output root");
		diag_root = output_root;
		out << YAML::Key << "root" << YAML::Value << io::ResolveRelativePath(output_root); 
		sol::optional<sol::table> viz_avail = output["visualization"];
		if (viz_avail) {
			viz_writes = true;
			sol::table viz = viz_avail.value();
			sol::object type_obj = viz["type"];
			std::vector<std::string> types; 
			if (type_obj.get_type() == sol::type::string) {
				types.emplace_back(type_obj.as<std::string>());
			} else if (type_obj.get_type() == sol::type::table) {
				sol::table types_table = type_obj.as<sol::table>();
				types.resize(types_table.size());
				for (int i=0; i<types.size(); i++) {
					types[i] = types_table[i+1];
				}
			}

			output_freq = viz["frequency"].get_or(std::numeric_limits<int>::max()); 
			const int precision = viz["precision"].get_or(16); 
			const bool restart_mode = viz["restart_mode"].get_or(false) and restart_table_avail;
			for (const auto &type : types) {
				auto *dc = io::CreateDataCollection(type, output_root, mesh, root);
				dc->SetPrecision(precision); 
				dc->RegisterField("E", &E); 
				dc->RegisterField("Epw", &Epw);
				dc->RegisterField("Eho", &Enu);
				dc->RegisterField("F", &F);
				dc->RegisterField("Fho", &Fho);
				dc->RegisterField("T", &T); 
				dc->RegisterField("Trad", &Trad);
				dc->RegisterField("Tpw", &Tpw); 
				dc->RegisterField("sigmaR", &totalR.GetGridFunction()); 
				dc->RegisterField("sigmaE", &totalE.GetGridFunction());
				dc->RegisterField("sigmaP", &totalP.GetGridFunction());
				dc->RegisterField("sigmaP2", &totalP2.GetGridFunction());
				dc->RegisterField("sigmaRinv", &totalRinv.GetGridFunction());
				dc->RegisterField("total", &total.GetGridFunction());
				dc->RegisterField("cv", &cvgf); 
				dc->RegisterField("density", &density_gf); 
				dc->RegisterField("partition", &partition); 
				// paraview has a "restart mode" 
				// that allows continuing the same output after a restart 
				if (restart_mode) {
					auto *paraview = dynamic_cast<mfem::ParaViewDataCollection*>(dc);
					if (paraview)
						paraview->UseRestartMode(true);
					// else
					// 	if (root) MFEM_ABORT("restart mode supported for paraview only");
				}

				// only save initial condition if restart mode is off 
				else {
					dc->SetCycle(output_cycle); dc->SetTime(time); dc->SetTimeStep(time_step); 
					E *= 1.0/constants::SpeedOfLight;
					Enu *= 1.0/constants::SpeedOfLight;
					dc->Save(); 
					E *= constants::SpeedOfLight;
					Enu *= constants::SpeedOfLight;
				}

				dcs.emplace_back(dc);
			}

			sol::optional<sol::table> times_avail = viz["times"];
			if (times_avail) {
				sol::table times = times_avail.value();
				for (int i=1; i<=times.size(); i++) {
					if ((double)times[i] >= time)
						write_times.push_back(times[i]);
				}
			}

			out << YAML::Key << "visualization" << YAML::Value << YAML::BeginMap; 
				out << YAML::Key << "type" << YAML::Value;
				if (types.size()==1) out << types[0];
				else {
					out << YAML::Flow << YAML::BeginSeq;
					for (const auto &type : types) {
						out << type;
					}
					out << YAML::EndSeq;
				}
				out << YAML::Key << "frequency" << YAML::Value << output_freq; 
				out << YAML::Key << "precision" << YAML::Value << precision; 
				out << YAML::Key << "restart mode" << YAML::Value << restart_mode;
			if (write_times.size()) {
				out << YAML::Key << "write times" << YAML::Value << YAML::BeginSeq; 
				for (const auto &time : write_times) {
					out << time;
				}
				out << YAML::EndSeq;
			}
			out << YAML::EndMap; 
		} 

		sol::optional<sol::table> tracer_avail = output["tracer"]; 
		if (tracer_avail) {
			sol::table tracer = tracer_avail.value(); 
			sol::table locations = tracer["locations"]; 
			auto ntracers = locations.size(); 
			mfem::DenseMatrix pts(dim, ntracers); 
			for (int i=0; i<ntracers; i++) {
				sol::table tracer_pts = locations[i+1]; 
				for (int d=0; d<tracer_pts.size(); d++) {
					pts(d,i) = tracer_pts[d+1]; 
				}
			}
			const auto prefix = tracer["prefix"].get_or(std::string("tracer")); 
			const int precision = tracer["precision"].get_or(16); 
			const bool restart_mode = tracer["restart_mode"].get_or(false) and restart_table_avail;
			tracer_dc = std::make_unique<TracerDataCollection>(prefix, mesh, pts); 
			tracer_dc->SetPrefixPath(output_root); 
			tracer_dc->SetPrecision(precision); 
			tracer_dc->RegisterField("E", &E); 
			tracer_dc->RegisterField("F", &F);
			tracer_dc->RegisterField("T", &T); 
			tracer_dc->RegisterField("Tpwc", &Tpw); 
			tracer_dc->RegisterField("sigmaR", &totalR.GetGridFunction()); 
			tracer_dc->RegisterField("sigmaE", &totalE.GetGridFunction());
			tracer_dc->RegisterField("sigmaP", &totalP.GetGridFunction());
			tracer_dc->RegisterField("cv", &cvgf); 
			tracer_dc->RegisterField("density", &density_gf); 
			if (restart_mode)
				tracer_dc->UseRestartMode(true);
			else {
				tracer_dc->SetCycle(cycle); tracer_dc->SetTime(time); tracer_dc->SetTimeStep(time_step); 
				tracer_dc->Save(); 
			}

			out << YAML::Key << "tracer" << YAML::Value << YAML::BeginMap; 
				out << YAML::Key << "prefix" << YAML::Value << prefix; 
				out << YAML::Key << "precision" << YAML::Value << precision; 
				out << YAML::Key << "restart mode" << YAML::Value << restart_mode;
				out << YAML::Key << "locations" << YAML::Value << YAML::BeginSeq; 
				for (int i=0; i<ntracers; i++) {
					sol::table tracer_pts = locations[i+1]; 
					out << YAML::Flow << YAML::BeginSeq;  
					for (int d=0; d<tracer_pts.size(); d++) {
						out << (double)tracer_pts[d+1]; 
					}
					out << YAML::EndSeq; 
				}
				out << YAML::EndSeq; 
			out << YAML::EndMap; 
		}

		sol::optional<sol::table> restart_avail = output["restart"]; 
		if (restart_avail) {
			sol::table restart = restart_avail.value(); 
			auto restart_keep = restart["num_restarts"].get_or(2);
			restart_freq = restart["frequency"].get_or(std::numeric_limits<int>::max());
			std::string restart_root = restart["prefix"].get_or(std::string("restart"));
			restart_dc = std::make_unique<RestartWriter>(MPI_COMM_WORLD, output_root + "/" + restart_root);
			restart_dc->SetNumRestartFiles(restart_keep);

			out << YAML::Key << "restart" << YAML::Value << YAML::BeginMap; 
				out << YAML::Key << "prefix" << YAML::Value << restart_root;
				out << YAML::Key << "num restarts" << YAML::Value << restart_keep;
				out << YAML::Key << "frequency" << YAML::Value << restart_freq;
			out << YAML::EndMap;
		}
		out << YAML::EndMap; // end output map
	}

	// ComputeBalance contracted from the element tensors (tt_lean): absorption and
	// leakage of the current solution against emission, fixed and time sources
	//
	// Returns |loss - gain| / gain on root (other ranks: undefined, as
	// ComputeBalance; only root logs it), with
	//   loss = sum_e w-weighted 1^T (sigma_g M + tau TimeMass) psi  (absorption,
	//          including the time absorption) + outflow through the boundary faces
	//   gain = 1^T emission_form T + fixed source total + 1^T tau TimeMass psi_prev
	// all in the true units of the transport right hand side, where psi_prev is
	// tt_prev (previous step's tensors) or the isotropic tt_prev_iso on the first step.
	// Assumptions: tt_lean, a completed sweep, T the current temperature.
	// Collective: MPI_Reduce to root. Reads only; no state is modified.
	auto LeanBalance = [&]() {
		const auto &mats = Linv.GetLocalMatrices();
		const auto &grid = *sector_grid;
		const int S = grid.sets.size();
		const double tau = tt_kernel->time_absorption;
		std::vector<double> l, t;
		mfem::Vector ones, colsum, vals;
		// sum over a, g, i of w_a (1^T M_g(e) psi_g(a))_i for the tensors of element e
		//   tts        element tensors, index e*S + s (current: tt_kernel->Tensors(),
		//              previous step: tt_prev)
		//   scale      true scale of each tensor group (psi_g = scale(g) * group g)
		//   e          local element index
		//   time_only  true: M_g = tau TimeMass(e) (time source of the previous step);
		//              false: M_g = tau TimeMass(e) + Mass(g, e) (total absorption,
		//              opacity weighted mass plus time absorption)
		// Returns the element's contribution (local, no MPI). Uses the l, t, ones,
		// colsum, vals work vectors of LeanBalance (not thread safe).
		auto Absorbed = [&](const std::vector<tensor_sweep::ElementTT> &tts, const mfem::Vector &scale,
			int e, bool time_only) {
			double sum = 0.0;
			for (int s=0; s<S; s++) {
				const auto &tt = tts[e*S + s];
				// angular quadrature first: l = sum_a w_a (azimuth core x polar core),
				// a row vector over the rank between the polar and dof cores; then
				// t(j, c) = l C2(:, j, :), the angle integrated tensor over (dof, rank)
				tensor_sweep::WeightedLeft(tt, grid, *quad, s, [](int) { return 1.0; }, l);
				tensor_sweep::ContractDof(tt, l, t);
				const auto &c3 = tt.cores[tensor_sweep::group];
				const std::size_t r3 = c3.sizes(0), np = t.size() / r3;
				vals.SetSize(np);
				for (int g=0; g<G; g++) {
					// vals(j) = scale(g) * sum_c t(j, c) C3(c, g, 0): the angle integrated
					// true psi_g at dof j of this sector
					for (std::size_t j=0; j<np; j++) {
						double v = 0.0;
						for (std::size_t c=0; c<r3; c++) v += t[j*r3 + c] * c3({c, std::size_t(g), 0});
						vals(j) = scale(g) * v;
					}
					// 1^T M vals = colsum(M) . vals, with M the absorption matrix of g
					mfem::DenseMatrix M(mats.TimeMass(e));
					M *= tau;
					if (!time_only) M += mats.Mass(g, e);
					ones.SetSize(np);
					ones = 1.0;
					colsum.SetSize(np);
					M.MultTranspose(ones, colsum);
					sum += colsum * vals;
				}
			}
			return sum;
		};
		// local[0]: losses (absorption + time absorption + outflow), local[1]: gains
		double local[2] = {0.0, 0.0};
		for (int e=0; e<fes.GetNE(); e++) local[0] += Absorbed(tt_kernel->Tensors(), tt_true_scale, e, false);
		// leakage through the boundary faces: per sector, weight each angle by its
		// outflow cosine max(Omega.n, 0) (inflow angles get 0, their inflow is part of
		// the fixed source), sum the groups with their true scales (GrayValues), and
		// integrate over the face with the column sums of the face matrix
		mfem::Vector nor(dim);
		for (int bf=0; bf<mesh.GetNBE(); bf++) {
			// face f, its (only) adjacent local element e and outward normal, and the
			// face mass matrix of side 0 (the element's own trace)
			const auto f = mesh.GetBdrElementFaceIndex(bf);
			int e, info;
			mesh.GetBdrElementAdjacentElement(bf, e, info);
			tt_sched->OutwardNormal(f, 0, nor);
			const auto &Mf = mats.Face(f, 0, 0);
			for (int s=0; s<S; s++) {
				const auto &tt = tt_kernel->Tensor(e, s);
				tensor_sweep::WeightedLeft(tt, grid, *quad, s, [&](int a) {
					const double dot = quad->GetOmega(a) * nor;
					return dot >= 0 ? dot : 0.0;
				}, l);
				tensor_sweep::GrayValues(tt, tt_true_scale, l, vals);
				ones.SetSize(vals.Size());
				ones = 1.0;
				colsum.SetSize(vals.Size());
				Mf.MultTranspose(ones, colsum);
				local[0] += colsum * vals;
			}
		}
		// gains: emission at the current T (as ComputeBalance) and the fixed source
		mfem::Vector tmp(emission_form.Height());
		emission_form.Mult(T, tmp);
		local[1] = tmp.Sum();
		if (root) local[1] += tt_source.total; // already a global sum
		// time source tau TimeMass psi_prev: from the previous step's tensors, or on
		// the first step from the isotropic initial psi_g (angle integral =
		// SumWeights times the isotropic value)
		mfem::Array<int> dofs;
		for (int e=0; e<fes.GetNE(); e++) {
			if (!tt_prev.empty()) { local[1] += Absorbed(tt_prev, tt_prev_scale, e, true); continue; }
			ConstMomentVectorView iso(tt_prev_iso.GetData(), phi_ext);
			fes.GetElementDofs(e, dofs);
			vals.SetSize(dofs.Size());
			colsum.SetSize(dofs.Size());
			ones.SetSize(dofs.Size());
			ones = 1.0;
			mats.TimeMass(e).MultTranspose(ones, colsum);
			for (int g=0; g<G; g++) {
				for (int i=0; i<dofs.Size(); i++) vals(i) = iso(g, 0, dofs[i]);
				local[1] += quad->SumWeights() * tau * (colsum * vals);
			}
		}
		// relative imbalance on root (global is uninitialized on other ranks)
		double global[2];
		MPI_Reduce(local, global, 2, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
		return std::fabs(global[0] - global[1]) / global[1];
	};

	// working vectors for moment algorithm
	mfem::Vector em_source(fes.GetVSize()*G), em_source_gr(fes.GetVSize()), abs_source(fes.GetVSize());
	mfem::BlockVector smm_source(lo_disc->GetOffsets()), lo_source(lo_disc->GetOffsets());
	DenseBlockDiagonalOperator dB_dBt_inv(fes);

	GrayOpacityManager gray_opac_manager(totalE, *first_moment_opac, totalP, Mtot_gray, use_sigmaP);

	// --- diagnostics files ---
	// With an output root, root writes to <root>/diagnostics/
	//   steps.csv   one row per time step: solve and diagnostics wall time, sweep
	//               timings, peak and current memory, TT storage, accuracy measures
	//   sweeps.csv  one row per transport sweep: wall time, TT rank and storage
	//   fields_<n>.csv  element averages of T, E and the group energy densities
	//               E_g (HO) at every visualization write, sorted by element center
	//   fields.csv  cycle and time of each fields_<n>.csv
	//   groups.csv  group bounds
	// Times exclude the diagnostics (dense comparison, errors, balance, output).
	//
	// steps.csv columns (times in seconds, max over ranks unless noted; memory in
	// bytes; -1 marks a quantity not computed in this run):
	//   cycle, time [s], dt [s]     cycle number after the step, simulation time at the
	//                               end of the step, the dt the step was taken with
	//   outer                       outer (HOLO) iterations of the step (last attempt
	//                               if the step was retried)
	//   inner_total, linear_total   LO iterations and linear solver iterations, summed
	//                               over the outer iterations (last attempt)
	//   sweeps, tt_passes           transport solves of the step, and the tensor
	//                               sweeps they took (group scaling passes, summed);
	//                               both include the solves of retried attempts
	//   step_time, solve_time, diag_time  wall time of the step on root, and the
	//                               max over ranks of its non diagnostic and
	//                               diagnostic parts
	//   sweep_time, sweep_time_min, sweep_time_max  sum, min and max over the
	//                               transport solves of the step
	//   tt_moments_time, smm_source_time, lo_time, opacity_time  phase times
	//                               (TimingLog "tt moments", "SMM source", "lo", "opacity")
	//   dense_sweep_time            dense comparison sweeps (compare = true)
	//   peak_rss_max, peak_rss_sum  peak RSS of the step (PeakRSS), max / sum over ranks
	//   rss_max, rss_sum            RSS at the end of the step, max / sum over ranks
	//   run_peak_rss_max            running max of peak_rss_max over the run
	//   tt_entries, tt_prev_entries stored TT entries (all ranks) of the current
	//                               tensors and of tt_prev, the copy kept as the next
	//                               step's time source (lean only, else 0; it is
	//                               taken just before, so it equals tt_entries)
	//   dense_entries               entries of the dense psi, NE * N_p * Nomega * G
	//   tt_max_rank                 largest TT rank of the step's sweeps
	//   tt_max_error                largest relative group error vs. the dense sweep
	//   tt_moments_error, tt_smm_error  relative errors of the contracted moments
	//                               and SMM source vs. the dense ones (compare)
	//   consistency_E, consistency_F  relative L2 difference of the LO E, F and the
	//                               HO moments
	//   energy_balance              relative energy imbalance (ComputeBalance/LeanBalance)
	//   radE_norm                   ||E||_2 / c (global l2 norm of the dof vector)
	//   tt_expand_time, tt_solve_time, tt_compress_time, tt_check_time  tensor kernel
	//                               profile (per thread average busy time)
	//   sweep_serial_time, sweep_wait_time, sweep_end_time  SweepScheduler profile
	//   sweep_waves, sweep_wave_nodes  counts of wave fronts and their nodes
	//   pss_sum                     PSS at the end of the step, summed over ranks
	//   tt_rank_min, tt_rank_mean, tt_rank_max  over all nodes (element, sector) at the
	//                               end of the step, the node rank being its largest
	//                               internal TT rank
	//   peak_rss_min, pss_min, pss_max  smallest peak RSS, smallest and largest PSS
	//                               over ranks
	//   thp_sum                     transparent huge page memory, summed over ranks
	// sweeps.csv columns (one row per transport solve):
	//   cycle, outer                time step and outer iteration of the solve
	//   tt_passes                   tensor sweeps taken by this solve
	//   sweep_time, dense_sweep_time  wall time of the solve [s] (rank local; without
	//                               the dense comparison) and of the dense comparison
	//   tt_max_rank                 largest TT rank of the sweep (max over ranks)
	//   tt_storage_fraction         stored TT entries / dense psi entries
	//   tt_local_solves_fraction    dense local solves / (NE * Nomega * G)
	//   tt_max_error, tt_worst_group  compare only (else -1): largest relative group
	//                               error vs. the dense sweep and its group
	// fields.csv: id (n of fields_<n>.csv), cycle, time [s].
	// groups.csv: group index and its lower, upper and mean energy [eV].
	std::ofstream steps_csv, sweeps_csv, fields_index_csv;
	const std::string diag_dir = diag_root.empty() ? "" : diag_root + "/diagnostics";
	// only root opens the files (rows are written by root after the reductions);
	// on other ranks, or without an output root, the streams stay closed
	if (root and !diag_dir.empty()) {
		std::filesystem::create_directories(diag_dir);
		// header rows; the columns are described above
		steps_csv.open(diag_dir + "/steps.csv");
		steps_csv << "cycle,time,dt,outer,inner_total,linear_total,sweeps,tt_passes,"
			"step_time,solve_time,diag_time,sweep_time,sweep_time_min,sweep_time_max,"
			"tt_moments_time,smm_source_time,lo_time,opacity_time,dense_sweep_time,"
			"peak_rss_max,peak_rss_sum,rss_max,rss_sum,run_peak_rss_max,"
			"tt_entries,tt_prev_entries,dense_entries,tt_max_rank,"
			"tt_max_error,tt_moments_error,tt_smm_error,"
			"consistency_E,consistency_F,energy_balance,radE_norm,"
			"tt_expand_time,tt_solve_time,tt_compress_time,tt_check_time,"
			"sweep_serial_time,sweep_wait_time,sweep_end_time,sweep_waves,sweep_wave_nodes,pss_sum,"
			"tt_rank_min,tt_rank_mean,tt_rank_max,peak_rss_min,pss_min,pss_max,thp_sum" << std::endl;
		sweeps_csv.open(diag_dir + "/sweeps.csv");
		sweeps_csv << "cycle,outer,tt_passes,sweep_time,dense_sweep_time,tt_max_rank,"
			"tt_storage_fraction,tt_local_solves_fraction,tt_max_error,tt_worst_group" << std::endl;
		fields_index_csv.open(diag_dir + "/fields.csv");
		fields_index_csv << "id,cycle,time" << std::endl;
		// group bounds are written once, here, at full precision
		std::ofstream groups(diag_dir + "/groups.csv");
		groups << "group,lower_eV,upper_eV,mean_eV" << std::endl << std::scientific << std::setprecision(16);
		for (int g=0; g<G; g++)
			groups << g << "," << energy_grid.LowerBound(g) << "," << energy_grid.UpperBound(g)
				<< "," << energy_grid.MeanEnergy(g) << std::endl;
	}
	// all rows of the open CSV files in scientific notation, 10 digits (harmless on
	// closed streams)
	for (auto *f : {&steps_csv, &sweeps_csv, &fields_index_csv}) *f << std::scientific << std::setprecision(10);
	// element averages of T, E/c and E_g/c, gathered to root and written as
	// fields_<id>.csv, rows sorted by element center (z, y, x) so that runs with
	// different methods or processor counts can be compared row by row
	//   id  file number n of fields_<n>.csv (SaveFields passes a running counter)
	// File columns: element center coordinates x[, y[, z]] (mesh units), T (element
	// average of the temperature, the units of T), E = average of E / c, and E_g =
	// average of Enu_g / c for each group g (radiation energy densities; E and Enu
	// are stored times c in the solver). One row per element of the global mesh,
	// scientific notation with 16 digits after the decimal point.
	// Collective (MPI_Gather and MPI_Gatherv to root): every rank must call it, and
	// all ranks return early together when there is no output root. Only root
	// allocates the gathered array (NE_global * ncol doubles) and writes the file.
	// Reads T, E, Enu; modifies nothing else.
	auto WriteFields = [&](int id) {
		if (diag_dir.empty()) return;
		// local table: one row of ncol values per local element, starting with its center
		const int ne = fes.GetNE(), ncol = dim + 2 + G;
		std::vector<double> local(std::size_t(ne)*ncol);
		mfem::Vector c;
		for (int e=0; e<ne; e++) {
			mesh.GetElementCenter(e, c);
			for (int d=0; d<dim; d++) local[std::size_t(e)*ncol + d] = c(d);
		}
		// Store: scale times the element averages of u (projected onto the piecewise
		// constants fes0) into column col of every local row
		mfem::ParGridFunction avg(&fes0);
		auto Store = [&](const mfem::GridFunction &u, int col, double scale) {
			u.GetElementAverages(avg);
			for (int e=0; e<ne; e++) local[std::size_t(e)*ncol + col] = scale * avg(e);
		};
		// T, E / c, then the groups of Enu (group g is the g-th fes sized block of
		// Enu, viewed without a copy) divided by c
		Store(T, dim, 1.0);
		Store(E, dim+1, 1.0/constants::SpeedOfLight);
		for (int g=0; g<G; g++) {
			mfem::GridFunction Eg(&fes, Enu.GetData() + std::size_t(g)*fes.GetVSize());
			Store(Eg, dim+2+g, 1.0/constants::SpeedOfLight);
		}
		// gather all tables to root: counts of every rank first, then the rows at
		// displacements displs (prefix sums of the counts, rank order)
		int nranks;
		MPI_Comm_size(MPI_COMM_WORLD, &nranks);
		const int count = local.size();
		std::vector<int> counts(nranks), displs(nranks);
		MPI_Gather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
		std::vector<double> all;
		if (root) {
			for (int r=1; r<nranks; r++) displs[r] = displs[r-1] + counts[r-1];
			all.resize(displs.back() + counts.back());
		}
		MPI_Gatherv(local.data(), count, MPI_DOUBLE, all.data(), counts.data(), displs.data(),
			MPI_DOUBLE, 0, MPI_COMM_WORLD);
		if (!root) return;
		// row order independent of the partition: sort by center, z first, then y,
		// then x (lexicographic from the last coordinate); coordinates closer than
		// 1e-12 (relative) count as equal so round off does not reorder rows
		const std::size_t rows = all.size() / ncol;
		std::vector<std::size_t> order(rows);
		std::iota(order.begin(), order.end(), 0);
		std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
			for (int d=dim-1; d>=0; d--) {
				const double xa = all[a*ncol + d], xb = all[b*ncol + d];
				if (std::fabs(xa - xb) > 1e-12 * (1.0 + std::fabs(xa))) return xa < xb;
			}
			return false;
		});
		// header (x,y,...,T,E,E_0,...,E_{G-1}), then the sorted rows
		std::ofstream f(diag_dir + "/fields_" + std::to_string(id) + ".csv");
		const char *axes[] = {"x", "y", "z"};
		for (int d=0; d<dim; d++) f << axes[d] << ",";
		f << "T,E";
		for (int g=0; g<G; g++) f << ",E_" << g;
		f << "\n" << std::scientific << std::setprecision(16);
		for (const auto r : order) {
			for (int j=0; j<ncol; j++) f << (j ? "," : "") << all[r*ncol + j];
			f << "\n";
		}
	};
	int field_id = 0;
	// Write fields_<field_id>.csv (WriteFields, collective), add its row
	// (id, cycle, simulation time [s]) to fields.csv on root, and advance field_id.
	// Called at the initial condition and at every visualization write.
	auto SaveFields = [&]() {
		WriteFields(field_id);
		if (root and fields_index_csv.is_open())
			fields_index_csv << field_id << "," << cycle << "," << time << std::endl;
		field_id++;
	};
	// TT storage of the current (and, lean, previous) step and the dense psi size
	// (dense_entries assumes every element has the dof count of element 0)
	const double dense_entries = double(mesh.GetGlobalNE()) * fes.GetFE(0)->GetDof() * Nomega * G;
	// GlobalEntries: number of stored doubles in all cores of tts, summed over the
	// ranks (collective MPI_Allreduce); 0 for an empty vector
	auto GlobalEntries = [&](const std::vector<tensor_sweep::ElementTT> &tts) {
		unsigned long n = 0;
		for (const auto &tt : tts) for (const auto &core : tt.cores) n += core.size();
		MPI_Allreduce(MPI_IN_PLACE, &n, 1, MPI_UNSIGNED_LONG, MPI_SUM, MPI_COMM_WORLD);
		return double(n);
	};
	// per sweep records of the current step, written to sweeps.csv
	// (fields in sweeps.csv order: outer iteration, tensor passes, sweep and dense
	// comparison times [s], max TT rank, storage and local solves fractions, max
	// relative group error and its group; -1 where not computed)
	struct SweepRecord { int outer, passes; double time, dense_time; unsigned long max_rank;
		double storage, solves, error; int worst_group; };
	std::vector<SweepRecord> sweep_records;
	// memory before time stepping (mesh, operators, initial condition)
	// YAML "memory" block: the setup checkpoints (RSS and PSS summed over ranks
	// [GB]), the size of the sparse fixed source, THP memory after MPI init, whether
	// TT_THP_DISABLE was set, the setup peak and current RSS (max over ranks [GB]),
	// and "per step peak": whether ResetPeakRSS works, i.e. whether the per step
	// peak memory of steps.csv is per step (true) or since process start (false).
	// setup[] is read before that reset, so it is the peak of the whole setup.
	{
		double setup[2] = {PeakRSS(), CurrentRSS()};
		MPI_Allreduce(MPI_IN_PLACE, setup, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
		MemCheckpoint("before time stepping");
		out << YAML::Key << "memory" << YAML::Value << YAML::BeginMap;
			// checkpoints of the setup (sum over ranks) and the lean source size
			for (const auto &[name, rss] : mem_checkpoints)
				out << YAML::Key << ("rss sum " + name + " [GB]") << YAML::Value << rss / 1e9;
			for (const auto &[name, pss] : pss_checkpoints)
				out << YAML::Key << ("pss sum " + name + " [GB]") << YAML::Value << pss / 1e9;
			out << YAML::Key << "lean source elements" << YAML::Value << lean_source[0];
			out << YAML::Key << "lean source [GB]" << YAML::Value << lean_source[1] / 1e9;
			out << YAML::Key << "thp sum after MPI init [GB]" << YAML::Value << thp_init_sum / 1e9;
			out << YAML::Key << "thp disabled" << YAML::Value << (std::getenv("TT_THP_DISABLE") and std::string(std::getenv("TT_THP_DISABLE")) == "1");
			out << YAML::Key << "setup peak rss max [GB]" << YAML::Value << setup[0] / 1e9;
			out << YAML::Key << "setup rss max [GB]" << YAML::Value << setup[1] / 1e9;
			out << YAML::Key << "per step peak" << YAML::Value << ResetPeakRSS();
		out << YAML::EndMap;
	}
	// run totals for the "run summary" block at the end of the log
	double run_peak_rss = 0.0, total_solve_time = 0.0, total_sweep_time = 0.0, total_diag_time = 0.0;
	long total_sweeps = 0;
	if (viz_writes and output_cycle == 0) SaveFields(); // initial condition, saved with the dcs above

	mfem::StopWatch cycle_timer; // times cost per time step
	mfem::StopWatch timer;
	// log events across time steps 
	// such as number of outer iterations 
	// assumed to be data that does not require parallel 
	// reduction 
	LogMap<int,MAX> log;
	LogMap<double,MAX> value_log;
	// time step to reset to after time step has been reduced 
	// to print the solution at an exact time before the final time 
	// reset is triggered when recovery_dt > 0 
	double recovery_dt = -1.0;
	// a step retried with a smaller dt is completed by sub steps up to the end time of
	// the original step (retry_end_time), so the time grid stays that of the run
	// without retries; then the original dt (retry_restore_dt) resumes (< 0: none)
	double retry_end_time = -1.0, retry_restore_dt = -1.0;
	out << YAML::Key << "time integration" << YAML::BeginSeq;
	while (true) {
		// per step diagnostics: peak memory is measured from here
		ResetPeakRSS();
		diag_timer.Clear();
		sweep_records.clear();
		double step_moments_error = -1.0, step_smm_error = -1.0;
		cycle_timer.Restart();

		// --- apply mass matrix to previous time step --- 
		if (!tt_lean) {
			Mpsi.Mult(psi0, psi0); // operator designed to work in-place
			// psi0 <- source + 1/(c dt) psi0, the source added from its sparse blocks
			psi0 *= 1.0/time_step/constants::SpeedOfLight;
			tt_source.AddTo(fes, psi_ext, psi0);
		}
		// retries of this step with a halved time step (see after the outer loop)
		int step_retries = 0;
		// start of step state (T, E, F) for a retry. x0 cannot serve: T0, E0, F0 are
		// views into x0 and are overwritten below with the mass weighted time terms
		// (M T / dt, ...). Only kept when a retry is possible (lean TT; LO size).
		mfem::Vector x_start;
		if (tt_lean and !tt_compare and ho_retry_tol > 0.0) x_start = x;
	retry_step:
		// a retry jumps back here with x restored from x_start (the copy of x
		// taken above), dt halved and the dt dependent operators reset;
		// everything below is recomputed for the new dt
		Mcv.Mult(T, T0); // assume T = T0 to get Mcv T0 -> T0 
		T0 *= 1.0/time_step; 

		Mtime_s->Mult(E, E0);
		E0 *= 1.0/time_step/constants::SpeedOfLight;
		Mtime_v->Mult(F, F0);
		F0 *= 3.0/time_step/constants::SpeedOfLight;

		// --- get new time step solution --- 
		int outer = 1;
		double outer_norm, outer_norm_E0, outer_norm_T0;
		IterationMonitor lo_monitor, meb_monitor;
		std::unique_ptr<IterationMonitor> linear_monitor;
		if (linear_it_solver) linear_monitor = std::make_unique<IterationMonitor>();
		const double Tnorm_denom = Norm(T);
		anderson.Reset();
		// Anderson acceleration is used in this step until it stalls; then the step
		// continues with Picard iterations (see the stall test below)
		bool aa_active = aa_depth > 0;
		std::vector<double> outer_history; // relative fixed point residuals of this step
		                                   // (since the start of the step or the Picard fallback)
		std::vector<double> outer_log;     // all residuals of this step, for the log
		int picard_fallback_at = 0;        // outer iteration of the AA -> Picard switch (0: none)
		bool step_unconverged = false;     // the step ended by a stall or max_iter
		double outer_E_change = 0.0; // ||E_k - E_{k-1}|| / ||E_k|| at the last outer iteration
		// --- outer (HOLO) iteration: a fixed point T_{k+1} = G(T_k) ---
		// One iteration: emission at T_k, HO sweep (Sweep), HO moments (contracted
		// from the tensors and clipped, or D psi), gray opacities, SMM closure source,
		// inner LO Newton loop for (E, F, T), then the outer stopping test (relative
		// residual, stall and max_iter exits), the Anderson update of T, and the
		// opacity update for the next sweep. All tests use global norms, so every
		// rank takes the same branches.
		while (true) {
			mfem::Vector Tstar(T), Estar(E); // store previous energy density for stopping criterion

			emission_form.Mult(T, em_source); // comute emission term 
			if (tt_lean) tt_em = &em_source; // the kernel evaluates the right hand side per element
			else {
				D.MultTranspose(em_source, psi); // phi -> psi
				psi += psi0; // add in time, fixed source
			}
			timer.Restart();
			double diag_before = diag_timer.RealTime();
			tt_dense_sweep_time = 0.0;
			Sweep(psi); // sweep, in place to avoid extra memory
			// the sweep time excludes the dense comparison and the error computation
			const double sweep_time = timer.RealTime() - (diag_timer.RealTime() - diag_before);
			TimingLog.Log("sweep", sweep_time);
			// record of this transport solve for sweeps.csv (rank and storage filled
			// below for a tensor sweep; error -1 and group -1 unless compare)
			SweepRecord record{outer, tt_passes, sweep_time, tt_dense_sweep_time, 0, 0.0, 0.0, -1.0, -1};
			// statistics of the tensor sweep (diagnostics time): take and reset the
			// kernel's per thread counters, reduce rank (max), stored entries and dense
			// local solves (sums) over the ranks; every rank takes this branch
			diag_timer.Start();
			if (tt_kernel) {
				const auto stats = tt_kernel->TakeStats();
				unsigned long max_rank = stats.max_rank;
				MPI_Allreduce(MPI_IN_PLACE, &max_rank, 1, MPI_UNSIGNED_LONG, MPI_MAX, MPI_COMM_WORLD);
				unsigned long entries = tt_kernel->NumEntries();
				MPI_Allreduce(MPI_IN_PLACE, &entries, 1, MPI_UNSIGNED_LONG, MPI_SUM, MPI_COMM_WORLD);
				long solves = stats.solves;
				MPI_Allreduce(MPI_IN_PLACE, &solves, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
				const double dense_size = double(mesh.GetGlobalNE()) * fes.GetFE(0)->GetDof() * Nomega * G;
				if (tt_compare) {
					value_log.Log("tt sweep max group relative error", tt_error);
					log.Log("tt sweep worst group", tt_worst_group);
				}
				// fixup statistics of this sweep, summed over ranks: local solves changed
				// by the fixup, solves where it could not keep the element balance (zero
				// only, see ZeroAndScaleFixupOperator), and the fraction of sampled check
				// values that are negative in the compressed tensors. The event names
				// match the ones allium's dense sweep logs.
				if (tt_kernel->fixup) {
					long fix[4] = {stats.fixup_applied, stats.fixup_failed, stats.check_values, stats.check_negative};
					MPI_Allreduce(MPI_IN_PLACE, fix, 4, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
					EventLog.Log("fixup applied", fix[0]);
					EventLog.Log("fixup failed", fix[1]);
					value_log.Log("tt negative fraction after compression", fix[2] > 0 ? double(fix[3]) / fix[2] : 0.0);
				}
				// clamp statistics of this sweep, summed over ranks: inflow traces and time
				// sources that were clipped, local solves rescaled to the unclipped balance
				// and those where it was not possible, and the energy clipping added
				// relative to the total element balance (kernel units, before rebalancing)
				if (tt_kernel->clamp != tensor_sweep::TTSectorKernel::CLAMP_NONE) {
					long cl[4] = {stats.clamp_inflow, stats.clamp_time, stats.rebalanced, stats.rebalance_failed};
					MPI_Allreduce(MPI_IN_PLACE, cl, 4, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
					double en[2] = {stats.clip_energy, stats.balance};
					MPI_Allreduce(MPI_IN_PLACE, en, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
					EventLog.Log("tt clamp inflow", cl[0]);
					EventLog.Log("tt clamp time source", cl[1]);
					EventLog.Log("tt rebalanced", cl[2]);
					EventLog.Log("tt rebalance failed", cl[3]);
					value_log.Log("tt clipped energy fraction", en[1] != 0.0 ? en[0] / en[1] : 0.0);
				}
				// profile of the tensor sweep kernel: per thread average busy time of each
				// phase on this processor (thread sums / threads), comparable to the sweep
				// wall time; summed over the sweeps of the step by TimingLog
				{
					const double nthreads = omp_get_max_threads();
					TimingLog.Log("tt expand", stats.t_expand / nthreads);
					TimingLog.Log("tt local solves", stats.t_solves / nthreads);
					TimingLog.Log("tt compress", stats.t_compress / nthreads);
					TimingLog.Log("tt check", stats.t_check / nthreads);
				}
				// per step maxima in the YAML value log, and the same values per solve in
				// the sweeps.csv record: storage = TT entries / dense psi entries,
				// solves = dense local solves / (NE * Nomega * G), summed over the passes of
				// the solve (FULL: one per pass)
				value_log.Log("tt max rank", max_rank);
				value_log.Log("tt storage fraction", entries / dense_size);
				value_log.Log("tt local solves fraction", solves / (dense_size / fes.GetFE(0)->GetDof()));
				log.Log("tt sweeps per transport solve", tt_passes);
				record.max_rank = max_rank;
				record.storage = entries / dense_size;
				record.solves = solves / (dense_size / fes.GetFE(0)->GetDof());
				if (tt_compare) { record.error = tt_error; record.worst_group = tt_worst_group; }
			}
			sweep_records.push_back(record);
			diag_timer.Stop();

			// compute gray moments of psi
			// contract: multigroup moments [E_g, F_g] contracted from the tensors
			// (tt_moments.hpp), never through a dense psi; compare measures their
			// relative error against Dlin applied to the expanded psi (-1: not measured)
			double tt_moments_error = -1.0;
			if (tt_contract) {
				timer.Restart();
				tensor_sweep::MultigroupMoments(*tt_kernel, *sector_grid, *quad, fes, tt_true_scale, moment_ext, moments_nu);
				if (tt_clip_moments) {
					// zeroth moments (group energy densities) clipped at zero; the first
					// moments (fluxes) are signed and kept
					MomentVectorView mv(moments_nu.GetData(), moment_ext);
					// count of clipped dofs over all ranks, in the event log
					long nclip = 0;
					for (int g=0; g<G; g++) {
						for (int i=0; i<fes.GetVSize(); i++) {
							if (mv(g, 0, i) < 0.0) { mv(g, 0, i) = 0.0; nclip++; }
						}
					}
					MPI_Allreduce(MPI_IN_PLACE, &nclip, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
					EventLog.Log("tt clipped energy moments", nclip);
				}
				TimingLog.Log("tt moments", timer.RealTime());
				if (tt_compare) {
					diag_timer.Start();
					mfem::Vector dense(moments_nu.Size());
					Dlin.Mult(psi, dense);
					tt_moments_error = Norm(dense -= moments_nu);
					tt_moments_error /= Norm(moments_nu);
					step_moments_error = std::max(step_moments_error, tt_moments_error);
					diag_timer.Stop();
				}
			}
			else Dlin.Mult(psi, moments_nu);
			to_gray_op_moments.Mult(moments_nu, moments_ho);

			// compute gray opacities 
			timer.Restart(); 
			gray_opac_manager.Update();
			TimingLog.Log("opacity", timer.RealTime());

			// compute SMM closure 
			timer.Restart();
			diag_before = diag_timer.RealTime();
			// compute sum_g sigma_g F_g
			opac_corr_form_ho.Assemble();
			// contract: the consistent SMM source is assembled from the element tensors
			// (true scale tt_true_scale) and the HO gray moments; compare checks it
			// against allium's dense source_op applied to the expanded psi
			if (tt_smm) {
				tt_smm->Assemble(*tt_kernel, *sector_grid, tt_true_scale, moments_ho, smm_source);
				if (tt_compare) {
					diag_timer.Start();
					mfem::Vector dense(smm_source.Size());
					source_op.Mult(psi, dense);
					const double source_error = Norm(dense -= smm_source) / Norm(smm_source);
					value_log.Log("tt moments contraction error", tt_moments_error);
					value_log.Log("tt smm source contraction error", source_error);
					step_smm_error = std::max(step_smm_error, source_error);
					diag_timer.Stop();
				}
			}
			else source_op.Mult(psi, smm_source);
			smm_source += moments0; // time source
			// add multigroup part of opacity correction
			add(smm_source.GetBlock(0), -3.0, opac_corr_form_ho, smm_source.GetBlock(0));
			TimingLog.Log("SMM source", timer.RealTime() - (diag_timer.RealTime() - diag_before));
			int inner = 1;
			double inner_norm, inner_norm_E0, inner_norm_T0;
			mfem::StopWatch lo_timer;
			lo_timer.Start();
			while (true) {
				mfem::Vector Tprev(T), Eprev(E);

				// compute gray part of opacity correction sigma_F bar(F) 
				timer.Restart();
				opac_corr_form_lo.Assemble();
				TimingLog.Log("opac correction", timer.RealTime());

				// form schur complement of jacobian 
				timer.Restart();
				auto K = std::unique_ptr<mfem::BlockOperator>(lo_disc->GetOperator());
				const auto &dB = gr_emission_form.GetGradient(T); // gradient of emission
				auto &dBt_inv = meb_form.GetGradient(T); // gradient of energy balance equation
				dBt_inv.Invert(); // <-- for lumping >0, this is diagonal, could save work with a diagonal inverse
				Mult(dB, dBt_inv, dB_dBt_inv);
				// triple product: dB dBt_inv Mtot 
				auto lin_emission = std::unique_ptr<mfem::SparseMatrix>(Mult(dB_dBt_inv, Mtot_gray.SpMat())); 
				// add linearized portion to K_{2,2} to get schur complement 
				// of Jacobian 
				// lin_emission is all on-processor => add directly to "diagonal" (aka on processor) 
				// CSR for the hypre matrix 
				mfem::SparseMatrix diag;
				static_cast<mfem::HypreParMatrix*>(&K->GetBlock(1,1))->GetDiag(diag);
				diag.Add(-1.0, *lin_emission);

				// compute Newton residual 
				// applies inverse of "U" matrix to form 
				// the source for the Schur complement operator 
				gr_emission_form.Mult(T, em_source_gr);
				add(em_source_gr, 1.0, smm_source.GetBlock(1), lo_source.GetBlock(1));
				meb_form.Mult(T, em_source_gr);
				add(T0, -1.0, em_source_gr, em_source_gr);
				dB_dBt_inv.AddMult(em_source_gr, lo_source.GetBlock(1));
				// add in opacity correction and SMM source
				add(smm_source.GetBlock(0), 3.0, opac_corr_form_lo, lo_source.GetBlock(0));
				TimingLog.Log("LO assembly", timer.RealTime());

				// solve linearized LO system 
				timer.Restart();
				lo_solver->SetOperator(*K); // <-- requires AMG setup 
				lo_solver->Mult(lo_source, moments); // uses preconditioned CG to invert Schur complement 
				if (linear_it_solver and !linear_it_solver->GetConverged() and root)
					EventLog.Register("linear solver not converged");
				if (linear_it_solver) {
					linear_monitor->Register(linear_it_solver->GetNumIterations(), linear_it_solver->GetFinalRelNorm());
				}
				if (floor_radE_LO) {
					for (int i=0; i<E.Size(); i++) {
						if (E(i) < 1e-10) {
							E(i) = 1e-10; 
							EventLog.Register("floor E");
						}
					}					
				}
				TimingLog.Log("LO solve", timer.RealTime());

				timer.Restart();
				// nonlinearly eliminate temperature 
				// compute sigma c E term 
				Mtot_gray.Mult(E, abs_source); 
				// add cv/dt T0 
				add(abs_source, 1.0, T0, abs_source); // abs_source + 1.0 * T0 -> abs_source 
				// nonlinearly solve for T given E 
				meb_solver.Mult(abs_source, T);
				TimingLog.Log("meb solve", timer.RealTime());
				meb_monitor.Register(meb_solver.GetNumIterations(), meb_solver.GetFinalRelNorm());

				if (opacity_int_type == INNER) {
					timer.Restart();
					total.Project();
					gray_opac_manager.Update(); // updates totalE, totalF, totalP (if needed), Mtot_gray
					TimingLog.Log("opacity", timer.RealTime());
				}

				// stopping criterion 
				Tprev -= T;
				const auto Tnorm = Norm(Tprev);
				Eprev -= E;
				const auto Enorm = Norm(Eprev);
				// inner stopping test. "relative": change of this inner iteration relative
				// to the current solution, summed for E and T. "first_update": green's
				// original test, the change relative to the first inner update.
				if (lo_relative) {
					// change relative to the current solution (guard empty norms)
					const double Tscale = Norm(T), Escale = Norm(E);
					inner_norm = Enorm / (Escale > 0 ? Escale : 1.0) + Tnorm / (Tscale > 0 ? Tscale : 1.0);
				}
				else {
					if (inner == 1) {
						inner_norm_E0 = Enorm;
						inner_norm_T0 = Tnorm;
						if (inner_norm_E0 < 1e-14) inner_norm_E0 = std::numeric_limits<double>::max();
						if (inner_norm_T0 < 1e-14) inner_norm_T0 = std::numeric_limits<double>::max();
					}
					inner_norm = Enorm / inner_norm_E0 + Tnorm / inner_norm_T0;
				}
				if (inner_norm < lo_solver_opts.reltol) break; 
				if (inner >= lo_solver_opts.max_iter) {
					if (root) EventLog.Register("inner solve not converged");
					break;
				}
				inner++;
			}
			TimingLog.Log("lo", lo_timer.RealTime());
			lo_monitor.Register(inner, inner_norm);
			if (root) io::EventLogPersistent.Log("inner solves", inner);

			// --- outer stopping test ---
			// The opacities of the next sweep are updated after the test and the
			// Anderson step (below), once, at the temperature that is kept: the test
			// and the Anderson update use only T and E.
			// T now holds G(T_k), the LO temperature from this outer iteration, and
			// Tstar (Estar) the temperature (energy) the iteration started from.
			mfem::Vector Tk(Tstar); // x_k, the iterate this sweep started from (for AA)
			Tstar -= T;
			Estar -= E;
			const auto Tnorm = Norm(Tstar);
			const auto Enorm = Norm(Estar);
			if (ho_relative) {
				// fixed point residual of T = G(T) relative to the solution; the
				// relative change of E is only logged ("E change"), not tested
				const double Tscale = Norm(T), Escale = Norm(E);
				outer_norm = Tnorm / (Tscale > 0 ? Tscale : 1.0);
				outer_E_change = Enorm / (Escale > 0 ? Escale : 1.0);
			}
			else {
				if (outer == 1) {
					outer_norm_T0 = Tnorm;
					outer_norm_E0 = Enorm;
					if (outer_norm_T0 < 1e-14) outer_norm_T0 = std::numeric_limits<double>::max();
					if (outer_norm_E0 < 1e-14) outer_norm_E0 = std::numeric_limits<double>::max();
				}
				outer_norm = Tnorm / outer_norm_T0 + Enorm / outer_norm_E0;
			}
			// converged: keep T = G(T_k) and E from this LO solve
			outer_history.push_back(outer_norm);
			outer_log.push_back(outer_norm);
			bool stop = outer_norm < ho_solver_opts.reltol;
			// stall: the best residual of the last stall_its iterations is not
			// below (1 - stall_ratio) times the best one before them
			if (!stop and ho_relative and ho_stall_its > 0 and int(outer_history.size()) > ho_stall_its) {
				const auto split = outer_history.end() - ho_stall_its;
				const double best_before = *std::min_element(outer_history.begin(), split);
				const double best_recent = *std::min_element(split, outer_history.end());
				// e.g. stall_its = 5, stall_ratio = 0.01: five iterations without a 1%
				// improvement of the best residual so far
				if (best_recent > (1.0 - ho_stall_ratio) * best_before) {
					if (aa_active) {
						// Anderson stalled: an accelerated (or limited) iteration can
						// stagnate where Picard still converges (lattice, TT 1e-4: an AA
						// stall accepted a step at residual 3e-2). Fall back to Picard for
						// the rest of the time step: drop the AA history and restart the
						// stall window, so Picard gets its own stall_its iterations.
						// T holds G(T_k), the plain Picard iterate, so the next iteration
						// simply continues from it.
						if (root) EventLog.Register("anderson stalled, picard fallback");
						aa_active = false;
						picard_fallback_at = outer;
						anderson.Reset();
						outer_history.clear();
					}
					else {
						// Picard stalled as well (or no AA): accept the step with a warning.
						// This is the floor set by the TT truncation or the LO solve.
						if (root) EventLog.Register("outer solver stalled");
						stop = true;
						step_unconverged = true;
					}
				}
			}
			// hard cap on the number of outer iterations
			if (!stop and outer >= ho_solver_opts.max_iter) {
				if (root) EventLog.Register("outer solver not converged");
				stop = true;
				step_unconverged = true;
			}
			// Anderson acceleration: T = G(T_k) becomes the accelerated iterate.
			// When the iteration stops, T stays G(T_k), the LO solution consistent with E.
			bool accelerated = false;
			if (!stop and aa_active) {
				// Update(x_k, G(x_k)) overwrites T with x_{k+1} (collective; see
				// HoloAnderson::Update); a change of Limited() tells that the local
				// change limiter rejected the step
				const long limited_before = anderson.Limited();
				accelerated = anderson.Update(Tk, T);
				if (accelerated) { if (root) EventLog.Register("anderson step accepted"); }
				// Picard step: no history yet, positivity, singular fit, or the local
				// change limiter (logged separately)
				else if (root) EventLog.Register(anderson.Limited() > limited_before
					? "anderson step limited" : "anderson picard step");
			}
			// opacities at the temperature that is kept, for the next sweep (or the end
			// of the step): G(T_k) for a Picard step or on exit, the accelerated
			// iterate otherwise. One projection per outer iteration; before, an
			// accepted Anderson step projected twice (at G(T_k), then again). Inner
			// integration updates the opacities in the LO loop, so it only needs this
			// after an accelerated step.
			if (opacity_int_type == OUTER or (accelerated and opacity_int_type == INNER)) {
				timer.Restart();
				total.Project();
				TimingLog.Log("opacity", timer.RealTime());
			}
			// reassemble the sweep if the opacity has changed
			if (opacity_int_type > 0)
				Linv.AssembleLocalMatrices();
			if (stop) break;
			outer++;
		}

		// --- time step retry ---
		// The stall exit accepts whatever iterate it stops on. At loose TT tolerance a
		// few steps stall far above reltol (Picard oscillating at 1e-2, or diverging),
		// which leaves localized errors (a cold cell heated) or ruins the run. Such a
		// step is redone from the start of step state with half the time step. outer_norm
		// is the same on every rank (global norms), so all ranks take the same branch.
		if (step_unconverged and ho_retry_tol > 0.0 and !(outer_norm <= ho_retry_tol)) {
			if (tt_lean and !tt_compare and step_retries < ho_retry_max) {
				if (root) EventLog.Register("time step retried with dt/2");
				step_retries++;
				// remember the end time and dt of the original step (not of a sub step
				// that is itself retried); sub steps then cover the rest of the interval
				if (retry_end_time < 0.0) {
					retry_end_time = time + time_step;
					retry_restore_dt = time_step;
				}
				// start of step state: T, E, F from x_start; the previous step's tensors
				// (tt_prev, the lean time source) are untouched by the iteration
				static_cast<mfem::Vector &>(x) = x_start; // copy into the existing blocks
				time_step *= 0.5;
				// dt dependent operators, as at the end of a step
				Linv.SetTimeAbsorption(1.0/time_step/constants::SpeedOfLight);
				tt_kernel->time_absorption = 1.0/time_step/constants::SpeedOfLight;
				Cvdt.SetAConst(1.0/time_step);
				lo_disc->SetScalarTimeAbsorption(1.0/constants::SpeedOfLight/time_step, *Mtime_s);
				lo_disc->SetVectorTimeAbsorption(1.0/constants::SpeedOfLight/time_step, *Mtime_v);
				// opacities and sweep matrices at the restored temperature
				timer.Restart();
				total.Project();
				TimingLog.Log("opacity", timer.RealTime());
				Linv.AssembleLocalMatrices();
				goto retry_step;
			}
			if (root) EventLog.Register("time step not converged, no retry");
		}
		if (root and step_retries > 0) io::EventLogPersistent.Log("time step retries", step_retries);

		if (E.CheckFinite() > 0) MFEM_ABORT("infinite energy density");
		// consistency, balance, plotting projections and output are diagnostics
		diag_timer.Start();
		// compute consistency term
		// E,F should match gray moments of transport solution 
		// to iterative solver tolerances 
		const auto consistency_E = E.ComputeL2Error(Eho_coef) / sqrt(mfem::InnerProduct(MPI_COMM_WORLD, Eho, Eho));
		const auto consistency_F = F.ComputeL2Error(Fho_coef) / sqrt(mfem::InnerProduct(MPI_COMM_WORLD, Fho, Fho));
		value_log.Log("max consistency E", consistency_E);
		value_log.Log("max consistency F", consistency_F);

		// --- compute energy balance ---
		// the balance and the next time source still use the dense solution;
		// the expansion is part of the solve, not a diagnostic
		diag_timer.Stop();
		if (tt_contract and !tt_compare and !tt_lean) ExpandTT(psi);
		diag_timer.Start();
		const auto balance = tt_lean ? LeanBalance() : ComputeBalance(Linv, D, emission_form, psi0, psi, T);
		value_log.Log("energy balance", balance);

		// get peicewise constant version of temperature
		// used for comparison to other codes
		Tpw.ProjectGridFunction(T);
		Epw.ProjectGridFunction(E);
		Epw *= 1.0/constants::SpeedOfLight;
		Trad.ProjectCoefficient(Trad_coef);
		diag_timer.Stop();

		// recompute opacities
		if (opacity_int_type == EXPLICIT) {
			timer.Restart();
			total.Project();
			TimingLog.Log("opacity", timer.RealTime());
			Linv.AssembleLocalMatrices(); 
		}

		// --- update time step info --- 
		time += time_step; 
		cycle++; 

		// --- output to file ---
		diag_timer.Start();
		// write data collection to file
		bool done = time >= final_time - 1e-14 or cycle >= max_cycles;
		// find a write time within tolerance of current simulation time 
		auto write_it = std::find_if(write_times.begin(), write_times.end(), 
			[&time](const double x) { return std::fabs(time - x) < 1e-14; });
		// if found, force write 
		const bool write = (write_it != write_times.end()); 
		// remove write time from list 
		if (write) write_times.erase(write_it);
		if (viz_writes and (cycle % output_freq == 0 or write or done)) {
			timer.Restart();
			output_cycle++;
			E *= 1.0/constants::SpeedOfLight;
			Enu *= 1.0/constants::SpeedOfLight;
			for (auto &dc : dcs) {
				dc->SetCycle(output_cycle); dc->SetTime(time); dc->SetTimeStep(time_step); 				
				dc->Save();
			}
			E *= constants::SpeedOfLight;
			Enu *= constants::SpeedOfLight;
			SaveFields();
			TimingLog.Log("write", timer.RealTime());
		}

		// write tracer to file 
		// output every time step 
		if (tracer_dc) {
			tracer_dc->SetCycle(cycle); tracer_dc->SetTime(time); tracer_dc->SetTimeStep(time_step); 
			E *= 1.0/constants::SpeedOfLight;
			Enu *= 1.0/constants::SpeedOfLight;
			tracer_dc->Save();
			E *= constants::SpeedOfLight;
			Enu *= constants::SpeedOfLight;
		}

		// write restart to file 
		if (restart_dc and (cycle % restart_freq == 0 or done)) {
			timer.Restart();
			restart_dc->SetOutputCycle(output_cycle); restart_dc->SetSimulationCycle(cycle);
			restart_dc->SetTime(time); restart_dc->SetTimeStep(time_step);
			restart_dc->Write(x);
			TimingLog.Log("restart", timer.RealTime());
		}
		diag_timer.Stop();

		// --- get new time step size ---  
		const double time_step_old = time_step; // store old time step 
		// after a step retried with a smaller dt: the next sub step covers the rest of
		// the original step (it may itself be retried and split again). Once the end
		// time of the original step is reached, continue as if the original step had
		// been taken: the dt logic below starts from the original dt (no adaptive policy).
		bool retry_substep = false;
		if (retry_end_time > 0.0) {
			const double remaining = retry_end_time - time;
			if (remaining > 1e-12 * retry_restore_dt) {
				time_step = remaining;
				retry_substep = true;
			}
			else {
				time_step = retry_restore_dt;
				retry_end_time = retry_restore_dt = -1.0;
			}
		}
		if (!retry_substep) {
		// reset time step after being reduced to align with a write time 
		// from the previous time step 
		if (recovery_dt > 0.0) {
			time_step = recovery_dt;
			recovery_dt = -1.0;
		}
		// query time step function for new value 
		if (time_step_func_avail) {
			time_step = time_step_func_avail.value()(time, time_step); 
		}
		// query time step table for new value 
		else if (time_step_table) {
			time_step = time_step_table->Eval(time);
		}
		}
		// check if there is a write time that is less than the new time_step away 
		auto write_it2 = std::find_if(write_times.begin(), write_times.end(), 
			[&time, &time_step](const double x) { return x - time < time_step; });
		// reduce time step to end at final_time, if needed 
		if (time + time_step > final_time) {
			time_step = final_time - time;
		}
		// reduce time step to align with output times specified in write_times 
		else if (write_it2 != write_times.end() and time + time_step > *write_it2) {
			recovery_dt = time_step;
			time_step = *write_it2 - time;
		}
		if (time_step < 0.0) MFEM_ABORT("negative time step");

		// adjust time step for sweep 
		Linv.SetTimeAbsorption(1.0/time_step/constants::SpeedOfLight);
		if (tt_kernel) tt_kernel->time_absorption = 1.0/time_step/constants::SpeedOfLight;

		// energy balance time step 
		Cvdt.SetAConst(1.0/time_step); 

		// LO system time step 
		lo_disc->SetScalarTimeAbsorption(1.0/constants::SpeedOfLight/time_step, *Mtime_s);
		lo_disc->SetVectorTimeAbsorption(1.0/constants::SpeedOfLight/time_step, *Mtime_v);			

		if (reset_to_ho) {
			F = Fho;
			E = Eho;			
		}

		// store time step
		x0 = x;
		// lean: the time source of the next step is this step's tensors (copied, so
		// the next sweep can overwrite the kernel's tensors); the version bump
		// invalidates LeanRhs's per thread caches
		if (tt_lean) {
			tt_prev = tt_kernel->Tensors();
			tt_prev_version++;
			tt_prev_scale = tt_true_scale;
		}

		cycle_timer.Stop();
		double cycle_time = cycle_timer.RealTime();
		// --- per step diagnostics (collective reductions, then root writes) ---
		// wall time of the step without diagnostics, slowest processor
		double step_times[2] = {cycle_time - diag_timer.RealTime(), diag_timer.RealTime()};
		MPI_Allreduce(MPI_IN_PLACE, step_times, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
		const double solve_time = step_times[0], diag_time = step_times[1];
		// sweep and phase timings of this step, max over processors
		double sweep_sum = 0.0, sweep_min = std::numeric_limits<double>::max(), sweep_max = 0.0, dense_sweep_sum = 0.0;
		for (const auto &r : sweep_records) {
			sweep_sum += r.time;
			sweep_min = std::min(sweep_min, r.time);
			sweep_max = std::max(sweep_max, r.time);
			dense_sweep_sum += r.dense_time;
		}
		if (sweep_records.empty()) sweep_min = 0.0;
		// Phase: accumulated time of a TimingLog key in this step (0 if never logged)
		auto Phase = [&](const char *key) { auto it = TimingLog.find(key); return it == TimingLog.end() ? 0.0 : it->second; };
		// phases 8 to 11: tensor sweep kernel profile (per thread average busy time);
		// 12 to 16: sweep traversal profile of SweepScheduler (serial section, its
		// part with an empty wave front, the end of sweep MPI wait and barrier, and
		// the counts of wave fronts and their nodes), dense and tensor sweeps
		double phases[17] = {sweep_sum, sweep_min, sweep_max, Phase("tt moments"), Phase("SMM source"),
			Phase("lo"), Phase("opacity"), dense_sweep_sum,
			Phase("tt expand"), Phase("tt local solves"), Phase("tt compress"), Phase("tt check"),
			Phase("sweep serial"), Phase("sweep wait"), Phase("sweep end"),
			Phase("sweep wave fronts"), Phase("sweep wave front nodes")};
		MPI_Allreduce(MPI_IN_PLACE, phases, 17, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
		// memory: peak during this step (Linux) or since start, and current, max and sum over processors
		double mem_max[2] = {PeakRSS(), CurrentRSS()}, mem_sum[2] = {mem_max[0], mem_max[1]};
		MPI_Allreduce(MPI_IN_PLACE, mem_max, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
		MPI_Allreduce(MPI_IN_PLACE, mem_sum, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
		// physical memory at the end of the step (PSS summed over ranks, see CurrentPSS),
		// and its spread over the MPI ranks (smallest and largest rank)
		const double pss_rank = CurrentPSS();
		double pss_sum = pss_rank;
		MPI_Allreduce(MPI_IN_PLACE, &pss_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
		double mem_min[2] = {PeakRSS(), pss_rank}, pss_max = pss_rank;
		MPI_Allreduce(MPI_IN_PLACE, mem_min, 2, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
		MPI_Allreduce(MPI_IN_PLACE, &pss_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
		// memory in transparent huge pages, summed over ranks
		double thp_sum = CurrentAnonHugePages();
		MPI_Allreduce(MPI_IN_PLACE, &thp_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
		// TT rank statistics over all sweep nodes at the end of the step: the rank of a
		// node is the largest of its internal TT ranks; min, mean and max over the nodes
		double rank_stats[4] = {std::numeric_limits<double>::max(), 0.0, 0.0, 0.0}; // min, sum, count, max
		if (tt_kernel) {
			for (const auto &tt : tt_kernel->Tensors()) {
				// ranks r_0 = 1, r_1, r_2, r_3, r_4 = 1: the internal ones are 1..3
				const auto r = tt.ranks();
				double rmax = 0.0;
				for (std::size_t k=1; k+1<r.size(); k++) rmax = std::max(rmax, double(r[k]));
				rank_stats[0] = std::min(rank_stats[0], rmax);
				rank_stats[1] += rmax;
				rank_stats[2] += 1.0;
				rank_stats[3] = std::max(rank_stats[3], rmax);
			}
		}
		// reduce min, (sum, count) and max separately (no node anywhere: all zero)
		MPI_Allreduce(MPI_IN_PLACE, &rank_stats[0], 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
		MPI_Allreduce(MPI_IN_PLACE, &rank_stats[1], 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
		MPI_Allreduce(MPI_IN_PLACE, &rank_stats[3], 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
		const double rank_mean = rank_stats[2] > 0 ? rank_stats[1] / rank_stats[2] : 0.0;
		if (rank_stats[2] == 0) rank_stats[0] = 0.0;
		run_peak_rss = std::max(run_peak_rss, mem_max[0]);
		const double tt_entries = tt_kernel ? GlobalEntries(tt_kernel->Tensors()) : 0.0;
		const double tt_prev_entries = tt_kernel ? GlobalEntries(tt_prev) : 0.0;
		// step maxima over the sweeps for steps.csv (max rank; max error, -1 if no
		// compare), and the run totals
		unsigned long step_rank = 0;
		double step_error = -1.0;
		for (const auto &r : sweep_records) {
			step_rank = std::max(step_rank, r.max_rank);
			step_error = std::max(step_error, r.error);
		}
		total_solve_time += solve_time;
		total_sweep_time += phases[0];
		total_diag_time += diag_time;
		total_sweeps += sweep_records.size();
		const double radE_norm_csv = sqrt(mfem::InnerProduct(MPI_COMM_WORLD, E, E)) / constants::SpeedOfLight;
		// one steps.csv row (column order of the header above; all values are already
		// reduced, root writes) and one sweeps.csv row per transport solve of the step
		if (root and steps_csv.is_open()) {
			const int inner_total = lo_monitor.iters.Sum();
			const int linear_total = linear_monitor ? linear_monitor->iters.Sum() : 0;
			int passes = 0;
			for (const auto &r : sweep_records) passes += r.passes;
			steps_csv << cycle << "," << time << "," << time_step_old << "," << outer << "," << inner_total << ","
				<< linear_total << "," << sweep_records.size() << "," << passes << ","
				<< cycle_time << "," << solve_time << "," << diag_time;
			for (int k=0; k<8; k++) steps_csv << "," << phases[k]; // the profile phases 8 to 11 go at the end
			steps_csv << "," << mem_max[0] << "," << mem_sum[0] << "," << mem_max[1] << "," << mem_sum[1]
				<< "," << run_peak_rss << "," << tt_entries << "," << tt_prev_entries << "," << dense_entries
				<< "," << step_rank << "," << step_error << "," << step_moments_error << "," << step_smm_error
				<< "," << consistency_E << "," << consistency_F << "," << balance << "," << radE_norm_csv
				<< "," << phases[8] << "," << phases[9] << "," << phases[10] << "," << phases[11]
				<< "," << phases[12] << "," << phases[13] << "," << phases[14] << "," << phases[15] << "," << phases[16]
				<< "," << pss_sum << "," << rank_stats[0] << "," << rank_mean << "," << rank_stats[3]
				<< "," << mem_min[0] << "," << mem_min[1] << "," << pss_max << "," << thp_sum << std::endl;
			for (const auto &r : sweep_records)
				sweeps_csv << cycle << "," << r.outer << "," << r.passes << "," << r.time << "," << r.dense_time
					<< "," << r.max_rank << "," << r.storage << "," << r.solves << "," << r.error
					<< "," << r.worst_group << std::endl;
		}

		// --- output progress to terminal --- 
		log.Log("max outer", outer);
		log.Log("max inner sum", lo_monitor.iters.Max());
		if (linear_monitor)
			log.Log("max linear iterations", linear_monitor->iters.Max());
		const double radE_norm = sqrt(mfem::InnerProduct(MPI_COMM_WORLD, E, E)) / constants::SpeedOfLight; 
		out << YAML::BeginMap; 
			out << YAML::Key << "cycle" << YAML::Value << cycle; 
			out << YAML::Key << "simulation time" << YAML::Value << time; 
			out << YAML::Key << "time step size" << YAML::Value << time_step_old; 
			out << YAML::Key << "||radE||" << YAML::Value << io::FormatScientific(radE_norm); 
			out << YAML::Key << "it" << YAML::Value << outer;
			// final outer residual of the step (the tested quantity of ho_solver.stop)
			out << YAML::Key << "norm" << YAML::Value << io::FormatScientific(outer_norm);
			// relative E change of the last outer iteration (relative stop only)
			if (ho_relative)
				out << YAML::Key << "E change" << YAML::Value << io::FormatScientific(outer_E_change);
			// outer residual of every iteration of this step (smm.ho_solver.log_history),
			// and the iteration after which AA fell back to Picard (1 based), if it did
			if (ho_log_history) {
				out << YAML::Key << "outer history" << YAML::Value << YAML::Flow << YAML::BeginSeq;
				for (const double r : outer_log) out << io::FormatScientific(r);
				out << YAML::EndSeq;
				if (picard_fallback_at > 0)
					out << YAML::Key << "picard fallback at" << YAML::Value << picard_fallback_at;
			}
			out << YAML::Key << "lo solve" << YAML::Value << YAML::BeginMap;
				out << lo_monitor;
				if (linear_monitor) {
					out << YAML::Key << "linear solver" << YAML::Value << YAML::BeginMap
						<< *linear_monitor << YAML::EndMap;
				}
				out << YAML::Key << "energy balance solver" << YAML::Value << YAML::BeginMap 
					<< meb_monitor << YAML::EndMap;
			out << YAML::EndMap;
			out << YAML::Key << "consistency" << YAML::Value << YAML::BeginMap;
				out << YAML::Key << "energy density" << YAML::Value << io::FormatScientific(consistency_E);
				out << YAML::Key << "flux" << YAML::Value << io::FormatScientific(consistency_F);
			out << YAML::EndMap;
			io::ProcessGlobalLogs(out, log_verbosity);
			out << YAML::Key << "energy balance" << YAML::Value << io::FormatScientific(balance);
			out << YAML::Key << "cycle time" << YAML::Value << io::FormatTimeString(cycle_time);
			// solve time: step time without diagnostics (max over ranks); sweeps: number
			// of transport solves and their summed time; peak rss max: the step's peak
			// RSS of the largest rank [GB] (as steps.csv peak_rss_max)
			out << YAML::Key << "solve time" << YAML::Value << io::FormatTimeString(solve_time);
			out << YAML::Key << "sweeps" << YAML::Value << YAML::Flow << YAML::BeginMap;
				out << YAML::Key << "count" << YAML::Value << sweep_records.size();
				out << YAML::Key << "time" << YAML::Value << io::FormatTimeString(phases[0]);
			out << YAML::EndMap;
			out << YAML::Key << "peak rss max [GB]" << YAML::Value << io::FormatScientific(mem_max[0] / 1e9);
			out << YAML::Key << "elapsed time" << YAML::Value << io::FormatTimeString(wall_timer.RealTime());
		out << YAML::EndMap << YAML::Newline;

		// warn if max cycles reached 
		if (cycle == max_cycles and root) 
			MFEM_WARNING("max cycles reached. simulation end time not equal to final time"); 

		// end time integration 
		if (done) break; 
	}
	out << YAML::EndSeq; // time integration sequence

	// run totals of the per step diagnostics (times are max over processors per step)
	// keys: cycles, summed solve / sweep / diagnostics times, total transport
	// solves, the run's peak RSS of the largest rank [GB], and the diagnostics dir
	out << YAML::Key << "run summary" << YAML::Value << YAML::BeginMap;
		out << YAML::Key << "cycles" << YAML::Value << cycle;
		out << YAML::Key << "solve time" << YAML::Value << io::FormatTimeString(total_solve_time);
		out << YAML::Key << "sweep time" << YAML::Value << io::FormatTimeString(total_sweep_time);
		out << YAML::Key << "sweeps" << YAML::Value << total_sweeps;
		out << YAML::Key << "diagnostics time" << YAML::Value << io::FormatTimeString(total_diag_time);
		out << YAML::Key << "peak rss max [GB]" << YAML::Value << io::FormatScientific(run_peak_rss / 1e9);
		if (!diag_dir.empty()) out << YAML::Key << "diagnostics" << YAML::Value << io::ResolveRelativePath(diag_dir);
	out << YAML::EndMap;

	// print the "log" variable to YAML map 
	if (log.size()) {
		out << YAML::Key << "log" << YAML::Value << log;
	}

	if (value_log.size()) {
		out << YAML::Key << "value log" << YAML::Value;
		io::PrintMapScientific(out, value_log);
	}

	// print logs persistent across all time steps 
	if (io::TimingLogPersistent.size()) {
		out << YAML::Key << "timings" << YAML::Value;
		io::PrintTimingMap(out, io::TimingLogPersistent);
	}
	if (io::EventLogPersistent.size()) {
		out << YAML::Key << "event log" << YAML::Value << io::EventLogPersistent;
	}

	// --- clean up hanging pointers --- 
	for (int i=0; i<nattr; i++) { delete total_list[i]; } 
	for (int i=0; i<nattr; i++) { delete source_list[i]; }
	for (int i=0; i<nbattr; i++) { delete inflow_list[i]; }
	for (int i=0; i<nbattr; i++) { delete inflow_base_list[i]; }
	// BlockMomentDiscretization has no virtual destructor, delete through the derived type
	if (auto *ldg = dynamic_cast<BlockLDGDiscretization*>(lo_disc.get())) { lo_disc.release(); delete ldg; }
	if (auto *p1 = dynamic_cast<P1Discretization*>(lo_disc.get())) { lo_disc.release(); delete p1; }

	wall_timer.Stop(); 
	double wall_time = wall_timer.RealTime(); 
	out << YAML::Key << "wall time" << YAML::Value << io::FormatTimeString(wall_time); 

	// --- end yaml output --- 
	out << YAML::EndMap << YAML::Newline; 
}
