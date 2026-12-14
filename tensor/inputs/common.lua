-- Shared SMM (HOLO) solver and driver settings for the tensor_green demo
-- problems in this directory. Loaded by each input with
--   dofile(input_dir .. "common.lua")
-- The same inputs run with allium's dense green, so dense and tensor runs
-- differ only by driver.tensor_sweep.

energy_balance_solver = {
	reltol = 1e-10,
	max_iter = 40,
	iterative_mode = true,
	print_level = -1
}

smm = {
	type = "ldg",
	consistent = true,
	reset_to_ho = true,
	-- floor the LO radiation energy at 1e-10 after each LO solve; without it the
	-- unlimited DG solution has large regions of negative E
	floor_E = true,
	opacity_integration = "outer",
	sigmaF_weight = "rosseland",
	solver = {
		type = "cg",
		abstol = 1e-10,
		reltol = 1e-10,
		max_iter = 40,
		iterative_mode = true,
		print_level = -1,
	},
	ho_solver = {
		reltol = 1e-3,
		max_iter = 40,
	},
	lo_solver = {
		reltol = 1e-3,
		max_iter = 20,
	},
	energy_balance_solver = energy_balance_solver
}

-- discretization shared by all demo problems. No negative flux fixup: the
-- tensor sweep has none, and dense and tensor runs should solve the same
-- discrete problem.
function make_driver(t)
	local d = {
		fe_order = 1,
		sigma_fe_order = 0,
		gray_sigma_fe_order = 1,
		basis_type = "lobatto",
		lump = 7,
	}
	for k, v in pairs(t) do d[k] = v end
	return d
end

-- table of n copies of v (constant multigroup opacity)
function constant_groups(n, v)
	local t = {}
	for g = 1, n do t[g] = v end
	return t
end
