-- Multigroup crooked pipe. Same geometry, boundary conditions, densities and
-- heat capacities as allium's inputs/scallion/crooked_pipe.lua (gray,
-- sigma = 0.2 in the pipe and 2000 in the wall), with frequency dependent
-- Fleck-Cummings opacities
--
--   sigma(E) = coef rho (1 - exp(-E/T)) / E^3.
--
-- The coefficients are chosen so that at E = 300 eV the pipe has sigma = 0.2
-- and the wall sigma = 2000, i.e. the gray contrast of 1e4 holds near the
-- peak of a 100 eV Planckian. Low energy photons are trapped in both
-- materials, high energy photons from the 500 eV source stream through the
-- wall, so the solution has strong angular and spectral structure.
--
-- The group count is set by the environment variable CP_GROUPS (default 50),
-- or with -l "energy.num_groups = 32".

local input_dir = debug.getinfo(1, "S").source:match("^@(.*/)") or "./"
dofile(input_dir .. "common.lua")

local G = tonumber(os.getenv("CP_GROUPS")) or 50

mesh = {
	extents = {7, 2},
	num_elements = {140, 40},
}

sn = {
	type = "product",
	polar_type = "legendre",
	order = 8,
	azimuthal_order = 8,
}

energy = {
	min = 1e-2,
	max = 1e5,
	num_groups = G,
	spacing = "log",
}

-- coef such that sigma(300 eV) = target at density rho, ignoring the
-- stimulated emission factor (1 - exp(-E/T)), which is close to 1 there
local function fc_coef(target, rho)
	return target * 300^3 / rho
end

materials = {
	pipe = {
		total = {
			type = "analytic",
			coef = fc_coef(0.2, 1e-2),
			nrho = 1,
			nT = 0,
		},
		heat_capacity = 1e12,
		density = 1e-2,
		source = 0.0,
	},
	wall = {
		total = {
			type = "analytic",
			coef = fc_coef(2000, 10),
			nrho = 1,
			nT = 0,
		},
		heat_capacity = 1e12,
		density = 10,
		source = 0.0,
	},
}

function material_map(x, y, z)
	local r = "wall"
	if y < 0.5 then r = "pipe" end
	if x > 2.5 and x < 4.5 and y < 1.5 then r = "pipe" end
	if x > 3 and x < 4 and y < 1 then r = "wall" end
	return r
end

function initial_condition(x, y, z)
	return 50
end

boundary_conditions = {
	source = { type = "inflow", value = 500 },
	vacuum = { type = "vacuum" },
	bottom = { type = "reflective" },
}

function boundary_map(x, y, z)
	if y < 1e-10 then return "bottom" end
	if x < 1e-10 and y < 0.5 then return "source" end
	return "vacuum"
end

driver = make_driver({
	time_step = 1e-10,
	final_time = 5e-7,
})

output = {
	root = "crooked_pipe_mg",
	-- 1e-9, 1e-8, then every 2.5e-8 s; each write also dumps
	-- diagnostics/fields_<n>.csv
	visualization = {
		type = "paraview",
		times = (function()
			local t = {1e-9, 1e-8}
			for i = 1, 20 do t[#t+1] = 2.5e-8*i end
			return t
		end)(),
	},
	tracer = {
		locations = {
			{1 + 1/60, 0.0},
			{3.5 + 1/60, 1.5 - 1/60},
			{3.5 + 1/60, 1.5 + 1/60},
			{6 + 1/60, 0.0},
			{3.0 - 1/60, 0.0},
			{3.0 + 1/60, 0.0},
			{4.0 - 1/60, 0.0},
			{4.5 + 1/60, 0.0},
		},
	},
}
