-- Planar multigroup mock hohlraum from Hammer, Park, and Chacon,
-- J. Comput. Phys. 386 (2019), Section 3.2 and Figure 6.
--
-- 0.65 cm x 1.4 cm, dx = dy = 1/60 cm so every wall edge lies on a mesh line.
-- Two materials: a near-void cavity (constant sigma = 1e-8, rho = 1e-3) and a
-- dense wall with the Fleck-Cummings opacity rho*alpha*(1 - exp(-E/T))/E^3,
-- alpha = 1e12. Driven by a 300 eV source on y = 0, reflective axis at x = 0,
-- vacuum at x = 0.65 and y = 1.4. 100 log spaced groups on [1e-3, 1e6] eV.
--
-- The group count is set by the environment variable HOHLRAUM_GROUPS
-- (default 100) because the cavity's constant opacity table must have one
-- entry per group, and lua commands given with -l run after this file.
-- Other options can be overridden with -l, e.g. sn.order = 8 or
-- driver.final_time = 1e-9.

local input_dir = debug.getinfo(1, "S").source:match("^@(.*/)") or "./"
dofile(input_dir .. "common.lua")

local G = tonumber(os.getenv("HOHLRAUM_GROUPS")) or 100

mesh = {
	extents = {0.65, 1.4},
	num_elements = {39, 84},
}

sn = {
	type = "product",
	polar_type = "legendre",
	order = 12,
	azimuthal_order = 12,
}

energy = {
	min = 1e-3,
	max = 1e6,
	num_groups = G,
	spacing = "log",
}

-- the paper gives specific heat in erg/g/eV; allium forms rho*cv
materials = {
	cavity = {
		total = {
			type = "constant",
			values = constant_groups(G, 1e-8),
		},
		heat_capacity = 1e12,
		density = 1e-3,
		source = 0.0,
	},
	wall = {
		total = {
			type = "analytic",
			coef = 1e12,
			nrho = 1,
			nT = 0,
		},
		heat_capacity = 3e12,
		density = 1.0,
		source = 0.0,
	},
}

local function is_wall(x, y)
	return y >= 1.35
		or (x >= 0.60 and y >= 0.10)
		or (x < 0.45 and y >= 0.10 and y < 0.15)
		or (x < 0.45 and y >= 0.55 and y < 0.95)
end

function material_map(x, y, z)
	if is_wall(x, y) then return "wall" end
	return "cavity"
end

function initial_condition(x, y, z)
	return 1.0
end

boundary_conditions = {
	axis = { type = "reflective" },
	drive = { type = "inflow", value = 300.0 },
	vacuum = { type = "vacuum" },
}

function boundary_map(x, y, z)
	if x < 1e-10 then return "axis" end
	if y < 1e-10 then return "drive" end
	return "vacuum"
end

-- dt starts at 1e-12 and grows by 1.1 per step to 5e-12
driver = make_driver({
	time_step = 1e-12,
	time_step_function = function(time, dt)
		return math.min(1.1*dt, 5e-12)
	end,
	-- 6e-9 (was 1e-8): by then the interesting dynamics are over and the whole
	-- domain is heating up
	final_time = 6e-9,
})

output = {
	root = "hohlraum",
	-- every 2.5e-10 s (24 writes); each write also dumps diagnostics/fields_<n>.csv
	visualization = {
		type = "paraview",
		times = (function()
			local t = {}
			for i = 1, 24 do t[i] = 2.5e-10*i end
			return t
		end)(),
	},
	tracer = {
		locations = {
			{0.325, 0.025},
			{0.525, 0.3083333333333333},
			{0.525, 0.7583333333333333},
			{0.225, 0.5083333333333333},
			{0.225, 1.1083333333333334},
			{0.225, 0.7583333333333333},
		},
	},
}
