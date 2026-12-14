-- Near-vacuum source: a ray effect benchmark for S_N discretisations.
--
-- A hot, optically thick square in a nearly transparent, cold box with
-- vacuum-like (cold source) boundaries on all four sides. Radiation streams
-- out of the hot square along the discrete ordinates, so a fixed S_N
-- quadrature produces the classic ray pattern in the far field, which fades
-- only as the number of directions grows. This is the hardest case for the
-- angular compression: in the near-void the intensity at a point is sharply
-- peaked in direction, so the TT ranks in angle are expected to grow with the
-- quadrature, while energy stays cheap.
--
--   domain [0, 4]^2 cm, hot square [1.75, 2.25]^2 cm at the centre
--   background: sigma = 1e-3 /cm, rho = 0.01, cv = 1e15 erg/g/eV, T = 3 eV
--   source:     sigma = 1e2 /cm,  rho = 10,   cv = 1e14 erg/g/eV, T = 100 eV
--   boundaries: inflow at the background temperature (3 eV) on all sides
--   time:       fixed dt = 2e-11 s to 2e-10 s (10 steps), as in the deck
--
-- The benchmark is gray. Here the opacities are constant in every group
-- (as the hohlraum cavity), so each group carries the gray physics and the
-- group count only tests the energy compression. Groups: environment variable
-- VAC_GROUPS (default 25), log spaced on [1e-2, 1e5] eV. The heat capacities
-- (rho cv = 1e13 background, 1e15 source) keep both materials nearly fixed,
-- so the radiation field is a near-steady streaming pattern.
--
-- The background is 3 eV rather than 1 eV: with 1 eV the dynamic range of E is
-- ~1e8 and an LO solve can drive ray-shadow cells to E ~ 0. Mesh: VAC_CELLS cells
-- per side (default 64). Other
-- options can be overridden with -l, e.g. sn.order = 48.
local input_dir = debug.getinfo(1, "S").source:match("^@(.*/)") or "./"
dofile(input_dir .. "common.lua")
local G = tonumber(os.getenv("VAC_GROUPS")) or 25
local N = tonumber(os.getenv("VAC_CELLS")) or 64
local L, s = 4.0, 0.25          -- domain side and half width of the hot square [cm]
local T_src, T_bg = 100.0, 3.0  -- eV

mesh = {
	extents = {L, L},
	num_elements = {N, N},
}
sn = {
	type = "product",
	polar_type = "legendre",
	order = 16,
	azimuthal_order = 16,
}
energy = {
	min = 1e-2,
	max = 1e5,
	num_groups = G,
	spacing = "log",
}
-- the deck gives specific heats in erg/g/eV; allium forms rho*cv
materials = {
	background = {
		total = {
			type = "constant",
			values = constant_groups(G, 1e-3),
		},
		heat_capacity = 1e15,
		density = 0.01,
		source = 0.0,
	},
	source = {
		total = {
			type = "constant",
			values = constant_groups(G, 1e2),
		},
		heat_capacity = 1e14,
		density = 10.0,
		source = 0.0,
	},
}

local function in_source(x, y)
	return math.abs(x - 0.5*L) < s and math.abs(y - 0.5*L) < s
end

function material_map(x, y, z)
	if in_source(x, y) then return "source" end
	return "background"
end

function initial_condition(x, y, z)
	if in_source(x, y) then return T_src end
	return T_bg
end

boundary_conditions = {
	cold = { type = "inflow", value = T_bg },
}

function boundary_map(x, y, z)
	return "cold"
end

driver = make_driver({
	time_step = 2e-11,
	final_time = 2e-10,
})

output = {
	root = "vacuum_source",
	-- field dumps (diagnostics/fields_<n>.csv) at mid run and at the end
	visualization = {
		type = "paraview",
		times = {1e-10, 2e-10},
	},
}
