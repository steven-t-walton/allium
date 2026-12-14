-- Multigroup ICF-inspired lattice benchmark from Brunner (LLNL-TR-858450),
-- Cartesian half domain of Olivier, Warsa, and Park. This is allium's
-- inputs/scallion/brunner.lua (17 groups, four materials with Brunner
-- edge/line opacities, S8 product quadrature) with the demo solver settings
-- of common.lua, and, for scaling studies, a log spaced group grid:
-- with the environment variable LATTICE_GROUPS set, the published 17 groups
-- are replaced by LATTICE_GROUPS log spaced groups on [1e-8, 45000] eV.

local input_dir = debug.getinfo(1, "S").source:match("^@(.*/)") or "./"
local allium_inputs = os.getenv("ALLIUM_INPUTS")
	or (input_dir .. "../../inputs/scallion/") -- allium/inputs/scallion, next to allium/tensor
dofile(allium_inputs .. "brunner.lua")
dofile(input_dir .. "common.lua")

local G = tonumber(os.getenv("LATTICE_GROUPS"))
if G then
	energy = {
		min = 1e-8,
		max = 45000,
		num_groups = G,
		spacing = "log",
	}
end

-- brunner.lua's fixup is replaced by tensor_green's default (zero and scale,
-- psi_min = 0, the same setting), applied by the dense and the tensor sweep
driver.fixup = nil
output.root = "lattice"
-- final time 1.5e-8 (brunner.lua: 5e-8): by then the radiation has crossed the
-- domain and the interesting dynamics are over. Writes every 5e-10 s (30), plus
-- 1e-10; each write also dumps diagnostics/fields_<n>.csv
driver.final_time = 1.5e-8
output.visualization.times = {1e-10}
for i = 1, 30 do output.visualization.times[#output.visualization.times+1] = 5e-10*i end
