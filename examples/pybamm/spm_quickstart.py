"""Solve an SPM on Ionworks compute with an unchanged PyBaMM script.

Set IONWORKS_API_KEY (or IONWORKS_API_TOKEN) and IONWORKS_PROJECT_ID first. Running
the script a second time reuses the stored simulation instead of solving again.
"""

import ionworks.pybamm as pybamm

model = pybamm.lithium_ion.SPM()
# Variables beyond the defaults are kept on the solver, as in PyBaMM.
solver = pybamm.IDAKLUSolver(
    output_variables=["X-averaged negative particle surface concentration [mol.m-3]"]
)
sim = pybamm.Simulation(
    model, parameter_values=pybamm.ParameterValues("Chen2020"), solver=solver
)
sol = sim.solve([0, 3600], initial_soc=1)

print("simulation:", sol.simulation_id)
print("voltage:", sol["Voltage [V]"].entries[:5], "...")
conc = sol["X-averaged negative particle surface concentration [mol.m-3]"]
print("x-averaged negative surface concentration:", conc.entries[:5], "...")
sol.plot(["Voltage [V]", "Current [A]"])
