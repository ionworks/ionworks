"""A pybamm.Simulation whose solve runs on Ionworks compute."""

import logging
from typing import Any

import pybamm

from ..api import RemoteSolution
from ._config import get_client, get_project_id, get_settings, is_local

logger = logging.getLogger(__name__)


class Simulation(pybamm.Simulation):
    """A pybamm.Simulation whose ``solve`` runs on Ionworks compute.

    Construct it exactly like ``pybamm.Simulation``. ``solve`` hands the simulation
    to ``client.simulation.submit`` and returns its
    :class:`~ionworks.RemoteSolution` at once. An identical earlier run in the same
    project is reused instead of re-solved.
    """

    def solve(
        self,
        t_eval: Any = None,
        solver: Any = None,
        initial_soc: float | None = None,
        **kwargs: Any,
    ) -> RemoteSolution | pybamm.Solution:
        """Submit the run to Ionworks and return its solution without waiting.

        In local mode (``configure(local=True)`` or ``IONWORKS_PYBAMM_LOCAL=1``) this
        is ``pybamm.Simulation.solve`` unchanged, returning a ``pybamm.Solution``.

        Parameters
        ----------
        t_eval : array-like, optional
            Required without an experiment, starting at 0; the run lasts until its
            last value.
        solver : pybamm.BaseSolver, optional
            Replaces the constructor's solver for this run. The server runs
            ``IDAKLUSolver``, ``AlgebraicSolver`` and ``NonlinearSolver``.
        inputs : dict, optional
            Values for input parameters (``"[input]"`` entries), by parameter name.
            They are sent as the run's design parameters, so runs that differ only
            in their inputs share one parameterized model.
        initial_soc : float
            Initial state of charge as a fraction between 0 and 1. Required for a
            remote solve: the server sets the start state from it rather than from
            the parameter set's initial concentrations, as a local solve would.
        **kwargs
            Other ``pybamm.Simulation.solve`` arguments are not supported yet and
            raise ``NotImplementedError`` (``showprogress`` is accepted and ignored).

        Returns
        -------
        RemoteSolution or pybamm.Solution
            The submitted simulation, which waits for the run the first time a
            variable or ``t`` is read; a ``pybamm.Solution`` in local mode.
        """
        if is_local():
            return super().solve(t_eval, solver, initial_soc=initial_soc, **kwargs)
        kwargs.pop("showprogress", None)
        inputs = kwargs.pop("inputs", None)
        # Every other pybamm argument changes what is simulated, and silently
        # dropping it would run something other than what the caller described.
        if kwargs:
            raise NotImplementedError(
                "ionworks.pybamm does not support these solve() arguments yet: "
                + ", ".join(sorted(kwargs))
            )
        if initial_soc is None:
            raise ValueError(
                "ionworks.pybamm needs initial_soc for a remote solve, e.g. "
                "sim.solve([0, 3600], initial_soc=1). Set IONWORKS_PYBAMM_LOCAL=1 to "
                "solve locally from the parameter set's initial state instead."
            )

        client = get_client()
        project_id = get_project_id()
        settings = get_settings()
        self._solution = client.simulation.submit(
            self,
            t_eval,
            initial_soc=initial_soc,
            inputs=inputs,
            solver=solver,
            project_id=project_id,
            timeout=settings.timeout,
            poll_interval=settings.poll_interval,
        )
        # Logged at submission, so the run can be followed in the web app.
        logger.info(
            "Ionworks simulation: %s",
            client.urls.simulation(self._solution.simulation_id, project_id=project_id),
        )
        return self._solution
