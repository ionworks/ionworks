"""A pybamm.Simulation whose solve runs on Ionworks compute."""

from collections.abc import Iterable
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
    ) -> RemoteSolution | list[RemoteSolution] | pybamm.Solution | list[Any]:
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
        inputs : dict or list of dict, optional
            Values for input parameters (``"[input]"`` entries), by parameter name.
            They are sent as the run's design parameters, so runs that differ only
            in their inputs share one parameterized model. A list solves once per
            entry, as pybamm does, in one batch request, and returns a list.
        initial_soc : float
            Initial state of charge as a fraction between 0 and 1. Required for a
            remote solve: the server sets the start state from it rather than from
            the parameter set's initial concentrations, as a local solve would.
        **kwargs
            Other ``pybamm.Simulation.solve`` arguments are not supported yet and
            raise ``NotImplementedError`` (``showprogress`` is accepted and ignored).

        Returns
        -------
        RemoteSolution, list of RemoteSolution, or pybamm.Solution
            The submitted simulation, which waits for the run the first time a
            variable or ``t`` is read; one per entry when ``inputs`` is a list; what
            ``pybamm.Simulation.solve`` returns in local mode.
        """
        if is_local():
            inputs = kwargs.get("inputs")
            if isinstance(inputs, list) and initial_soc is not None:
                # pybamm's initial-state step takes one inputs dict, so a list fails
                # there; solve each, so a script runs the same in both modes.
                rest = {k: v for k, v in kwargs.items() if k != "inputs"}
                solutions = [
                    super(Simulation, self).solve(
                        t_eval, solver, initial_soc=initial_soc, inputs=one, **rest
                    )
                    for one in inputs
                ]
                self._solution = solutions
                return solutions
            return super().solve(t_eval, solver, initial_soc=initial_soc, **kwargs)
        kwargs.pop("showprogress", None)
        inputs = kwargs.pop("inputs", None)
        _check_remote_solve("solve", kwargs, initial_soc)
        if isinstance(inputs, list):
            self._solution = _submit_batch(
                [self] * len(inputs), t_eval, initial_soc, inputs, solver
            )
            return self._solution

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
        _log_links(client, [self._solution], project_id)
        return self._solution


def _check_remote_solve(
    method: str, unsupported: Iterable[str], initial_soc: float | None
) -> None:
    """Refuse a remote ``method`` call the server cannot run as described.

    Every unsupported argument changes what is simulated, and silently dropping it
    would run something other than what the caller described.
    """
    if names := sorted(unsupported):
        raise NotImplementedError(
            f"ionworks.pybamm does not support these {method}() arguments yet: "
            + ", ".join(names)
        )
    if initial_soc is None:
        raise ValueError(
            f"ionworks.pybamm needs initial_soc for a remote solve, e.g. "
            f"{method}([0, 3600], initial_soc=1). Set IONWORKS_PYBAMM_LOCAL=1 to "
            "solve locally from the parameter set's initial state instead."
        )


def _submit_batch(
    sims: list[pybamm.Simulation],
    t_eval: Any,
    initial_soc: float,
    inputs: dict | list[dict] | None,
    solver: Any = None,
) -> list[RemoteSolution]:
    """Submit ``sims`` with the configured client and log each run's link."""
    client = get_client()
    project_id = get_project_id()
    settings = get_settings()
    solutions = client.simulation.submit_batch(
        sims,
        t_eval,
        initial_soc=initial_soc,
        inputs=inputs,
        solver=solver,
        project_id=project_id,
        timeout=settings.timeout,
        poll_interval=settings.poll_interval,
    )
    _log_links(client, solutions, project_id)
    return solutions


def _log_links(client: Any, solutions: list[RemoteSolution], project_id: str) -> None:
    """Log each run's web-app link at submission, so it can be followed there."""
    for solution in solutions:
        logger.info(
            "Ionworks simulation: %s",
            client.urls.simulation(solution.simulation_id, project_id=project_id),
        )
