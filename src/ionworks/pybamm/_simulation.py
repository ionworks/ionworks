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
        save_at_cycles: int | list[int] | None = None,
        calc_esoh: bool | None = None,
        starting_solution: Any = None,
        initial_soc: float | str | None = None,
        direction: str | None = None,
        callbacks: Any = None,
        showprogress: bool = False,
        inputs: dict | list[dict] | None = None,
        t_interp: Any = None,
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
        save_at_cycles : int or list of int, optional
            Which cycles the solution keeps, as in pybamm; ``summary_variables``
            still covers every cycle.
        calc_esoh : bool, optional
            Whether ``summary_variables`` include the eSOH variables, as in pybamm.
            Defaults to the model's ``calc_esoh``.
        initial_soc : float or str, optional
            Initial state of charge as a fraction between 0 and 1, or a start
            voltage such as ``"4.0 V"``, as in pybamm. Omitted, the run
            starts from the parameter set's initial concentrations, as in pybamm;
            remotely that needs a full-cell lithium-ion model with one particle
            phase per electrode and a stoichiometry-based OCP.
        direction : {"charge", "discharge"}, optional
            With ``initial_soc``, starts each hysteresis electrode on the OCP branch
            that direction leaves it on, as in pybamm. It has no effect on a model
            without OCP hysteresis, or without ``initial_soc``.
        inputs : dict or list of dict, optional
            Values for input parameters (``"[input]"`` entries), by parameter name.
            They are sent as the run's design parameters, so runs that differ only
            in their inputs share one parameterized model. A list solves once per
            entry, as pybamm does, in one batch request, and returns a list.
        t_interp : array-like, optional
            Times to record the solution at instead of the solver's own, as in
            pybamm; only without an experiment.
        starting_solution, callbacks : optional
            Not supported remotely yet: they raise ``NotImplementedError``.
        showprogress : bool, optional
            Accepted and ignored remotely.
        **kwargs
            Other ``pybamm.Simulation.solve`` arguments, which raise
            ``NotImplementedError`` remotely.

        Returns
        -------
        RemoteSolution, list of RemoteSolution, or pybamm.Solution
            The submitted simulation, which waits for the run the first time a
            variable or ``t`` is read; one per entry when ``inputs`` is a list; what
            ``pybamm.Simulation.solve`` returns in local mode.
        """
        args = {
            "save_at_cycles": save_at_cycles,
            "calc_esoh": calc_esoh,
            "starting_solution": starting_solution,
            "initial_soc": initial_soc,
            "direction": direction,
            "callbacks": callbacks,
            "showprogress": showprogress,
            "t_interp": t_interp,
            **kwargs,
        }
        if is_local():
            if isinstance(inputs, list) and initial_soc is not None:
                # pybamm's initial-state step takes one inputs dict, so a list fails
                # there; solve each, so a script runs the same in both modes.
                solutions = [
                    super(Simulation, self).solve(t_eval, solver, inputs=one, **args)
                    for one in inputs
                ]
                self._solution = solutions
                return solutions
            return super().solve(t_eval, solver, inputs=inputs, **args)
        given = {"starting_solution": starting_solution, "callbacks": callbacks}
        _check_remote_solve(
            "solve", [*kwargs, *(name for name, v in given.items() if v is not None)]
        )
        if isinstance(inputs, list):
            self._solution = _submit_batch(
                [self] * len(inputs),
                t_eval,
                initial_soc,
                inputs,
                solver,
                calc_esoh,
                save_at_cycles,
                direction,
                t_interp=t_interp,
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
            calc_esoh=calc_esoh,
            save_at_cycles=save_at_cycles,
            direction=direction,
            t_interp=t_interp,
            project_id=project_id,
            force_rerun=settings.force_rerun,
            timeout=settings.timeout,
            poll_interval=settings.poll_interval,
        )
        _log_links(client, [self], [self._solution], project_id)
        return self._solution


def _check_remote_solve(method: str, unsupported: Iterable[str]) -> None:
    """Refuse a remote ``method`` call the server cannot run as described.

    Every unsupported argument changes what is simulated, and silently dropping it
    would run something other than what the caller described.
    """
    if names := sorted(unsupported):
        raise NotImplementedError(
            f"ionworks.pybamm does not support these {method}() arguments yet: "
            + ", ".join(names)
        )


def _submit_batch(
    sims: list[pybamm.Simulation],
    t_eval: Any,
    initial_soc: float | str | None,
    inputs: dict | list[dict] | None,
    solver: Any = None,
    calc_esoh: bool | None = None,
    save_at_cycles: int | list[int] | None = None,
    direction: str | None = None,
    t_interp: Any = None,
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
        calc_esoh=calc_esoh,
        save_at_cycles=save_at_cycles,
        direction=direction,
        t_interp=t_interp,
        project_id=project_id,
        force_rerun=settings.force_rerun,
        timeout=settings.timeout,
        poll_interval=settings.poll_interval,
    )
    _log_links(client, sims, solutions, project_id)
    return solutions


def _log_links(
    client: Any,
    sims: list[pybamm.Simulation],
    solutions: list[RemoteSolution],
    project_id: str,
) -> None:
    """Log each run's web-app link at submission, so it can be followed there.

    A link names the run's parameterized model, which takes a request to learn. Runs
    of one simulation share theirs, so a sweep asks once, and nothing is asked while
    the links would not be shown.
    """
    if not logger.isEnabledFor(logging.INFO):
        return
    model_of: dict[int, str | None] = {}
    for sim, solution in zip(sims, solutions, strict=True):
        if id(sim) not in model_of:
            model_of[id(sim)] = client.simulation.get(
                solution.simulation_id, summary=True
            ).get("parameterized_model_id")
        logger.info(
            "Ionworks simulation: %s",
            client.urls.simulation(
                solution.simulation_id,
                parameterized_model_id=model_of[id(sim)],
                project_id=project_id,
            ),
        )
