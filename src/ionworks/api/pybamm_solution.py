"""The result of a pybamm simulation run on Ionworks, read like a pybamm.Solution."""

import base64
from concurrent.futures import Future, ThreadPoolExecutor
from functools import cached_property
import html
from itertools import pairwise
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from typing import Any
import warnings
import weakref

import numpy as np

from ._pybamm_ucp import AMBIENT_COLUMN, outside_ramps
from .errors import IonworksError

_TIME = "Time [s]"
#: Warnings skip these frames, so they point at the caller's code.
_PACKAGE_DIR = str(Path(__file__).parents[1])
#: Name fragments of the variables pybamm's voltage-components plot stacks.
_VOLTAGE_COMPONENT_TERMS = (
    "overpotential [V]",
    "ohmic losses [V]",
    "open-circuit potential [V]",
    "open-circuit voltage [V]",
)
_STEP = "Step count"
_CYCLE = "Cycle count"
#: The metric holding the solver failure a run stopped at, keeping what solved.
_SOLVER_ERROR = "Solver error"

#: Values one spatial-variable request may return, as the server caps them.
_MAX_SPATIAL_VALUES = 2_000_000
#: Times one spatial-variable request may ask for.
_MAX_SPATIAL_REQUEST_TIMES = 20_000
#: Values one solution, cycle or step reads of a spatial variable; past it the read is
#: sampled, with a warning.
_MAX_SPATIAL_VIEW_VALUES = 10_000_000


class RemoteVariable:
    """One scalar variable of a remote solution, over the solution's time points.

    Parameters
    ----------
    t : numpy.ndarray
        Solution times in seconds.
    entries : numpy.ndarray
        Variable values at those times.
    """

    def __init__(self, t: np.ndarray, entries: np.ndarray) -> None:
        self._t = t
        self.entries = entries
        #: Alias of ``entries``, as on ``pybamm.ProcessedVariable``.
        self.data = entries
        #: Number of spatial axes, and the (empty) domains, as on
        #: ``pybamm.ProcessedVariable``.
        self.dimensions = 0
        self.domain: list[str] = []
        self.domains: dict[str, list[str]] = {}

    def __call__(self, t: Any) -> np.ndarray:
        """Linearly interpolate the variable at time(s) ``t`` in seconds."""
        return np.interp(t, self._t, self.entries)


class RemoteSpatialVariable:
    """A variable on a 1D or 2D mesh of a remote solution, read like pybamm's.

    ``entries`` is laid out as ``pybamm.ProcessedVariable.entries``: the spatial axes
    in pybamm's order, then time (``x``, then ``t`` for an electrolyte concentration;
    ``r``, ``x``, then ``t`` for a particle concentration), at the solution's times.
    Between those times it is interpolated linearly, where pybamm interpolates the
    solver output (cubically, with ``IDAKLUSolver``).

    Parameters
    ----------
    meta : dict
        The ``/simulations/{id}/spatial-variable`` response, without its values.
    t : numpy.ndarray
        The solution's times in seconds.
    entries : numpy.ndarray
        The values at ``t``, time last.
    """

    def __init__(self, meta: dict[str, Any], t: np.ndarray, entries: np.ndarray):
        axes = meta["axes"]
        self.name: str = meta["variable"]
        self.dimensions: int = meta["dimensions"]
        self.domains: dict[str, list[str]] = meta.get("domains") or {}
        self.domain: list[str] = self.domains.get("primary") or [axes[0]["domain"]]
        #: Boundaries between domains on the first axis, in metres.
        self.internal_boundaries = list(meta.get("internal_boundaries") or [])
        self._axis_names = [axis["name"] for axis in axes]
        self._points = [np.asarray(axis["points"], dtype=float) for axis in axes]
        self._bases = [_basis(axis) for axis in axes]
        # As pybamm, ``*_dim_pts`` are the points plots span: the mesh edges, or
        # evenly spaced radii along a polynomial basis.
        self.first_dimension: str = axes[0]["name"]
        self.first_dim_pts = (
            np.asarray(axes[0]["edges"], dtype=float)
            if self._bases[0] is None
            else self._bases[0].plot_points
        )
        if self.dimensions == 2:
            self.second_dimension: str = axes[1]["name"]
            self.second_dim_pts = np.asarray(axes[1]["edges"], dtype=float)
        #: The solution's times in seconds.
        self.t_pts = np.asarray(t, dtype=float)
        self.entries = entries
        #: Alias of ``entries``, as on ``pybamm.ProcessedVariable``.
        self.data = entries

    def __call__(
        self,
        t: Any = None,
        x: Any = None,
        r: Any = None,
        y: Any = None,
        z: Any = None,
        R: Any = None,
        fill_value: float = np.nan,
    ) -> np.ndarray:
        """Evaluate the variable at time(s) ``t`` and spatial points.

        As ``pybamm.ProcessedVariable.__call__``: a scalar coordinate drops its axis
        and an array keeps it, every mesh point is returned when no spatial point is
        given, and times after the end are ``fill_value``. A mesh axis interpolates
        linearly, extrapolating to the mesh edges, and an omitted one carries
        pybamm's extrapolated end points. A polynomial-basis axis evaluates the
        polynomial, and an omitted one keeps its own points. Points past either
        are ``fill_value``.

        Parameters
        ----------
        t : float or array-like, optional
            Times in seconds. Defaults to the solution's times.
        x, r, y, z, R : float or array-like, optional
            Points along the variable's spatial axes, in metres.
        fill_value : float, optional
            Value outside the solution's times and the mesh. Defaults to NaN.

        Returns
        -------
        numpy.ndarray
            The values, spatial axes first, then time.

        Raises
        ------
        ValueError
            If a point is given along an axis the variable does not vary along, or a
            time is before the solution's first.
        """
        given = {"x": x, "r": r, "y": y, "z": z, "R": R}
        given = {name: value for name, value in given.items() if value is not None}
        if unknown := sorted(set(given) - set(self._axis_names)):
            raise ValueError(
                f"'{self.name}' varies along {', '.join(self._axis_names)}, not "
                f"{', '.join(unknown)}."
            )
        times = self.t_pts if t is None else np.atleast_1d(np.asarray(t, float))
        if times.size and times.min() < self.t_pts[0] - _tolerance(self.t_pts):
            raise ValueError(
                "The interpolation points must be greater than or equal to the "
                "initial solution time"
            )
        # At the solution's own times, entries keep both sides of a step boundary.
        values = (
            self.entries
            if t is None
            else _interp_axis(
                self.t_pts, self.entries, times, axis=-1, fill_value=fill_value
            )
        )
        # Last axis first, so dropping one leaves the earlier axes' indices intact.
        for axis in reversed(range(self.dimensions) if given else ()):
            name = self._axis_names[axis]
            if self._bases[axis] is not None:
                if name in given:
                    values = self._bases[axis].evaluate(
                        values, given[name], axis, fill_value
                    )
                continue
            points, extended = _extend(self._points[axis], values, axis)
            if name not in given:
                # pybamm keeps an omitted axis on its extrapolation points too, one
                # past each end of the mesh, once any spatial point is given.
                values = extended
                continue
            query = np.asarray(given[name], dtype=float)
            values = _interp_axis(
                points, extended, np.atleast_1d(query), axis=axis, fill_value=fill_value
            )
            if query.ndim == 0:
                values = np.take(values, 0, axis=axis)
        if times.size == 1:
            values = values[..., 0]
        return values


class _Readable:
    """Times, variables and plots, shared by a remote run and its cycles and steps."""

    #: The run whose data this reads, and which of its steps.
    _root: "RemoteSolution"
    _steps: "slice | list[slice]"

    @property
    def t(self) -> np.ndarray:
        """Solution times in seconds."""
        return self._root._report(self._root._stored_t(), self._steps)

    def __getitem__(self, name: str) -> RemoteVariable | RemoteSpatialVariable:
        root = self._root
        if root._read_spatial(name):
            self._read[name] = None
            t, values = root._spatial_view(name, self._steps)
            return RemoteSpatialVariable(root._spatial[name], t, values)
        values = root._report(root._run_values(name), self._steps)
        self._read[name] = None
        return RemoteVariable(self.t, values)

    @property
    def all_models(self) -> list[Any]:
        """The run's model, as ``pybamm.Solution.all_models`` lists a solution's."""
        if self._root._model is None:
            raise _Unsupported(
                f"Simulation {self._root.simulation_id} was not given its model, so "
                "Solution.all_models is unknown."
            )
        return [self._root._model]

    @property
    def data(self) -> dict[str, np.ndarray]:
        """Every variable read so far, by name, as ``pybamm.Solution.data``."""
        return {name: self[name].data for name in self._read}

    @property
    def termination(self) -> str:
        """Why the last step here ended, worded as pybamm words it.

        ``"final time"`` at its duration, ``"event: <name>"`` at a termination or one
        of the model's own events, and ``"Event exceeded in initial conditions"`` for
        a step already finished at its start.
        """
        steps = self._steps
        if isinstance(steps, list):
            steps = steps[-1]
        root = self._root
        return root._termination(range(len(root._step_segments()))[steps][-1])

    def __setstate__(self, state: dict[str, Any]) -> None:
        # Solutions pickled before ``_read`` existed have none.
        self.__dict__.update({"_read": {}, **state})

    def get_data_dict(
        self,
        variables: str | list[str] | None = None,
        short_names: dict[str, str] | None = None,
        cycles_and_steps: bool = True,
    ) -> dict[str, np.ndarray]:
        """Variables as a dict of arrays, as ``pybamm.Solution.get_data_dict``.

        Parameters
        ----------
        variables : str or list of str, optional
            Variables to return. Defaults to those read so far (``data``).
        short_names : dict, optional
            Names to use in place of variable names.
        cycles_and_steps : bool, optional
            Whether to add each point's ``"Cycle"`` and ``"Step"`` number, for a run
            with cycles. Defaults to True.

        Returns
        -------
        dict
            The variables' values by (short) name.
        """
        import pybamm

        return pybamm.Solution.get_data_dict(
            self, variables, short_names, cycles_and_steps
        )

    def _build_missing(self, names: list[str]) -> None:
        """Evaluate every one of ``names`` not stored yet, in one server request.

        pybamm's ``get_data_dict`` and ``QuickPlot`` call this before reading the
        variables one by one.

        Parameters
        ----------
        names : list of str
            The variables about to be read.
        """
        self._root._evaluate_missing(names)

    def save_data(
        self,
        filename: Any = None,
        variables: str | list[str] | None = None,
        to_format: str = "pickle",
        short_names: dict[str, str] | None = None,
    ) -> str | None:
        """Save variables' values, as ``pybamm.Solution.save_data``.

        Parameters
        ----------
        filename : str or path-like, optional
            File to write. Needed for pickle and matlab; csv and json return a
            string without one.
        variables : str or list of str, optional
            Variables to save. Defaults to those read so far (``data``).
        to_format : str, optional
            ``"pickle"`` (default), ``"matlab"``, ``"csv"`` or ``"json"``.
        short_names : dict, optional
            Names to use in place of variable names; matlab needs names of letters,
            digits and underscores only.

        Returns
        -------
        str or None
            The csv or json text when ``filename`` is None, otherwise None.
        """
        import pybamm

        return pybamm.Solution.save_data(
            self, filename, variables, to_format, short_names
        )

    def plot(
        self,
        output_variables: list[str] | None = None,
        show_plot: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Plot variables with ``pybamm.QuickPlot``, as ``pybamm.Solution.plot`` does.

        Parameters
        ----------
        output_variables : list of str, optional
            Variables to plot. Defaults to the model's default plot variables, or
            voltage and current when the model is not known.
        show_plot : bool, optional
            Whether to show the plot. Defaults to True.
        **kwargs
            Other ``pybamm.QuickPlot`` arguments.

        Returns
        -------
        pybamm.QuickPlot
            The plot.
        """
        from ._pybamm_plot import dynamic_plot

        return dynamic_plot(
            self, output_variables=output_variables, show_plot=show_plot, **kwargs
        )

    def plot_voltage_components(self, *args: Any, **kwargs: Any) -> Any:
        """Plot the overpotentials that make up the voltage, as pybamm does.

        Takes ``pybamm.Solution.plot_voltage_components``'s arguments. The components
        are evaluated on Ionworks in one request.
        """
        import pybamm

        model = self.all_models[0]
        # Every scalar overpotential and open-circuit term, a superset of what
        # either layout of the plot reads.
        self._root._evaluate_missing(
            [
                "Time [h]",
                "Voltage [V]",
                "Battery voltage [V]",
                *(
                    name
                    for name, symbol in model.variables.items()
                    if symbol.domain in ([], ["current collector"])
                    and any(term in name for term in _VOLTAGE_COMPONENT_TERMS)
                ),
            ]
        )

        class Holder(pybamm.BaseSimulation):
            # pybamm's plot takes a pybamm.Solution, or any simulation's solution.
            def __init__(self, solution: _Readable) -> None:
                self._solution = solution

        return pybamm.plot_voltage_components(Holder(self), *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        raise _Unsupported(
            f"{type(self).__name__} does not support Solution.{name} yet; index the "
            "solution by variable name instead."
        )


class RemoteSolution(_Readable):
    """A simulation run on Ionworks, read like a ``pybamm.Solution``.

    The first read of ``t`` or a variable waits for the run. As with pybamm's solver
    ``output_variables``, a run that kept only its outputs raises ``KeyError`` for
    any other variable; one that kept its states evaluates it on the server.

    Discharge capacity and energy and both throughputs are pybamm's run-long values,
    not the stored per-step columns of the same names.

    ``cycles`` holds one solution per experiment cycle, and each cycle's ``steps`` one
    per step, as in pybamm.

    Parameters
    ----------
    client : ionworks.api.Client
        API client used to fetch and evaluate variables.
    simulation_id : str
        Id of the submitted simulation.
    period : float or list of list of (float or None), optional
        Recording interval the experiment asked for, in seconds: one for every step,
        or one list per experiment cycle with one entry per step, None keeping the
        stored times. As pybamm does, each step is reported every ``period`` seconds from its
        start plus at its end, interpolating linearly between the server's points
        within the step only, so values are close to a local solve's, not equal.
        Defaults to the stored times.
    timeout : float, optional
        Seconds a read waits for the run, or for a variable's evaluation, before
        raising ``TimeoutError``; the run keeps going, and reading again waits again.
        Set ``timeout`` on the solution to change it. Defaults to 600.
    poll_interval : float, optional
        Seconds between status polls. Defaults to 2.
    project_id : str, optional
        Project the run is in, for its ``url``. Defaults to the client's.
    verbose : bool, optional
        Print a line when a read starts waiting for the run. Defaults to True.
    experiment : bool, optional
        Whether the run came from a ``pybamm.Experiment``. Without one ``cycles`` is
        empty, as for a plain pybamm solve. Defaults to True.
    model : pybamm.BaseModel, optional
        The run's model. With it ``summary_variables`` is pybamm's, over the model's
        summary variables, and a variable is known to be spatial or scalar without
        asking the server; without it any scalar variable can be summarised.
    esoh_solver : pybamm.lithium_ion.ElectrodeSOHSolver, optional
        Solves each cycle's eSOH summary variables locally, as pybamm does. Needs
        ``model``. Defaults to None, for no eSOH variables.
    inputs : dict, optional
        The run's ``"[input]"`` parameter values, for ``esoh_solver``.
    save_at_cycles : int or list of int, optional
        Which cycles to keep, as in ``pybamm.Simulation.solve``: the first and last,
        and every multiple of an int or each listed cycle number (from 1). Cycles
        not kept are None in ``cycles`` and left out of ``t`` and every variable;
        ``summary_variables`` covers them all. Defaults to every cycle.
    planned_cycles : int, optional
        How many cycles the experiment asked for. ``save_at_cycles`` always keeps
        the last of these, as in pybamm, so a run stopped early by its termination
        keeps its last cycle's rows but not the cycle. Defaults to the cycles that
        ran.
    step_ends : list of list of dict, optional
        pybamm's event name for each step's terminations, per cycle (see
        ``_pybamm_ucp.step_ends``), for ``termination``. Without it a step's
        termination is worded from what the server records.
    next_starts : list of list of float or None, optional
        When the scheduled step after each step starts, per cycle, in seconds from
        the run's start (see ``_pybamm_ucp.next_starts``), to fold the rest padding
        a step until then into that step, as pybamm does. Without it that rest is a
        step of its own.
    experiment_limits : dict, optional
        The experiment's ``termination`` (see ``_pybamm_ucp.experiment_limits``),
        for the run's ``termination`` when one of them stopped it.
    """

    def __init__(
        self,
        client: Any,
        simulation_id: str,
        *,
        period: float | list[list[float | None]] | None = None,
        timeout: float = 600,
        poll_interval: float = 2,
        project_id: str | None = None,
        verbose: bool = True,
        experiment: bool = True,
        model: Any = None,
        esoh_solver: Any = None,
        inputs: dict[str, float] | None = None,
        save_at_cycles: int | list[int] | None = None,
        planned_cycles: int | None = None,
        step_ends: list[list[dict[str, str]]] | None = None,
        next_starts: list[list[float | None]] | None = None,
        experiment_limits: dict[str, float] | None = None,
    ) -> None:
        self._root = self
        self._read: dict[str, None] = {}
        self._client = client
        self.simulation_id = simulation_id
        self._period = period
        self.timeout = timeout
        self.poll_interval = poll_interval
        self._project_id = project_id
        self.verbose = verbose
        self._url: str | None = None
        self._experiment = experiment
        self._model = model
        self._esoh_solver = esoh_solver
        self._inputs = inputs or {}
        self._save_at_cycles = save_at_cycles
        self._planned_cycles = planned_cycles
        self._step_ends = step_ends
        self._next_starts = next_starts
        self._experiment_limits = experiment_limits or {}
        #: What ended each stored step, as the server records it, by step count.
        self._step_terminations: dict[int, str] | None = None
        self._columns: _Columns | None = None
        #: The solver failure the run stopped at, as ``(message,)`` once read, with
        #: ``(None,)`` for a run that did not stop at one.
        self._stopped_at: tuple[str | None] | None = None
        #: Spatial variables found so far: the server's description, without values.
        self._spatial: dict[str, dict[str, Any]] = {}
        #: Each spatial variable's stored rows read so far, and its values there.
        self._spatial_rows: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        #: Variables the server said are scalars, when the model could not say.
        self._scalars: set[str] = set()
        #: Per step: the stored rows it spans and the times it is reported at, None
        #: for the stored times.
        self._segments: list[tuple[slice, np.ndarray | None]] | None = None
        #: Per step: whether it was already finished at its start.
        self._skipped = np.zeros(0, dtype=bool)
        #: Per stored cycle: its steps, as a slice of the segments.
        self._cycle_steps: list[slice] = []
        #: The experiment's number for each of ``_cycles``, from 1.
        self._cycle_numbers: list[int] = []
        #: Variables the server could not evaluate, with its reason.
        self._failed: dict[str, str] = {}
        self._cycles: list[RemoteSubSolution] | None = None
        self._complete = False
        #: Reported failed or canceled by a batch poll; its own read says how.
        self._settled = False
        #: The download its batch started ahead of this run's read, held until then.
        self._ahead: Future[Any] | None = None
        #: The stored summary its batch started fetching ahead of this run's read.
        self._summary_ahead: Future[Any] | None = None
        self._batch = _Batch([self])

    def wait(self) -> "RemoteSolution":
        """Block until the run has finished, raising if it failed or timed out.

        Returns
        -------
        RemoteSolution
            This solution, for chaining.

        Raises
        ------
        ionworks.pybamm.RemoteSolverError
            If the solver could not solve the model: a ``pybamm.SolverError``.
        IonworksError
            If the run failed for any other reason, or was canceled.
        TimeoutError
            If the run is still queued or running at ``timeout``.
        """
        if not self._complete:
            self._batch.wait_for(self)
        return self

    def cancel(self) -> bool:
        """Stop the run on Ionworks, so it holds no more credit.

        Reading the solution afterwards raises :class:`IonworksError`, saying the
        run was canceled. A run that has already finished is left as it is.

        Returns
        -------
        bool
            True if this stopped the run, False if it had already finished.

        Raises
        ------
        IonworksError
            If the server refuses the cancel, or cannot find a run still going.
        """
        from .simulation import _RUNNING_STATUSES

        if self._complete:
            return False
        try:
            self._client.post(f"/simulations/{self.simulation_id}/cancel", {})
        except IonworksError as error:
            if error.status_code != 404:
                raise
            # A run that has already finished has no job left to cancel, which the
            # server reports as not found; anything else not found is an error.
            statuses = self._client.simulation.get_statuses([self.simulation_id])
            status = statuses[0].get("status") if statuses else None
            if status is None or status in _RUNNING_STATUSES:
                raise
            # The next read uses what this saw instead of polling again.
            self._complete = status == "completed"
            self._settled = not self._complete
            return False
        self._settled = True
        return True

    @property
    def solver_error(self) -> str | None:
        """The solver failure the run stopped at, or None if it ran to its end.

        A run whose solver failed after its first step keeps the steps solved before
        the failure, as pybamm's experiment solve does, and holds the message here.
        Read before anything else, it reads the run's record, not its time series.
        """
        if self._stopped_at is None:
            if self._columns is None:
                self.wait()
                self._note_stop(
                    _read_solver_error(self._client, self.simulation_id)
                    if self._experiment
                    else None
                )
            else:
                self._note_stop(self._columns.solver_error)
        return self._stopped_at[0]

    def _unknown_stop(self) -> bool:
        """Whether the run may have stopped at a solver failure not yet read.

        Only a run from an experiment can stop at one and keep what solved.
        """
        return self._experiment and self._stopped_at is None

    def _note_stop(self, solver_error: str | None) -> None:
        """Keep the run's solver failure, warning on the first read that finds one.

        Every read path calls this, so a sweep that reads only summaries still hears
        that a run stopped early.

        Parameters
        ----------
        solver_error : str or None
            The solver's message, or None if the run did not stop at a failure.
        """
        if self._stopped_at is not None:
            return
        self._stopped_at = (solver_error,)
        if solver_error is not None:
            # pybamm logs the failure and returns what solved; say so louder, since a
            # sweep reads on past it.
            warnings.warn(
                f"Simulation {self.simulation_id} stopped early: its solver failed, "
                "so it holds only the steps solved before the failure, as pybamm's "
                f"experiment solve returns them.\n{solver_error}",
                skip_file_prefixes=(_PACKAGE_DIR,),
            )

    @property
    def url(self) -> str:
        """Link to the run in the Ionworks web app."""
        if self._url is None:
            self._url = self._client.urls.simulation(
                self.simulation_id, project_id=self._project_id
            )
        return self._url

    def __repr__(self) -> str:
        return f"<RemoteSolution {self._url or self.simulation_id}>"

    def _repr_html_(self) -> str:
        try:
            url = html.escape(self.url)
        except (IonworksError, ValueError):
            # A notebook shows the plain repr rather than fail over a link.
            return html.escape(repr(self))
        return (
            f'RemoteSolution <a href="{url}" target="_blank">'
            f"{html.escape(self.simulation_id)}</a>"
        )

    def __getstate__(self) -> dict[str, Any]:
        """Leave out the batch and any download ahead, which do not pickle.

        Returns
        -------
        dict[str, Any]
            The solution's attributes, without its batch, download ahead or spatial
            values read so far.
        """
        state = self.__dict__.copy()
        state.pop("_batch", None)
        state.pop("_ahead", None)
        state.pop("_summary_ahead", None)
        # Spatial values read so far can be large; a copy reads them again.
        state.pop("_spatial_rows", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore a pickled or copied solution as a batch of its own.

        Parameters
        ----------
        state : dict[str, Any]
            Attributes from ``__getstate__``, or from an older pickle, which may have
            no ``_settled``, ``_url``, ``_project_id`` or ``verbose``.
        """
        super().__setstate__(
            {
                "_settled": False,
                "_url": None,
                "_project_id": None,
                "verbose": True,
                "_spatial": {},
                "_spatial_rows": {},
                "_scalars": set(),
                "_stopped_at": None,
                "_step_ends": None,
                "_next_starts": None,
                "_experiment_limits": {},
                "_step_terminations": None,
                **state,
            }
        )
        self._ahead = None
        self._summary_ahead = None
        self._batch = _Batch([self])

    @property
    def _steps(self) -> slice | list[slice]:
        if self._save_at_cycles is None:
            return slice(None)
        every = self._every_cycle()
        # pybamm keeps the rows of the cycle its termination stopped, unsaved or not.
        return [
            cycle._steps
            for cycle, kept in zip(every, self.cycles, strict=True)
            if kept is not None or cycle is every[-1]
        ]

    @property
    def cycles(self) -> list["RemoteSubSolution | None"]:
        """One solution per experiment cycle, as ``pybamm.Solution.cycles``.

        Each holds that cycle's ``steps``; a cycle ``save_at_cycles`` leaves out is
        None. Empty for a run without an experiment.
        """
        every = self._every_cycle()
        if self._save_at_cycles is None:
            return every
        count = self._planned_cycles or len(self._cycle_steps)
        return [
            cycle if _saved(number, count, self._save_at_cycles) else None
            for number, cycle in zip(self._cycle_numbers, every, strict=True)
        ]

    def _every_cycle(self) -> list["RemoteSubSolution"]:
        if not self._experiment:
            return []
        if self._cycles is None:
            columns = self._stored()
            if _CYCLE not in columns or _STEP not in columns:
                raise self._no_cycle_columns()
            self._step_segments()
            # pybamm leaves out a cycle whose one step was finished at its start; the
            # cycles after it keep their numbers.
            kept = [
                (number, steps)
                for number, steps in enumerate(self._cycle_steps, start=1)
                if not self._skipped[steps].all()
            ]
            self._cycle_numbers = [number for number, _ in kept]
            self._cycles = [
                RemoteSubSolution(self, steps, cycle=True) for _, steps in kept
            ]
        return self._cycles

    @cached_property
    def summary_variables(self) -> Any:
        """Per-cycle summary, as ``pybamm.Solution.summary_variables``.

        A ``pybamm.SummaryVariables`` when the model is known, otherwise a
        :class:`RemoteSummaryVariables`. None for a run without an experiment.

        With the model, a run that stored its summary (eSOH included) is read from
        that table alone, and the first read in a batch fetches every finished run's
        at once. A run stored without one is summarised here from its time series.
        """
        if not self._experiment:
            return None
        if self._model is None:
            return RemoteSummaryVariables(self._every_cycle())
        stored = _stored_summary(self, self._batch.fetch_summary(self))
        return stored if stored is not None else self._cycle_summary()

    def _cycle_summary(self) -> Any:
        """pybamm's summary variables, computed here from each cycle's first and last
        stored states, which needs the whole time series."""
        import pybamm

        # One evaluation job for everything the summary reads, not one per variable.
        names = list(self._model.summary_variables)
        if self._esoh_solver is not None:
            names += [name for name in ESOH_INPUTS if name in self._model.variables]
        self._evaluate_missing(names)
        cycles = [
            pybamm.SummaryVariables(
                _Ends(cycle, self._model),
                esoh_solver=self._esoh_solver,
                user_inputs=self._inputs,
            )
            for cycle in self._every_cycle()
        ]
        return pybamm.SummaryVariables(
            _Ends(self, self._model), cycle_summary_variables=cycles
        )

    def __getattr__(self, name: str) -> Any:
        # Python answers a property's AttributeError here, so name its cause again.
        if name == "cycles":
            raise self._no_cycle_columns()
        return super().__getattr__(name)

    def _no_cycle_columns(self) -> "_Unsupported":
        return _Unsupported(
            f"Simulation {self.simulation_id} has no stored '{_CYCLE}' and "
            f"'{_STEP}' columns to split its cycles by."
        )

    def _stored(self) -> "_Columns":
        if self._columns is None:
            self.wait()
            try:
                columns = self._batch.fetch(self)
            except IonworksError as error:
                if error.status_code != 404:
                    raise
                # A rerun clears stored results, maybe after a poll saw this run done.
                self._complete = False
                self.wait()
                columns = self._batch.fetch(self)
            self._note_stop(columns.solver_error)
            self._columns = columns
        return self._columns

    def _stored_t(self) -> np.ndarray:
        return self._stored()[_TIME]

    def _step_segments(self) -> list[tuple[slice, np.ndarray | None]]:
        """Split the stored rows by step and pick each step's reporting times."""
        if self._segments is None:
            columns = self._stored()
            stored = columns[_TIME]
            steps = columns.get(_STEP)
            cycle = columns.get(_CYCLE)
            # Without step boundaries the whole run is treated as one step.
            bounds = [0, len(stored)] if steps is None else _bounds(steps)
            rows = [slice(start, stop) for start, stop in pairwise(bounds)]
            if steps is not None and cycle is not None:
                rows = self._fold_padding(rows, stored, cycle)
                # A step belongs to the cycle it starts in.
                self._cycle_steps = [
                    slice(start, stop)
                    for start, stop in pairwise(
                        _bounds(cycle[[step.start for step in rows]])
                    )
                ]
            self._skipped = _skipped_mask(stored, rows)
            if self._experiment:
                self._check_feasible()
            segments = []
            for step, period in zip(rows, self._step_periods(len(rows)), strict=True):
                times = None
                if period is not None:
                    t0, t1 = stored[step.start], stored[step.stop - 1]
                    times = np.arange(t0, t1, period)
                    # Float steps can land a hair short of the end; keep one end.
                    times = times[times < t1 - 1e-9 * max(1.0, abs(t1))]
                    times = np.append(times, t1)
                segments.append((step, times))
            self._segments = segments
        return self._segments

    def _fold_padding(
        self, rows: list[slice], stored: np.ndarray, cycle: np.ndarray
    ) -> list[slice]:
        """Each stored step's ``rows``, with its padding rest folded into it, as pybamm
        rests until a scheduled step's start as part of the step before it.

        The padding rest is the stored step after one followed by a scheduled step
        that begins before that step's start; a step cut at the start has none. A
        step finished at its start becomes its padding rest alone, as in pybamm.
        """
        if self._next_starts is None:
            return rows
        tolerance = _tolerance(stored)
        skipped = _skipped_mask(stored, rows)
        folded = []
        cycles = pairwise(_bounds(cycle[[step.start for step in rows]]))
        for number, (first, stop) in enumerate(cycles):
            planned = (
                self._next_starts[number] if number < len(self._next_starts) else []
            )
            k = first
            for next_start in planned:
                if k >= stop:
                    break
                step = rows[k]
                if (
                    next_start is not None
                    and k + 1 < stop
                    and stored[rows[k + 1].start] < next_start - tolerance
                ):
                    k += 1
                    step = slice(
                        rows[k].start if skipped[k - 1] else step.start, rows[k].stop
                    )
                folded.append(step)
                k += 1
            folded += rows[k:stop]
        return folded

    @property
    def termination(self) -> str:
        """Why the run ended, worded as pybamm words it: its last step's, or, for a
        run an experiment ``termination`` stopped, ``"experiment time limit
        reached"`` or ``"experiment voltage limit reached"``.
        """
        segments = self._step_segments()
        # PyBaMM stops at a model event before checking experiment-wide limits.
        if self._server_termination(len(segments) - 1).startswith("event: "):
            return super().termination
        limits = self._experiment_limits
        # The stored clock can fall a rounding short of the limit it stopped at.
        if "time" in limits and self._stored_t()[-1] >= limits["time"] * (1 - 1e-12):
            return "experiment time limit reached"
        if "voltage" in limits and self._cycle_steps:
            # pybamm checks each cycle's lowest voltage, so only the last can be it.
            last = self._cycle_steps[-1]
            rows = slice(segments[last.start][0].start, segments[last.stop - 1][0].stop)
            # A step skipped at its start has no voltage.
            if np.nanmin(self._run_values("Voltage [V]")[rows]) <= limits["voltage"]:
                return "experiment voltage limit reached"
        return super().termination

    def _server_termination(self, index: int) -> str:
        """What ended stored step ``index``, as the server records it."""
        if self._step_terminations is None:
            steps = self._client.simulation.get_steps(self.simulation_id)
            self._step_terminations = dict(
                zip(steps[_STEP].to_list(), steps["Termination"].to_list(), strict=True)
            )
        rows = self._step_segments()[index][0]
        # A step with its padding rest ends as the rest does.
        return self._step_terminations[int(self._stored()[_STEP][rows.stop - 1])]

    def _termination(self, index: int) -> str:
        """Why stored step ``index`` ended, worded as pybamm words it."""
        text = self._server_termination(index)
        if text in ("Time limit reached", "Skipped (zero duration)"):
            return "final time"
        if text.startswith(("Skipped (event met at start)", "Initial event: ")):
            return "Event exceeded in initial conditions"
        if text.startswith("event: "):
            # One of the model's own events, worded by pybamm already.
            return text
        ends = self._ends_of(index)
        name = ends.get(text, ends.get(" ".join(text.split(" ", 2)[:2])))
        return f"event: {name or text}"

    def _ends_of(self, index: int) -> dict[str, str]:
        """pybamm's names for stored step ``index``'s terminations, if known."""
        for number, steps in enumerate(self._cycle_steps):
            if steps.start <= index < steps.stop and self._step_ends is not None:
                cycle = self._step_ends[number]
                position = index - steps.start
                return cycle[position] if position < len(cycle) else {}
        return {}

    def _check_feasible(self) -> None:
        """Refuse, as pybamm's solve does, a cycle of several steps all finished at
        their start."""
        for number, steps in enumerate(self._cycle_steps, start=1):
            skipped = self._skipped[steps]
            if len(skipped) > 1 and skipped.all():
                import pybamm

                raise pybamm.SolverError(
                    f"All steps in cycle {number} of simulation {self.simulation_id} "
                    "are infeasible due to exceeded bounds at initial conditions."
                )

    def _step_periods(self, count: int) -> list[float | None]:
        """Each stored step's period, matched to the experiment's steps cycle by
        cycle."""
        periods = self._period
        if not isinstance(periods, list):
            return [periods] * count
        if not self._cycle_steps:
            raise self._no_cycle_columns()
        if len(self._cycle_steps) > len(periods):
            raise NotImplementedError(
                f"Simulation {self.simulation_id} stored {len(self._cycle_steps)} "
                f"cycles but the experiment has {len(periods)}, so the per-step "
                "periods cannot be matched to its steps."
            )
        matched: list[float | None] = []
        last = len(self._cycle_steps)
        for number, (steps, planned) in enumerate(
            zip(self._cycle_steps, periods, strict=False), start=1
        ):
            stored = steps.stop - steps.start
            # A termination can stop the run partway through its last cycle.
            if stored > len(planned) or (number < last and stored != len(planned)):
                raise NotImplementedError(
                    f"Simulation {self.simulation_id} stored {stored} steps in cycle "
                    f"{number} but the experiment has {len(planned)}, so the "
                    "per-step periods cannot be matched to its steps."
                )
            matched += planned[:stored]
        return matched

    def _picked(self, steps: slice | list[slice]) -> np.ndarray:
        """The indices of ``steps``' segments a solution over them reports."""
        every = self._step_segments()
        if isinstance(steps, list):
            picked = np.concatenate([np.arange(len(every))[part] for part in steps])
        else:
            picked = np.arange(len(every))[steps]
        skipped = self._skipped[picked]
        if skipped.any() and not skipped.all():
            # As pybamm adds solutions: a step finished at its start adds no point
            # beside a solved one.
            picked = picked[~skipped]
        return picked

    def _report(
        self, entries: np.ndarray, steps: slice | list[slice] = slice(None)
    ) -> np.ndarray:
        """Return stored-row ``entries`` (time last) over ``steps`` at the reported
        times."""
        every = self._step_segments()
        picked = self._picked(steps)
        rows = [every[i][0] for i in picked]
        # A step finished at its start, left out, leaves its row between its
        # neighbours.
        if self._period is None and all(a.stop == b.start for a, b in pairwise(rows)):
            return entries[..., rows[0].start : rows[-1].stop]
        stored = self._stored_t()
        return np.concatenate(
            [
                entries[..., rows]
                if times is None
                else _interp_time(times, stored[rows], entries[..., rows])
                for rows, times in (every[i] for i in picked)
            ],
            axis=-1,
        )

    def _run_values(self, name: str) -> np.ndarray:
        """Return ``name`` over every stored row, time last, evaluating it if it is
        not stored."""
        columns = self._stored()
        if name == "Discharge capacity [A.h]" and name in columns:
            # The stored column restarts every step; the result's continuous signed
            # capacity is pybamm's discharge capacity.
            if "Capacity [A.h]" not in columns:
                raise NotImplementedError(
                    f"Simulation {self.simulation_id} stores no charge capacity, so "
                    "pybamm's signed discharge capacity cannot be read from it."
                )
            return columns["Capacity [A.h]"]
        if name == "Discharge energy [W.h]" and name in columns:
            if "Charge energy [W.h]" not in columns:
                raise NotImplementedError(
                    f"Simulation {self.simulation_id} stores no charge energy, so "
                    "pybamm's signed discharge energy cannot be read from it."
                )
            return columns.chained(name, "Charge energy [W.h]", -1)
        if pair := _throughput_pair(name, columns):
            return columns.chained(*pair, 1)
        if name not in columns:
            self._evaluate_missing([name])
        if name in self._failed:
            raise KeyError(f"{name}: {self._failed[name]}")
        if name not in columns:
            raise KeyError(f"{name}: not returned for simulation {self.simulation_id}")
        return columns[name]

    def _post_evaluate(self, names: list[str]) -> Any:
        endpoint = f"/simulations/{self.simulation_id}/evaluate"
        return self._client.post(endpoint, {"variables": names})

    def _evaluate_missing(self, names: list[str]) -> None:
        """Evaluate every one of ``names`` not stored yet, in one server request."""
        columns = self._stored()
        missing = [
            name
            for name in dict.fromkeys(names)
            if name not in columns
            and name not in self._failed
            and not _throughput_pair(name, columns)
            and not self._read_spatial(name)
        ]
        if not missing:
            return
        try:
            response = self._post_evaluate(missing)
        except IonworksError as error:
            detail = (error.data or {}).get("detail") or {}
            if error.status_code != 400 or "not_kept" not in detail:
                raise
            # As pybamm's solver output_variables: only what was kept can be read.
            reason = (
                f"not part of the solve. Simulation {self.simulation_id} kept only "
                f"{', '.join(detail['kept'])}. Solve again with it in the solver's "
                "output_variables (a new run), or call "
                "ionworks.pybamm.configure(outputs_only=False) to keep every state."
            )
            self._failed.update(dict.fromkeys(detail["not_kept"], reason))
            missing = [name for name in missing if name not in self._failed]
            if not missing:
                return
            response = self._post_evaluate(missing)
        if _is_accepted(response):
            self._wait_for_evaluation(missing, _job_id(response))
            missing = [name for name in missing if name not in self._failed]
            if not missing:
                return
            response = self._post_evaluate(missing)
            if _is_accepted(response):
                raise RuntimeError(
                    f"{', '.join(missing)} were evaluated but are still not "
                    f"available for simulation {self.simulation_id}."
                )
        series = response.get("time_series") or {}
        for name in missing:
            if series.get(name) is not None:
                columns[name] = _as_float_array(series[name])

    def _model_says_spatial(self, name: str) -> bool | None:
        """Whether the model's ``name`` varies in space; None when it cannot say."""
        variables = getattr(self._model, "variables", None)
        if variables is None or name not in variables:
            return None
        domain = list(variables[name].domain)
        if domain == ["current collector"]:
            # A current collector is one point unless the model meshes it.
            options = getattr(self._model, "options", None) or {}
            return options.get("dimensionality", 0) != 0
        return bool(domain)

    def _read_spatial(self, name: str) -> bool:
        """Whether ``name`` is a spatial variable, learning its description if so.

        The model says whether it is; without one, the server is asked, and a
        variable it calls a scalar, or cannot read spatially, is left for
        ``/evaluate``.

        Returns
        -------
        bool
            Whether ``name`` is spatial, and now in ``_spatial``.

        Raises
        ------
        KeyError
            If the server cannot serve ``name``: an unknown variable, one on a
            current-collector or unstructured mesh, or a run with no stored states.
        IonworksError
            If the model says ``name`` is spatial and the server has no spatial reads.
        """
        if name in self._spatial:
            return True
        spatial = self._model_says_spatial(name)
        columns = self._stored()
        # A throughput is summed from stored columns, so it is never read spatially.
        if (
            spatial is False
            or name in self._scalars
            or name in columns
            or _throughput_pair(name, columns)
        ):
            return False
        try:
            probe = self._post_spatial(name, self._stored_t()[:1])
        except IonworksError as error:
            if spatial is None and (
                error.status_code in (404, 405)
                or (error.status_code == 400 and "is a scalar" in error.message)
            ):
                # No stored states or no spatial route: ``/evaluate`` re-runs the run.
                self._scalars.add(name)
                return False
            if error.status_code in (404, 405) and error.error_code is None:
                # The server answered for the route itself, not for this simulation.
                raise IonworksError(
                    f"'{name}' varies in space, and this Ionworks server is too old "
                    "to read spatial variables. Read or plot scalar variables, such "
                    "as 'Voltage [V]', until it is updated.",
                    status_code=error.status_code,
                ) from error
            if error.status_code in (400, 404):
                raise KeyError(f"{name}: {error.message}") from error
            raise
        probe.pop("values")
        self._spatial[name] = probe
        return True

    def _spatial_view(
        self, name: str, steps: slice | list[slice]
    ) -> tuple[np.ndarray, np.ndarray]:
        """``name`` over ``steps``: its times and values, time last.

        Every stored row of ``steps`` is read, unless that is more than
        ``_MAX_SPATIAL_VIEW_VALUES`` values; then each step's first and last row and a
        spread between are, with a warning, and the times are those rows'.
        """
        every = self._step_segments()
        segments = [every[i] for i in self._picked(steps)]
        rows = np.concatenate([np.arange(r.start, r.stop) for r, _ in segments])
        per_time = int(np.prod(self._spatial[name]["shape"][:-1]))
        fits = max(_MAX_SPATIAL_VIEW_VALUES // max(per_time, 1), 1)
        stored = self._stored_t()
        if len(rows) > fits:
            kept = _sample_rows([r for r, _ in segments], rows, fits)
            warnings.warn(
                f"'{name}' has {per_time} values per time, too many to read at all "
                f"{len(rows)} stored times here, so it is read at {len(kept)} of them "
                "(each step's first and last, and a spread between); its t_pts and "
                "entries are at those times, not the solution's t. Read it from a "
                "cycle or step to get every stored time.",
                stacklevel=3,
            )
            return stored[kept], self._spatial_at(name, kept)
        values = self._spatial_at(name, rows)
        reported, start = [], 0
        for step, times in segments:
            part = values[..., start : start + step.stop - step.start]
            start += step.stop - step.start
            reported.append(
                part if times is None else _interp_time(times, stored[step], part)
            )
        return self._report(stored, steps), np.concatenate(reported, axis=-1)

    def _spatial_at(self, name: str, rows: np.ndarray) -> np.ndarray:
        """``name`` at stored ``rows``, time last, reading the rows not read yet.

        Where two steps meet, the time is stored twice (or an ulp apart) and the
        server reads both sides only when both copies are in one request, so each row
        is read with its partner.

        Raises
        ------
        KeyError
            If the server cannot serve ``name``, or one time's values with its
            partner's are more than one request carries.
        """
        stored = self._stored_t()
        have, values = self._spatial_rows.get(name, (np.zeros(0, dtype=int), None))
        missing = np.setdiff1d(rows, have)
        if missing.size:
            close = np.flatnonzero(np.diff(stored) <= _tolerance(stored))
            partners = np.concatenate(
                [close[np.isin(close + 1, missing)], close[np.isin(close, missing)] + 1]
            )
            missing = np.setdiff1d(np.union1d(missing, partners), have)
            per_time = int(np.prod(self._spatial[name]["shape"][:-1]))
            budget = min(_MAX_SPATIAL_REQUEST_TIMES, _MAX_SPATIAL_VALUES // per_time)
            try:
                read = [
                    _decode(self._post_spatial(name, stored[chunk]))
                    for chunk in _chunks(stored[missing], budget, missing)
                ]
            except ValueError as error:
                raise KeyError(f"{name}: {error}") from error
            except IonworksError as error:
                if error.status_code in (400, 404):
                    raise KeyError(f"{name}: {error.message}") from error
                raise
            read = np.concatenate(read, axis=-1)
            have = np.concatenate([have, missing])
            values = read if values is None else np.concatenate([values, read], -1)
            order = np.argsort(have)
            have, values = have[order], values[..., order]
            self._spatial_rows[name] = (have, values)
        return values[..., np.searchsorted(have, rows)]

    def _post_spatial(self, name: str, times: np.ndarray) -> dict[str, Any]:
        return self._client.simulation.spatial_variable(
            self.simulation_id, name, times.tolist()
        )

    def _wait_for_evaluation(self, names: list[str], job_id: str) -> None:
        label = ", ".join(f"'{name}'" for name in names)
        deadline = time.monotonic() + self.timeout
        while True:
            job = self._client.job.get(job_id)
            if job.is_terminal:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Evaluating {label} did not finish within {self.timeout:g} s "
                    f"(job {job_id}). It keeps running on Ionworks: read the variable "
                    "again to keep waiting, or raise the solution's timeout."
                )
            time.sleep(self.poll_interval)
        if job.is_failed:
            raise RuntimeError(f"Evaluating {label} failed: {job.error}")
        # The job completes even when a variable could not be evaluated, listing it
        # here instead; asking again would only start another job.
        for failure in (job.result or {}).get("failed_variables") or []:
            if failure.get("variable") in names:
                self._failed[failure["variable"]] = failure.get("error")


#: Finished runs kept downloading ahead of a batch read in order.
_READ_AHEAD = 7
_pool: ThreadPoolExecutor | None = None
_pool_guard = threading.Lock()


def _download_pool() -> ThreadPoolExecutor:
    """The pool every batch downloads ahead on, started on first use.

    Its threads are not daemons, so the interpreter exits only once the downloads
    already started ahead finish, about one download's time after a loop abandoned
    early. Nothing marks a loop abandoned, so nothing cancels them.
    """
    global _pool
    with _pool_guard:
        if _pool is None:
            _pool = ThreadPoolExecutor(
                max_workers=_READ_AHEAD, thread_name_prefix="ionworks-read-ahead"
            )
        return _pool


def link(solutions: list[RemoteSolution]) -> None:
    """Make solutions submitted together wait and download as one batch.

    Parameters
    ----------
    solutions : list[RemoteSolution]
        The batch's solutions, in the order they are likely to be read.
    """
    batch = _Batch(solutions)
    for solution in solutions:
        solution._batch = batch


class _Batch:
    """Runs submitted together, which wait and download their results as a group.

    A sweep is read in a loop, one solution after another. Waiting on any run polls
    every unfinished run in one status request, and once runs are read in order, each
    read keeps the next finished ones downloading in the background. Members are held
    weakly, so keeping one solution does not keep the others, or what they downloaded,
    alive.

    Parameters
    ----------
    members : list[RemoteSolution]
        The batch's solutions, in submission order.
    """

    def __init__(self, members: list[RemoteSolution]) -> None:
        self._members = [weakref.ref(member) for member in members]
        self._lock = threading.Lock()
        #: Whether a read has said it is waiting, which it says once per batch.
        self._announced = False

    def _alive(self, start: int = 0) -> list[RemoteSolution]:
        return [m for ref in self._members[start:] if (m := ref()) is not None]

    def _position(self, member: RemoteSolution) -> int | None:
        """``member``'s place in the batch, or None for a member it does not list."""
        return next((i for i, ref in enumerate(self._members) if ref() is member), None)

    def wait_for(self, member: RemoteSolution) -> None:
        """Block until ``member`` has finished, marking every run seen finished.

        A completed status is trusted, so a finished run costs no record read. Any
        other settled status goes to ``wait_for_completion``, which reads how the
        run ended and raises if it failed. Runs reported failed or canceled leave
        the batch's later polls, and their own read goes straight to that full wait.
        One deadline covers every poll and sleep.

        Parameters
        ----------
        member : RemoteSolution
            The solution being read, whose ``timeout`` and ``poll_interval`` apply.

        Raises
        ------
        TimeoutError
            If ``member`` is still queued or running at its ``timeout``.
        """
        from .simulation import _RUNNING_STATUSES

        simulations = member._client.simulation
        deadline = time.monotonic() + member.timeout
        while not member._settled:
            pending = [m for m in self._alive() if not (m._complete or m._settled)]
            if not any(m is member for m in pending):
                pending.append(member)
            ids = list(dict.fromkeys(m.simulation_id for m in pending))
            statuses = {
                item["simulation_id"]: item.get("status")
                for item in simulations.get_statuses(ids, deadline=deadline)
            }
            for m in pending:
                status = statuses.get(m.simulation_id)
                if status == "completed":
                    m._complete = True
                elif status is not None and status not in _RUNNING_STATUSES:
                    m._settled = True
            if member._complete:
                return
            status = statuses.get(member.simulation_id)
            if status not in _RUNNING_STATUSES:
                break
            if member.verbose and not self._announced:
                self._announced = True
                print(
                    f"Waiting for Ionworks simulation {member.simulation_id} "
                    f"({status}). Interrupting stops the wait, not the run; "
                    "solution.cancel() stops the run."
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Simulation {member.simulation_id} is still {status} after "
                    f"{member.timeout:g} s. It keeps running on Ionworks: read the "
                    "solution again to keep waiting, raise its timeout (solution."
                    "timeout = ...) to wait longer, or collect it later with "
                    f"client.simulation.solution({member.simulation_id!r})."
                )
            time.sleep(min(member.poll_interval, remaining))
        # Failed, canceled, or no job to report (results from before jobs). The
        # second's floor lets a run settled at the deadline say why.
        try:
            simulations.wait_for_completion(
                member.simulation_id,
                timeout=max(deadline - time.monotonic(), 1.0),
                poll_interval=member.poll_interval,
                verbose=False,
            )
        except IonworksError as error:
            if error.error_code != "JOB_FAILED":
                raise
            if error.data["detail"].get("job_error_code") != "SOLVER_ERROR":
                raise
            from ._pybamm_errors import remote_solver_error

            raise remote_solver_error()(error.data) from error
        member._complete = True

    def fetch(self, member: RemoteSolution) -> "_Columns":
        """Return ``member``'s time series, keeping the next runs' downloading.

        Runs are read in order when the run before ``member`` has its time series.
        Then each of the next ``_READ_AHEAD`` finished runs not yet read has a download
        started, which it holds until its own read. A read waits only for its own
        download, and a download ahead that failed is tried again, so the read raises
        the error of its own attempt. Columns another read installed are never
        replaced, so variables evaluated into them are kept.

        Parameters
        ----------
        member : RemoteSolution
            A finished solution.

        Returns
        -------
        _Columns
            ``member``'s stored columns.
        """
        with self._lock:
            if member._columns is not None:
                return member._columns
            position = self._position(member)
            previous = self._members[position - 1]() if position else None
            if previous is not None and previous._columns is not None:
                unread = [
                    m
                    for m in self._alive(position + 1)
                    if m._complete and m._columns is None
                ]
                for other in unread[:_READ_AHEAD]:
                    if other._ahead is None:
                        other._ahead = _download_pool().submit(
                            _download,
                            other._client,
                            other.simulation_id,
                            other._unknown_stop(),
                        )
            ahead = member._ahead
        if ahead is not None and ahead.exception() is None:
            frame, solver_error = ahead.result()
        else:
            frame, solver_error = _download(
                member._client, member.simulation_id, member._unknown_stop()
            )
        columns = _Columns(frame, solver_error)
        with self._lock:
            member._ahead = None
            if member._columns is None:
                member._columns = columns
            return member._columns

    def fetch_summary(self, member: RemoteSolution) -> dict[str, np.ndarray] | None:
        """Return ``member``'s stored summary table, fetching every finished run's.

        A summary table is small, so the first summary read starts a fetch for each
        finished run of the batch not yet read; a sweep's summaries then arrive
        together rather than one request after another. A read waits only for its
        own fetch, and one ahead that failed is tried again. A fetch that fails again
        reads as a run without a table, which is summarised from its series. Each
        fetch also reads the run's record, so a run that stopped early warns here.

        Parameters
        ----------
        member : RemoteSolution
            The solution whose summary is read.

        Returns
        -------
        dict[str, numpy.ndarray] or None
            The stored summary by variable, or None for a run stored without one.
        """
        member.wait()
        with self._lock:
            for other in self._alive():
                if (
                    other is not member
                    and other._complete
                    and other._summary_ahead is None
                    and other._model is not None
                    and other._experiment
                    and "summary_variables" not in other.__dict__
                ):
                    other._summary_ahead = _download_pool().submit(
                        _read_summary, other._client, other.simulation_id
                    )
            ahead, member._summary_ahead = member._summary_ahead, None
        if ahead is not None and ahead.exception() is None:
            table, solver_error = ahead.result()
        else:
            try:
                table, solver_error = _read_summary(
                    member._client, member.simulation_id
                )
            except IonworksError:
                # The table only makes the read faster; the series still answers it.
                return None
        # This path never downloads the series, so it says itself that a run stopped.
        member._note_stop(solver_error)
        return table


def _stored_summary(
    solution: RemoteSolution, table: dict[str, np.ndarray] | None
) -> Any:
    """``table`` as the ``pybamm.SummaryVariables`` the solution's cycles would give.

    Parameters
    ----------
    solution : RemoteSolution
        The run the table was stored for, with its model.
    table : dict[str, numpy.ndarray] or None
        The stored summary by variable, with ``"Cycle number"``.

    Returns
    -------
    pybamm.SummaryVariables or None
        The summary, or None when there is no table or it lacks a variable this
        solution's summary has: then the summary is computed from the time series.
    """
    if table is None:
        return None
    import pybamm

    model = solution._model
    esoh_solver = solution._esoh_solver
    calc_esoh = (
        esoh_solver is not None
        and isinstance(model, pybamm.lithium_ion.BaseModel)
        and model.options.electrode_types["negative"] == "porous"
        and "Negative electrode capacity [A.h]" in model.variables
        and "Positive electrode capacity [A.h]" in model.variables
    )
    base = list(model.summary_variables)
    base += [f"Change in {name[:1].lower()}{name[1:]}" for name in base]
    esoh = [name for name in table if name not in base and name != "Cycle number"]
    if any(name not in table for name in base) or (calc_esoh and not esoh):
        return None
    # Built without __init__, which reads the solution's states; every value it would
    # compute is already here.
    summary = pybamm.SummaryVariables.__new__(pybamm.SummaryVariables)
    summary.user_inputs = solution._inputs
    summary.esoh_solver = esoh_solver
    summary.calc_esoh = calc_esoh
    summary._possible_variables = list(model.summary_variables)
    summary._esoh_variables = esoh if calc_esoh else None
    summary.first_state = summary.last_state = summary.cycles = None
    summary.cycle_number = np.arange(1, len(table["Cycle number"]) + 1)
    kept = base + esoh if calc_esoh else base
    summary._variables = {name: list(table[name]) for name in kept}
    return summary


def summary_table(
    frame: Any, model: Any, esoh_solver: Any = None
) -> dict[str, list[float]] | None:
    """pybamm's summary variables of a stored run, for storing beside its series.

    Computed as :attr:`RemoteSolution.summary_variables` computes them from the
    series, so a solution reading the stored table gets the same values.

    Parameters
    ----------
    frame : DataFrame
        The run's time series, as stored.
    model : pybamm.BaseModel
        The run's model, whose ``summary_variables`` are summarised.
    esoh_solver : pybamm.lithium_ion.ElectrodeSOHSolver, optional
        Solves each cycle's eSOH variables too. Defaults to None, leaving them out.

    Returns
    -------
    dict[str, list[float]] or None
        Each summary variable, its change and ``"Cycle number"``, one value per cycle,
        or None when the series has no cycles or lacks a variable the summary reads.
    """
    from ._simulation_columns import ensure_time_series_capacity_columns

    solution = RemoteSolution(None, "", model=model, esoh_solver=esoh_solver)
    solution._complete = True
    columns = _Columns(ensure_time_series_capacity_columns(frame))
    solution._columns = columns
    names = list(model.summary_variables)
    if esoh_solver is not None:
        names += [name for name in ESOH_INPUTS if name in model.variables]
    if not names or any(
        name not in columns and not _throughput_pair(name, columns) for name in names
    ):
        return None
    try:
        if not solution._every_cycle():
            return None
    except _Unsupported:
        return None
    summary = solution._cycle_summary()
    table = {
        name: np.asarray(summary[name], dtype=float).ravel().tolist()
        for name in summary.all_variables
    }
    table["Cycle number"] = summary.cycle_number.astype(float).tolist()
    return table


def _download(
    client: Any, simulation_id: str, read_stop: bool
) -> tuple[Any, str | None]:
    """A finished run's time series, and the solver failure it stopped at, if any.

    Parameters
    ----------
    client : Any
        Ionworks client that reads the run's time series and summary record.
    simulation_id : str
        Id of the finished simulation.
    read_stop : bool
        Whether to read the run's record, beside the time-series download, for a
        solver failure it stopped at.

    Returns
    -------
    tuple[Any, str | None]
        The stored time series, and the solver's message, or None if the run did not
        stop at a solver failure.
    """
    if not read_stop:
        return client.simulation._time_series(simulation_id), None
    with ThreadPoolExecutor(max_workers=1) as pool:
        solver_error = pool.submit(_read_solver_error, client, simulation_id)
        frame = client.simulation._time_series(simulation_id)
        return frame, solver_error.result()


def _read_summary(
    client: Any, simulation_id: str
) -> tuple[dict[str, np.ndarray] | None, str | None]:
    """A finished run's stored summary table, and the solver failure it stopped at."""
    return (
        client.simulation._summary_variables(simulation_id),
        _read_solver_error(client, simulation_id),
    )


def _read_solver_error(client: Any, simulation_id: str) -> str | None:
    """The solver failure a finished run stopped at, from its record's metrics."""
    record = client.simulation.get(simulation_id, summary=True)
    return (record.get("metrics") or {}).get(_SOLVER_ERROR)


class _Unsupported(AttributeError, NotImplementedError):
    """An attribute of ``pybamm.Solution`` not supported yet.

    An ``AttributeError``, so ``hasattr`` and ``getattr(sol, name, None)`` probes
    still answer False or None.
    """


class RemoteSubSolution(_Readable):
    """One cycle of a :class:`RemoteSolution`, or one step of a cycle.

    As in pybamm, times are the run's and each variable is the run's over this part
    of it, so ``"Discharge capacity [A.h]"`` carries on from earlier cycles.
    """

    def __init__(self, run: RemoteSolution, steps: slice, *, cycle: bool) -> None:
        self._root = run
        self._steps = steps
        self._read: dict[str, None] = {}
        #: Always empty, as on pybamm's cycle and step solutions.
        self.cycles: list[RemoteSubSolution] = []
        if cycle:
            #: One solution per step of this cycle.
            self.steps = [
                RemoteSubSolution(run, slice(i, i + 1), cycle=False)
                for i in range(steps.start, steps.stop)
            ]


class RemoteSummaryVariables:
    """Per-cycle summary of a remote run, read like ``pybamm.SummaryVariables``.

    ``summary["X"]`` is ``X`` at the end of each cycle, ``summary["Change in x"]`` its
    change over the cycle, and ``summary["Cycle number"]`` counts cycles from 1. Any
    scalar variable can be summarised, not only the model's summary variables. eSOH
    variables (``x_100``, ``Q_n``, ...) are not available.
    """

    def __init__(self, cycles: list[RemoteSubSolution]) -> None:
        self._cycles = cycles
        self.cycle_number = np.arange(1, len(cycles) + 1)
        self._variables: dict[str, list[float]] = {}

    def __getitem__(self, key: str) -> np.ndarray | list[float]:
        if key == "Cycle number":
            return self.cycle_number
        if key not in self._variables:
            name = key.removeprefix("Change in ")
            if name != key:
                name = name[:1].upper() + name[1:]
            ends = [_ends(cycle[name].entries) for cycle in self._cycles]
            self._variables[name] = [last for _, last in ends]
            change = f"Change in {name[:1].lower()}{name[1:]}"
            self._variables[change] = [last - first for first, last in ends]
        return self._variables[key]


class _Ends:
    """A solution's first and last states, as ``pybamm.SummaryVariables`` reads them."""

    def __init__(self, solution: _Readable, model: Any) -> None:
        self.all_models = [model]
        self.first_state = _State(solution, 0)
        self.last_state = _State(solution, -1)


class _State:
    def __init__(self, solution: _Readable, index: int) -> None:
        self._solution = solution
        self._index = index

    def __getitem__(self, name: str) -> SimpleNamespace:
        return SimpleNamespace(data=_ends(self._solution[name].entries)[[self._index]])


#: What pybamm's eSOH solve reads at the end of each cycle.
ESOH_INPUTS = (
    "Negative electrode capacity [A.h]",
    "Positive electrode capacity [A.h]",
    "Total lithium capacity in particles [A.h]",
)


class _Columns:
    """The stored time series, each column converted to floats when first read.

    Columns that are not numbers (a step type, a label) stay unread until asked for.
    """

    #: The solver failure the run stopped at, keeping what solved; None if none.
    #: A class default, for pickles made before it.
    solver_error: str | None = None

    def __init__(self, frame: Any, solver_error: str | None = None) -> None:
        self.solver_error = solver_error
        self._raw = {str(name): frame[name] for name in frame.columns}
        self._arrays: dict[str, np.ndarray] = {}
        self._chained: dict[tuple[str, str, int], np.ndarray] = {}
        #: The rows a pybamm run has; None for all of them.
        self._keep: np.ndarray | None = None
        names = (_STEP, _TIME, AMBIENT_COLUMN)
        if all(name in self for name in names):
            self._keep = outside_ramps(*(self[name] for name in names))
            if self._keep is not None:
                self._arrays = {k: v[self._keep] for k, v in self._arrays.items()}

    def __contains__(self, name: str) -> bool:
        return name in self._arrays or name in self._raw

    def __getitem__(self, name: str) -> np.ndarray:
        if name not in self._arrays:
            # A column that fails to convert stays stored, never evaluated remotely.
            values = _as_float_array(self._raw[name].to_list())
            self._arrays[name] = values if self._keep is None else values[self._keep]
            del self._raw[name]
        return self._arrays[name]

    def __setitem__(self, name: str, values: np.ndarray) -> None:
        """Add a column evaluated over every stored row."""
        self._raw.pop(name, None)
        self._arrays[name] = values if self._keep is None else values[self._keep]

    def get(self, name: str) -> np.ndarray | None:
        return self[name] if name in self else None

    def chained(self, discharge: str, charge: str, sign: int) -> np.ndarray:
        """Per-step ``discharge + sign * charge``, continued across steps as pybamm's."""
        # Pickles made before this cache have none.
        cache = self.__dict__.setdefault("_chained", {})
        key = (discharge, charge, sign)
        if key not in cache:
            values = self[discharge] + sign * self[charge]
            steps = self.get(_STEP)
            if steps is not None and len(values):
                bounds = np.asarray(_bounds(steps))
                # A step whose last row is missing adds nothing to later steps.
                totals = np.nan_to_num(values[bounds[1:] - 1])
                offsets = np.r_[0.0, np.cumsum(totals[:-1])]
                values = values + np.repeat(offsets, np.diff(bounds))
            cache[key] = values
        return cache[key]


def _throughput_pair(name: str, columns: _Columns) -> tuple[str, str] | None:
    """The stored per-step columns ``name`` is built from, if it is a throughput.

    A stored throughput is pybamm's own and is served as is, so this is ``None`` for
    it, as for a throughput missing either column.
    """
    if not name.startswith("Throughput ") or name in columns:
        return None
    quantity = name.removeprefix("Throughput ")
    discharge, charge = f"Discharge {quantity}", f"Charge {quantity}"
    return (discharge, charge) if discharge in columns and charge in columns else None


def _saved(number: int, count: int, save_at_cycles: int | list[int]) -> bool:
    """Whether pybamm keeps cycle ``number`` of ``count`` under ``save_at_cycles``."""
    if number in (1, count):
        return True
    if isinstance(save_at_cycles, list):
        return number in save_at_cycles
    return number % save_at_cycles == 0


def _ends(entries: np.ndarray) -> np.ndarray:
    """Return the first and last values of ``entries`` that are not NaN.

    A step skipped at its start is stored as a row without model values; it takes no
    time, so the state it stands for is its neighbour's.
    """
    return entries[~np.isnan(entries)][[0, -1]]


def _skipped_mask(stored: np.ndarray, steps: list[slice]) -> np.ndarray:
    """Which steps were already finished at their start: one row, at a neighbour's
    time."""
    return np.array(
        [
            step.stop - step.start == 1
            and (
                (step.start > 0 and stored[step.start] == stored[step.start - 1])
                or (step.stop < len(stored) and stored[step.start] == stored[step.stop])
            )
            for step in steps
        ],
        dtype=bool,
    )


def _bounds(ids: np.ndarray) -> list[int]:
    """Return the rows where ``ids`` changes, bracketed by 0 and its length."""
    return [0, *(np.flatnonzero(np.diff(ids)) + 1).tolist(), len(ids)]


def _sample_rows(steps: list[slice], rows: np.ndarray, count: int) -> np.ndarray:
    """About ``count`` of ``rows``: every step's first and last, and a spread between."""
    ends = [row for step in steps for row in (step.start, step.stop - 1)]
    spread = rows[np.linspace(0, len(rows) - 1, max(count - len(ends), 0)).astype(int)]
    return np.union1d(ends, spread)


def _chunks(times: np.ndarray, size: int, rows: np.ndarray) -> list[np.ndarray]:
    """Split ``rows`` into runs of at most ``size``, never between two equal times.

    Raises
    ------
    ValueError
        If the copies of one time where steps meet are more than ``size``.
    """
    splits = np.append(
        np.flatnonzero(np.diff(times) > _tolerance(times)) + 1, len(rows)
    )
    chunks, start = [], 0
    while start < len(rows):
        last = np.searchsorted(splits, start + size, side="right") - 1
        stop = splits[last] if last >= 0 else 0
        if stop <= start:
            raise ValueError(
                "reading both sides of a step boundary takes "
                f"{splits[np.searchsorted(splits, start, side='right')] - start} "
                f"times at once, more than the {size} one request carries for it"
            )
        chunks.append(rows[start:stop])
        start = int(stop)
    return chunks


def _decode(payload: dict[str, Any]) -> np.ndarray:
    raw = np.frombuffer(base64.b64decode(payload["values"]), dtype="<f8")
    return raw.reshape(payload["shape"])


def _interp_time(t: np.ndarray, at: np.ndarray, values: np.ndarray) -> np.ndarray:
    """``values`` (time last) at times ``at``, interpolated linearly to ``t``."""
    if values.ndim == 1:
        return np.interp(t, at, values)
    flat = values.reshape(-1, values.shape[-1])
    out = np.stack([np.interp(t, at, row) for row in flat])
    return out.reshape(*values.shape[:-1], len(t))


def _tolerance(times: np.ndarray) -> float:
    return 1e-9 * max(1.0, abs(float(times[-1])))


def _interp_axis(
    points: np.ndarray,
    values: np.ndarray,
    query: np.ndarray,
    *,
    axis: int,
    fill_value: float,
) -> np.ndarray:
    """Interpolate ``values`` linearly along ``axis`` from ``points`` to ``query``.

    ``points`` must be non-decreasing. A repeated point (a step boundary, where a
    solution holds the values on both sides) is taken from its later side. Queries
    outside ``points`` are ``fill_value``, beyond a float-rounding tolerance.
    """
    axis = axis % values.ndim
    if len(points) == 1:
        out = np.repeat(np.take(values, [0], axis=axis), len(query), axis=axis)
    else:
        lower = np.clip(np.searchsorted(points, query, side="right") - 1, 0, None)
        lower = np.minimum(lower, len(points) - 2)
        upper = lower + 1
        span = points[upper] - points[lower]
        weight = np.divide(
            query - points[lower],
            span,
            out=np.ones_like(query, dtype=float),
            where=span > 0,
        )
        shape = [1] * values.ndim
        shape[axis] = -1
        weight = weight.reshape(shape)
        low = np.take(values, lower, axis=axis)
        high = np.take(values, upper, axis=axis)
        out = low + weight * (high - low)
    tolerance = _tolerance(points)
    outside = (query < points[0] - tolerance) | (query > points[-1] + tolerance)
    if outside.any():
        index = [slice(None)] * values.ndim
        index[axis] = outside
        out[tuple(index)] = fill_value
    return out


class _PolynomialBasis:
    """An axis whose values are those of a polynomial through its points, as pybamm's
    ``SymmetricPolynomialGalerkin1DSubMesh`` evaluates a solution along it.

    Parameters
    ----------
    axis : dict
        The axis, from the spatial-variable response.
    """

    def __init__(self, axis: dict[str, Any]) -> None:
        import pybamm

        edges = np.asarray(axis["edges"], dtype=float)
        points = np.asarray(axis["points"], dtype=float)
        r = pybamm.SpatialVariable(
            axis["name"], domain=[axis["domain"]], coord_sys="spherical polar"
        )
        # n Gauss points and the surface make the nodes, and 2n and the surface the
        # edges, so the edges' count rebuilds the mesh.
        nodes = len(edges) // 2 + 1
        mesh = pybamm.SymmetricPolynomialGalerkin1DSubMesh(
            {r: {"min": 0.0, "max": float(edges[-1])}}, {axis["name"]: nodes}
        )
        self._basis = mesh.basis if len(points) == mesh.npts else mesh.edge_basis
        self.plot_points: np.ndarray = mesh.plot_points

    def evaluate(
        self, values: np.ndarray, query: Any, axis: int, fill_value: float
    ) -> np.ndarray:
        """``values`` along ``axis`` at ``query``; a scalar drops the axis.

        Parameters
        ----------
        values : numpy.ndarray
            The values at the axis's points.
        query : float or array-like
            Points along the axis, in metres.
        axis : int
            The axis of ``values`` to evaluate along.
        fill_value : float
            Value past the axis's bounds.

        Returns
        -------
        numpy.ndarray
            The values at ``query``.
        """
        points = np.atleast_1d(np.asarray(query, dtype=float))
        matrix = self._basis.matrix(points)
        out = np.moveaxis(np.tensordot(matrix, values, axes=(1, axis)), 0, axis)
        outside = (points < self._basis.bounds[0]) | (points > self._basis.bounds[1])
        index: list[Any] = [slice(None)] * out.ndim
        index[axis] = outside
        out[tuple(index)] = fill_value
        if np.ndim(query) == 0:
            out = np.take(out, 0, axis=axis)
        return out


def _basis(axis: dict[str, Any]) -> _PolynomialBasis | None:
    """The axis's polynomial basis, or None when it is interpolated linearly."""
    if axis.get("basis", "linear") == "symmetric_polynomial":
        return _PolynomialBasis(axis)
    return None


def _extend(points: np.ndarray, values: np.ndarray, axis: int) -> tuple:
    """Add a linearly extrapolated point past each end of ``axis``, as pybamm does.

    pybamm interpolates a spatial variable between ghost points one cell beyond the
    mesh, so a query at the mesh edges, between the outermost node and the boundary,
    is extrapolated rather than filled.
    """
    if len(points) < 2:
        return points, values
    first = 2 * np.take(values, [0], axis=axis) - np.take(values, [1], axis=axis)
    last = 2 * np.take(values, [-1], axis=axis) - np.take(values, [-2], axis=axis)
    extended_points = np.concatenate(
        [[2 * points[0] - points[1]], points, [2 * points[-1] - points[-2]]]
    )
    return extended_points, np.concatenate([first, values, last], axis=axis)


def _as_float_array(values: list[Any]) -> np.ndarray:
    return np.array([np.nan if v is None else v for v in values], dtype=float)


def _is_accepted(response: Any) -> bool:
    return (
        isinstance(response, dict)
        and "time_series" not in response
        and bool(_job_id(response))
    )


def _job_id(response: dict[str, Any]) -> str:
    detail = response.get("detail") or {}
    return detail.get("job_id") or response.get("job_id") or ""
