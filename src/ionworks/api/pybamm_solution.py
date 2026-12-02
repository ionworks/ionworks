"""The result of a pybamm simulation run on Ionworks, read like a pybamm.Solution."""

from concurrent.futures import Future, ThreadPoolExecutor
from functools import cached_property
from itertools import pairwise
import threading
import time
from types import SimpleNamespace
from typing import Any
import weakref

import numpy as np

from ._pybamm_ucp import outside_ramps
from .errors import IonworksError

_TIME = "Time [s]"
_STEP = "Step count"
_CYCLE = "Cycle count"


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

    def __call__(self, t: Any) -> np.ndarray:
        """Linearly interpolate the variable at time(s) ``t`` in seconds."""
        return np.interp(t, self._t, self.entries)


class _Readable:
    """Times, variables and plots, shared by a remote run and its cycles and steps."""

    #: The run whose data this reads, and which of its steps.
    _root: "RemoteSolution"
    _steps: "slice | list[slice]"

    @property
    def t(self) -> np.ndarray:
        """Solution times in seconds."""
        return self._root._report(self._root._stored_t(), self._steps)

    def __getitem__(self, name: str) -> RemoteVariable:
        values = self._root._report(self._root._run_values(name), self._steps)
        self._read[name] = None
        return RemoteVariable(self.t, values)

    @property
    def data(self) -> dict[str, np.ndarray]:
        """Every variable read so far, by name, as ``pybamm.Solution.data``."""
        return {name: self[name].data for name in self._read}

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

        Only scalar variables can be read remotely; a spatial one raises
        ``KeyError`` with the server's reason.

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

        if variables is not None:
            names = [variables] if isinstance(variables, str) else variables
            self._root._evaluate_missing(names)
        return pybamm.Solution.get_data_dict(
            self, variables, short_names, cycles_and_steps
        )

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

    def plot(self, output_variables: list[str] | None = None, show: bool = True) -> Any:
        """Plot scalar variables against time, one panel each.

        Parameters
        ----------
        output_variables : list of str, optional
            Variables to plot. Defaults to voltage and current.
        show : bool, optional
            Whether to call ``matplotlib.pyplot.show``. Defaults to True.

        Returns
        -------
        matplotlib.figure.Figure
            The figure.
        """
        import matplotlib.pyplot as plt

        names = output_variables or ["Voltage [V]", "Current [A]"]
        fig, axes = plt.subplots(len(names), 1, sharex=True, squeeze=False)
        t = self.t
        for ax, name in zip(axes[:, 0], names, strict=True):
            ax.plot(t, self[name].entries)
            ax.set_ylabel(name)
        axes[-1, 0].set_xlabel(_TIME)
        fig.tight_layout()
        if show:
            plt.show()
        return fig

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        raise _Unsupported(
            f"{type(self).__name__} does not support Solution.{name} yet; index the "
            "solution by variable name instead."
        )


class RemoteSolution(_Readable):
    """A simulation run on Ionworks, read like a ``pybamm.Solution``.

    The first read of ``t`` or a variable waits for the run. A variable not stored is
    evaluated on the server on first read; list it in the simulation's
    ``output_variables`` to store it with every run of a sweep instead.

    ``"Discharge capacity [A.h]"`` is pybamm's, signed and continuous over the run:
    the result's ``"Capacity [A.h]"``, not its stored per-step column.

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
        Seconds to wait for the run, or for a variable's evaluation. Defaults to 600.
    poll_interval : float, optional
        Seconds between status polls. Defaults to 2.
    experiment : bool, optional
        Whether the run came from a ``pybamm.Experiment``. Without one ``cycles`` is
        empty, as for a plain pybamm solve. Defaults to True.
    model : pybamm.BaseModel, optional
        The run's model. With it ``summary_variables`` is pybamm's, over the model's
        summary variables; without it any scalar variable can be summarised.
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
    """

    def __init__(
        self,
        client: Any,
        simulation_id: str,
        *,
        period: float | list[list[float | None]] | None = None,
        timeout: float = 600,
        poll_interval: float = 2,
        experiment: bool = True,
        model: Any = None,
        esoh_solver: Any = None,
        inputs: dict[str, float] | None = None,
        save_at_cycles: int | list[int] | None = None,
        planned_cycles: int | None = None,
    ) -> None:
        self._root = self
        self._read: dict[str, None] = {}
        self._client = client
        self.simulation_id = simulation_id
        self._period = period
        self.timeout = timeout
        self.poll_interval = poll_interval
        self._experiment = experiment
        self._model = model
        self._esoh_solver = esoh_solver
        self._inputs = inputs or {}
        self._save_at_cycles = save_at_cycles
        self._planned_cycles = planned_cycles
        self._columns: _Columns | None = None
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
        self._batch = _Batch([self])

    def wait(self) -> "RemoteSolution":
        """Block until the run has finished, raising if it failed or timed out.

        Returns
        -------
        RemoteSolution
            This solution, for chaining.
        """
        if not self._complete:
            self._batch.wait_for(self)
        return self

    def __getstate__(self) -> dict[str, Any]:
        """Leave out the batch and any download ahead, which do not pickle.

        Returns
        -------
        dict[str, Any]
            The solution's attributes, without its batch or download ahead.
        """
        state = self.__dict__.copy()
        state.pop("_batch", None)
        state.pop("_ahead", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore a pickled or copied solution as a batch of its own.

        Parameters
        ----------
        state : dict[str, Any]
            Attributes from ``__getstate__``, or from a pickle made before batches,
            which has no ``_settled``.
        """
        super().__setstate__({"_settled": False, **state})
        self._ahead = None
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
        """
        if not self._experiment:
            return None
        if self._model is None:
            return RemoteSummaryVariables(self._every_cycle())
        import pybamm

        # One evaluation job for everything the summary reads, not one per variable.
        names = list(self._model.summary_variables)
        if self._esoh_solver is not None:
            names += [name for name in _ESOH_INPUTS if name in self._model.variables]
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
                self._columns = self._batch.fetch(self)
            except IonworksError as error:
                if error.status_code != 404:
                    raise
                # A rerun clears stored results, maybe after a poll saw this run done.
                self._complete = False
                self.wait()
                self._columns = self._batch.fetch(self)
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
                # A step belongs to the cycle it starts in.
                self._cycle_steps = [
                    slice(start, stop)
                    for start, stop in pairwise(_bounds(cycle[bounds[:-1]]))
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

    def _report(
        self, entries: np.ndarray, steps: slice | list[slice] = slice(None)
    ) -> np.ndarray:
        """Return stored-row ``entries`` over ``steps`` at the reported times."""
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
        elif self._period is None and isinstance(steps, slice):
            return entries[every[picked[0]][0].start : every[picked[-1]][0].stop]
        segments = [every[i] for i in picked]
        stored = self._stored_t()
        return np.concatenate(
            [
                entries[rows]
                if times is None
                else np.interp(times, stored[rows], entries[rows])
                for rows, times in segments
            ]
        )

    def _run_values(self, name: str) -> np.ndarray:
        """Return ``name`` over every stored row, evaluating it if it is not stored."""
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
            if name not in columns and name not in self._failed
        ]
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

    def _wait_for_evaluation(self, names: list[str], job_id: str) -> None:
        label = ", ".join(f"'{name}'" for name in names)
        deadline = time.monotonic() + self.timeout
        while True:
            job = self._client.job.get(job_id)
            if job.is_terminal:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Evaluating {label} did not finish within {self.timeout}s "
                    f"(job {job_id})."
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
            if statuses.get(member.simulation_id) not in _RUNNING_STATUSES:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Simulation {member.simulation_id} did not complete within "
                    f"{member.timeout} seconds"
                )
            time.sleep(min(member.poll_interval, remaining))
        # Failed, canceled, or no job to report (results from before jobs). The
        # second's floor lets a run settled at the deadline say why.
        simulations.wait_for_completion(
            member.simulation_id,
            timeout=max(deadline - time.monotonic(), 1.0),
            poll_interval=member.poll_interval,
            verbose=False,
        )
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
                            other._client.simulation._time_series, other.simulation_id
                        )
            ahead = member._ahead
        if ahead is not None and ahead.exception() is None:
            frame = ahead.result()
        else:
            frame = member._client.simulation._time_series(member.simulation_id)
        columns = _Columns(frame)
        with self._lock:
            member._ahead = None
            if member._columns is None:
                member._columns = columns
            return member._columns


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
_ESOH_INPUTS = (
    "Negative electrode capacity [A.h]",
    "Positive electrode capacity [A.h]",
    "Total lithium capacity in particles [A.h]",
)


class _Columns:
    """The stored time series, each column converted to floats when first read.

    Columns that are not numbers (a step type, a label) stay unread until asked for.
    """

    def __init__(self, frame: Any) -> None:
        self._raw = {str(name): frame[name] for name in frame.columns}
        self._arrays: dict[str, np.ndarray] = {}
        #: The rows a pybamm run has; None for all of them.
        self._keep: np.ndarray | None = None
        names = (_STEP, _TIME, "Ambient temperature [degC]")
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
