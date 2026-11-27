"""The result of a pybamm simulation run on Ionworks, read like a pybamm.Solution."""

from functools import cached_property
from itertools import pairwise
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

from ._pybamm_ucp import outside_ramps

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
        return RemoteVariable(self.t, values)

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

    ``"Discharge capacity [A.h]"`` is pybamm's: signed and continuous over the run.
    ``client.simulation.get_result`` returns the stored column, which is positive and
    restarts at zero on every step.

    ``cycles`` holds one solution per experiment cycle, and each cycle's ``steps`` one
    per step, as in pybamm.

    Parameters
    ----------
    client : ionworks.api.Client
        API client used to fetch and evaluate variables.
    simulation_id : str
        Id of the submitted simulation.
    period : float, optional
        Recording interval the experiment asked for, in seconds. The server samples
        at its own interval, so, as pybamm does, each step is reported every
        ``period`` seconds from its start plus at its end, interpolating linearly
        within the step only. Defaults to the stored times.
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
        period: float | None = None,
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
        #: Per step: the stored rows it spans and the times it is reported at.
        self._segments: list[tuple[slice, np.ndarray]] | None = None
        self._skipped: set[int] | None = None
        self._capacity: np.ndarray | None = None
        #: Variables the server could not evaluate, with its reason.
        self._failed: dict[str, str] = {}
        self._cycles: list[RemoteSubSolution] | None = None
        self._complete = False

    def wait(self) -> "RemoteSolution":
        """Block until the run has finished, raising if it failed or timed out.

        Returns
        -------
        RemoteSolution
            This solution, for chaining.
        """
        if not self._complete:
            self._client.simulation.wait_for_completion(
                self.simulation_id,
                timeout=self.timeout,
                poll_interval=self.poll_interval,
                verbose=False,
            )
            self._complete = True
        return self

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
        count = self._planned_cycles or len(every)
        return [
            cycle if _saved(number, count, self._save_at_cycles) else None
            for number, cycle in enumerate(every, start=1)
        ]

    def _every_cycle(self) -> list["RemoteSubSolution"]:
        if not self._experiment:
            return []
        if self._cycles is None:
            columns = self._stored()
            cycle = columns.get(_CYCLE)
            if cycle is None or _STEP not in columns:
                raise self._no_cycle_columns()
            # A step belongs to the cycle it starts in.
            ids = cycle[[rows.start for rows, _ in self._step_segments()]]
            self._cycles = [
                RemoteSubSolution(self, slice(start, stop), cycle=True)
                for start, stop in pairwise(_bounds(ids))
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
            frame = self._client.simulation.get_result(self.simulation_id).time_series
            self._columns = _Columns(frame)
        return self._columns

    def _stored_t(self) -> np.ndarray:
        return self._stored()[_TIME]

    def _step_segments(self) -> list[tuple[slice, np.ndarray]]:
        """Split the stored rows by step and pick each step's reporting times."""
        if self._segments is None:
            columns = self._stored()
            stored = columns[_TIME]
            steps = columns.get(_STEP)
            # Without step boundaries the whole run is treated as one step.
            bounds = [0, len(stored)] if steps is None else _bounds(steps)
            self._segments = []
            for start, stop in pairwise(bounds):
                if self._period is None:
                    times = stored[start:stop]
                else:
                    t0, t1 = stored[start], stored[stop - 1]
                    times = np.arange(t0, t1, self._period)
                    # Float steps can land a hair short of the end; keep one end.
                    times = times[times < t1 - 1e-9 * max(1.0, abs(t1))]
                    times = np.append(times, t1)
                self._segments.append((slice(start, stop), times))
        return self._segments

    def _skipped_steps(self) -> set[int]:
        """Steps already finished at their start: one point, at a neighbour's time.

        pybamm drops such a step's point when it joins steps into a cycle or a run.
        """
        if self._skipped is None:
            segments = self._step_segments()
            ends = [(times[0], times[-1]) for _, times in segments]
            self._skipped = {
                i
                for i, (_, times) in enumerate(segments)
                if len(times) == 1
                and (
                    (i > 0 and times[0] == ends[i - 1][1])
                    or (i + 1 < len(ends) and times[0] == ends[i + 1][0])
                )
            }
        return self._skipped

    def _report(
        self, entries: np.ndarray, steps: slice | list[slice] = slice(None)
    ) -> np.ndarray:
        """Return stored-row ``entries`` over ``steps`` at the reported times."""
        if isinstance(steps, list):
            return np.concatenate([self._report(entries, part) for part in steps])
        segments = self._step_segments()
        chosen = range(len(segments))[steps]
        kept = chosen
        if len(chosen) > 1:
            kept = [i for i in chosen if i not in self._skipped_steps()]
        if self._period is None:
            if len(kept) == len(chosen):
                return entries[segments[kept[0]][0].start : segments[kept[-1]][0].stop]
            return np.concatenate([entries[segments[i][0]] for i in kept])
        stored = self._stored_t()
        return np.concatenate(
            [
                np.interp(times, stored[rows], entries[rows])
                for rows, times in (segments[i] for i in kept)
            ]
        )

    def _run_values(self, name: str) -> np.ndarray:
        """Return ``name`` over every stored row, evaluating it if it is not stored."""
        columns = self._stored()
        if name == "Discharge capacity [A.h]" and name in columns:
            return self._discharge_capacity()
        if name not in columns:
            self._evaluate_missing([name])
        if name in self._failed:
            raise KeyError(f"{name}: {self._failed[name]}")
        if name not in columns:
            raise KeyError(f"{name}: not returned for simulation {self.simulation_id}")
        return columns[name]

    def _discharge_capacity(self) -> np.ndarray:
        """PyBaMM's signed capacity, continuous across steps and cycles.

        Ionworks stores separate positive discharge and charge integrals, each
        starting at zero per step. Keep their difference and carry each step's
        final value forward; integrating sampled current would lose accuracy.
        """
        if self._capacity is None:
            columns = self._stored()
            charge = columns.get("Charge capacity [A.h]")
            if charge is None:
                raise NotImplementedError(
                    "PyBaMM discharge capacity requires stored charge capacity "
                    "to reconstruct the signed integral."
                )
            capacity = columns["Discharge capacity [A.h]"] - charge
            if len(capacity):
                stops = np.array([rows.stop for rows, _ in self._step_segments()])
                offsets = np.r_[0.0, np.cumsum(capacity[stops[:-1] - 1])]
                capacity = capacity + np.repeat(offsets, np.diff(stops, prepend=0))
            self._capacity = capacity
        return self._capacity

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
