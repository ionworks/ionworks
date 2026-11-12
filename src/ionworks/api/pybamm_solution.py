"""The result of a pybamm simulation run on Ionworks, read like a pybamm.Solution."""

import time
from typing import Any

import numpy as np

_TIME = "Time [s]"
_STEP = "Step count"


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


class RemoteSolution:
    """A simulation run on Ionworks, read like a ``pybamm.Solution``.

    The first read of ``t`` or a variable waits for the run. A variable not stored is
    evaluated on the server on first read; list it in the simulation's
    ``output_variables`` to store it with every run of a sweep instead.

    ``"Discharge capacity [A.h]"`` is pybamm's: signed and continuous over the run.
    ``client.simulation.get_result`` returns the stored column, which is positive and
    restarts at zero on every step.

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
    """

    def __init__(
        self,
        client: Any,
        simulation_id: str,
        *,
        period: float | None = None,
        timeout: float = 600,
        poll_interval: float = 2,
    ) -> None:
        self._client = client
        self.simulation_id = simulation_id
        self._period = period
        self.timeout = timeout
        self.poll_interval = poll_interval
        self._columns: _Columns | None = None
        #: Per step: the stored rows it spans and the times it is reported at.
        self._segments: list[tuple[slice, np.ndarray]] | None = None
        self._capacity: np.ndarray | None = None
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
            if steps is None:
                # Without step boundaries the whole run is treated as one step.
                bounds = [0, len(stored)]
            else:
                changes = np.flatnonzero(np.diff(steps)) + 1
                bounds = [0, *changes.tolist(), len(stored)]
            self._segments = []
            for start, stop in zip(bounds[:-1], bounds[1:], strict=True):
                t0, t1 = stored[start], stored[stop - 1]
                times = np.arange(t0, t1, self._period)
                # Float steps can land a hair short of the end; keep one end point.
                times = times[times < t1 - 1e-9 * max(1.0, abs(t1))]
                self._segments.append((slice(start, stop), np.append(times, t1)))
        return self._segments

    def _resample(self, entries: np.ndarray) -> np.ndarray:
        if self._period is None:
            return entries
        stored = self._stored_t()
        return np.concatenate(
            [
                np.interp(times, stored[rows], entries[rows])
                for rows, times in self._step_segments()
            ]
        )

    @property
    def t(self) -> np.ndarray:
        """Solution times in seconds."""
        return self._resample(self._stored_t())

    def __getitem__(self, name: str) -> RemoteVariable:
        columns = self._stored()
        if name == "Discharge capacity [A.h]" and name in columns:
            return RemoteVariable(self.t, self._resample(self._discharge_capacity()))
        if name not in columns:
            columns[name] = self._evaluate(name)
        return RemoteVariable(self.t, self._resample(columns[name]))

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
            steps = columns.get(_STEP)
            if steps is not None and len(capacity):
                starts = np.r_[0, np.flatnonzero(np.diff(steps)) + 1]
                stops = np.r_[starts[1:], len(capacity)]
                totals = capacity[stops - 1]
                offsets = np.r_[0.0, np.cumsum(totals[:-1])]
                capacity = capacity + np.repeat(offsets, stops - starts)
            self._capacity = capacity
        return self._capacity

    def _post_evaluate(self, name: str) -> Any:
        endpoint = f"/simulations/{self.simulation_id}/evaluate"
        return self._client.post(endpoint, {"variables": [name]})

    def _evaluate(self, name: str) -> np.ndarray:
        """Return ``name``'s values, evaluating it on the server if it is not stored."""
        response = self._post_evaluate(name)
        if _is_accepted(response):
            self._wait_for_evaluation(name, _job_id(response))
            response = self._post_evaluate(name)
            if _is_accepted(response):
                raise RuntimeError(
                    f"'{name}' was evaluated but is still not available for "
                    f"simulation {self.simulation_id}."
                )
        return _values(response, name, self.simulation_id)

    def _wait_for_evaluation(self, name: str, job_id: str) -> None:
        deadline = time.monotonic() + self.timeout
        while True:
            job = self._client.job.get(job_id)
            if job.is_terminal:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Evaluating '{name}' did not finish within {self.timeout}s "
                    f"(job {job_id})."
                )
            time.sleep(self.poll_interval)
        if job.is_failed:
            raise RuntimeError(f"Evaluating '{name}' failed: {job.error}")
        # The job completes even when a variable could not be evaluated, listing it
        # here instead; asking again would only start another job.
        for failure in (job.result or {}).get("failed_variables") or []:
            if failure.get("variable") == name:
                raise KeyError(f"{name}: {failure.get('error')}")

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
            f"RemoteSolution does not support Solution.{name} yet; index the "
            "solution by variable name instead."
        )


class _Unsupported(AttributeError, NotImplementedError):
    """An attribute of ``pybamm.Solution`` not supported yet.

    An ``AttributeError``, so ``hasattr`` and ``getattr(sol, name, None)`` probes
    still answer False or None.
    """


class _Columns:
    """The stored time series, each column converted to floats when first read.

    Columns that are not numbers (a step type, a label) stay unread until asked for.
    """

    def __init__(self, frame: Any) -> None:
        self._raw = {str(name): frame[name] for name in frame.columns}
        self._arrays: dict[str, np.ndarray] = {}

    def __contains__(self, name: str) -> bool:
        return name in self._arrays or name in self._raw

    def __getitem__(self, name: str) -> np.ndarray:
        if name not in self._arrays:
            # A column that fails to convert stays stored, never evaluated remotely.
            self._arrays[name] = _as_float_array(self._raw[name].to_list())
            del self._raw[name]
        return self._arrays[name]

    def __setitem__(self, name: str, values: np.ndarray) -> None:
        self._raw.pop(name, None)
        self._arrays[name] = values

    def get(self, name: str) -> np.ndarray | None:
        return self[name] if name in self else None


def _as_float_array(values: list[Any]) -> np.ndarray:
    return np.array([np.nan if v is None else v for v in values], dtype=float)


def _values(response: Any, name: str, simulation_id: str) -> np.ndarray:
    values = (response.get("time_series") or {}).get(name)
    if values is None:
        raise KeyError(f"{name}: not returned for simulation {simulation_id}")
    return _as_float_array(values)


def _is_accepted(response: Any) -> bool:
    return (
        isinstance(response, dict)
        and "time_series" not in response
        and bool(_job_id(response))
    )


def _job_id(response: dict[str, Any]) -> str:
    detail = response.get("detail") or {}
    return detail.get("job_id") or response.get("job_id") or ""
