"""Metric suite client: train surrogates of a suite's KPIs and predict with them.

A surrogate samples a metric suite over a box of design variables (a Latin
hypercube), simulates each sample, and fits one Gaussian process per KPI. Once
it is ``ready``, :meth:`MetricSuiteClient.predict` evaluates every KPI at any
design point locally, without another simulation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import time
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict

from .models import PaginatedList, _build_endpoint, _parse_list_response

#: Statuses a surrogate does not leave without an extend.
_FINISHED = ("ready", "failed")


class MetricSuiteSurrogate(BaseModel):
    """A metric suite surrogate - accepts any fields from the API.

    The fields read most are ``status`` (``sampling``, ``training``, ``ready``
    or ``failed``), ``error``, ``design_variables``, ``metrics``,
    ``accuracy`` (held-out ``r2``, ``mae``, ``mae_pct_range`` and ``worst`` per
    KPI) and ``model``, the export :meth:`MetricSuiteClient.predict` reads.
    """

    model_config = ConfigDict(extra="allow")

    id: str
    status: str
    name: str | None = None
    error: str | None = None
    design_variables: list[dict[str, Any]] = []
    metrics: list[dict[str, Any]] = []
    model: dict[str, Any] | None = None


class MetricSuiteClient:
    """Client for metric suite surrogates."""

    def __init__(self, client: Any) -> None:
        """Initialize the MetricSuiteClient.

        Parameters
        ----------
        client : Any
            The HTTP client instance for making API requests.
        """
        self.client = client

    def create_surrogate(
        self,
        suite_id: str,
        parameterized_model_id: str,
        design_variables: list[dict[str, Any]],
        *,
        name: str | None = None,
        n_samples: int = 200,
        holdout: int = 40,
        study_id: str | None = None,
    ) -> MetricSuiteSurrogate:
        """Start training a surrogate of a suite's KPIs on a parameterized model.

        Each sample is simulated with every protocol in the suite, so this
        launches ``n_samples`` suite runs. Poll with :meth:`wait_for_surrogate`.

        Parameters
        ----------
        suite_id : str
            ID of the metric suite.
        parameterized_model_id : str
            ID of the parameterized model to simulate; it must be in the suite's
            project.
        design_variables : list[dict[str, Any]]
            The sampled box: ``{"key", "min", "max", "step"?, "baseline"}`` each.
            ``key`` is a parameter of the parameterized model that holds a plain
            number, and the range is in its units. Parameters the model
            calculates from it (live expressions, ElectrodeSOH and the like)
            follow in each simulation; those cannot be design variables
            themselves. A ``step`` snaps samples to ``min + k * step``. The
            steps must allow at least ``n_samples`` designs in all, and since
            samples that land on one design are one run, they must also leave
            at least ``holdout`` + 10 distinct designs among the samples.
        name : str | None, optional
            Display name. Defaults to the suite's name plus "surrogate".
        n_samples : int, optional
            Designs to simulate, at most 500. Defaults to 200.
        holdout : int, optional
            Samples held out to measure accuracy. Defaults to 40.
        study_id : str | None, optional
            Study to file the simulations under; one is created if omitted.

        Returns
        -------
        MetricSuiteSurrogate
            The new surrogate's ``id`` and ``status`` (``"sampling"``).
        """
        body: dict[str, Any] = {
            "parameterized_model_id": parameterized_model_id,
            "design_variables": design_variables,
            "n_samples": n_samples,
            "holdout": holdout,
        }
        if name is not None:
            body["name"] = name
        if study_id is not None:
            body["study_id"] = study_id
        response = self.client.post(f"/metric_suites/{suite_id}/surrogates", body)
        return MetricSuiteSurrogate(**response)

    def get_surrogate(self, surrogate_id: str) -> MetricSuiteSurrogate:
        """Get a surrogate with its accuracy and exported model.

        Parameters
        ----------
        surrogate_id : str
            ID of the surrogate.

        Returns
        -------
        MetricSuiteSurrogate
            The surrogate.
        """
        return MetricSuiteSurrogate(
            **self.client.get(f"/metric_suite_surrogates/{surrogate_id}")
        )

    def list_surrogates(
        self, suite_id: str, limit: int | None = None, offset: int | None = None
    ) -> PaginatedList[MetricSuiteSurrogate]:
        """List a suite's surrogates, newest first, without their models.

        Parameters
        ----------
        suite_id : str
            ID of the metric suite.
        limit : int | None, optional
            Page size, 1-100.
        offset : int | None, optional
            Number of surrogates to skip.

        Returns
        -------
        PaginatedList[MetricSuiteSurrogate]
            One page of surrogates.
        """
        endpoint = _build_endpoint(
            f"/metric_suites/{suite_id}/surrogates", {"limit": limit, "offset": offset}
        )
        return _parse_list_response(self.client.get(endpoint), MetricSuiteSurrogate)

    def extend_surrogate(
        self, surrogate_id: str, n_samples: int
    ) -> MetricSuiteSurrogate:
        """Add samples to a ready or failed surrogate, then retrain it.

        Parameters
        ----------
        surrogate_id : str
            ID of the surrogate.
        n_samples : int
            Designs to add; a surrogate holds at most 500 in total, and no more
            than its design variables' steps allow.

        Returns
        -------
        MetricSuiteSurrogate
            The surrogate, sampling again.
        """
        response = self.client.post(
            f"/metric_suite_surrogates/{surrogate_id}/extend", {"n_samples": n_samples}
        )
        return MetricSuiteSurrogate(**response)

    def delete_surrogate(self, surrogate_id: str) -> None:
        """Delete a surrogate. Its suite runs and simulations are kept.

        Parameters
        ----------
        surrogate_id : str
            ID of the surrogate.
        """
        self.client.delete(f"/metric_suite_surrogates/{surrogate_id}")

    def wait_for_surrogate(
        self,
        surrogate_id: str,
        timeout: float = 4 * 3600,
        poll_interval: float = 30,
        verbose: bool = True,
    ) -> MetricSuiteSurrogate:
        """Poll a surrogate until it is ready or has failed.

        Sampling simulates every design, so this can take hours. The server
        stops waiting for simulations after its own deadline and trains on
        those that finished.

        Parameters
        ----------
        surrogate_id : str
            ID of the surrogate.
        timeout : float, optional
            Seconds to wait. Defaults to four hours.
        poll_interval : float, optional
            Seconds between polls. Defaults to 30.
        verbose : bool, optional
            Print each status change. Defaults to True.

        Returns
        -------
        MetricSuiteSurrogate
            The surrogate, ``ready`` or ``failed``; check ``status`` and
            ``error``.

        Raises
        ------
        TimeoutError
            If it is still sampling or training after ``timeout`` seconds.
        """
        deadline = time.monotonic() + timeout
        last_status = None
        while True:
            surrogate = self.get_surrogate(surrogate_id)
            if verbose and surrogate.status != last_status:
                print(f"Surrogate {surrogate_id}: {surrogate.status}")
                last_status = surrogate.status
            if surrogate.status in _FINISHED:
                return surrogate
            if time.monotonic() + poll_interval > deadline:
                msg = (
                    f"Surrogate {surrogate_id} is still {surrogate.status} after "
                    f"{timeout:g} seconds"
                )
                raise TimeoutError(msg)
            time.sleep(poll_interval)

    @staticmethod
    def predict(
        surrogate: MetricSuiteSurrogate | Mapping[str, Any],
        design: Mapping[str, float] | Sequence[float],
    ) -> dict[str, float]:
        """Predict every KPI of a ready surrogate at one design point.

        Evaluated locally from the surrogate's exported Gaussian processes:
        ``z = (x - xm) / xs``; per KPI ``k_i = c (1 + r + r**2 / 3) exp(-r)``
        with ``r = sqrt(5) * ||(z - Z_i) / ls||``, and
        ``y = ys * sum_i(alpha_i * k_i) + ym``.

        Parameters
        ----------
        surrogate : MetricSuiteSurrogate | Mapping[str, Any]
            A ready surrogate, as returned by :meth:`get_surrogate`.
        design : Mapping[str, float] | Sequence[float]
            Design-variable values by model parameter name, or in the
            surrogate's ``design_variables`` order. Keys left out take the variable's
            baseline.

        Returns
        -------
        dict[str, float]
            Prediction by KPI key, ``"<protocol key>.<metric name>"``.

        Raises
        ------
        ValueError
            If the surrogate has no model yet, or the design names unknown
            variables or has the wrong length.
        """
        if isinstance(surrogate, MetricSuiteSurrogate):
            export, variables = surrogate.model, surrogate.design_variables
            status = surrogate.status
        else:
            export, variables = surrogate.get("model"), surrogate["design_variables"]
            status = surrogate.get("status")
        if not export:
            msg = f"Surrogate is {status}; it has no model to predict with yet"
            raise ValueError(msg)
        if isinstance(design, Mapping):
            keys = [v["key"] for v in variables]
            if unknown := sorted(set(design) - set(keys)):
                msg = f"Unknown design variables {unknown}; expected some of {keys}"
                raise ValueError(msg)
            x = [float(design.get(v["key"], v["baseline"])) for v in variables]
        else:
            x = [float(v) for v in design]
            if len(x) != len(variables):
                msg = f"Expected {len(variables)} design values, got {len(x)}"
                raise ValueError(msg)

        z = (np.asarray(x) - np.asarray(export["xm"])) / np.asarray(export["xs"])
        centers = np.asarray(export["Z"])
        result = {}
        for out in export["outputs"]:
            r = np.sqrt(5.0) * np.linalg.norm(
                (z - centers) / np.asarray(out["ls"]), axis=1
            )
            k = out["c"] * (1.0 + r + r * r / 3.0) * np.exp(-r)
            result[out["key"]] = float(
                out["ys"] * (k @ np.asarray(out["alpha"])) + out["ym"]
            )
        return result
