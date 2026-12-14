"""Dashboard client for project dashboards and the plots on them.

This module provides the :class:`DashboardClient`. A dashboard is an ordered
list of saved plots. A plot is a *recipe* — a data plan the server executes, a
JavaScript transform that turns the plan's results into a Plotly figure, and
optional viewer controls — so it re-reads the project's data every time it is
rendered and picks up records added after it was saved.

Call :meth:`DashboardClient.reference` for the recipe format, and
:meth:`DashboardClient.dry_run` to check a recipe before saving it.
"""

from __future__ import annotations

import re
from typing import Any

from ._project_id import resolve_project_id
from .errors import IonworksError
from .models import (
    DashboardDocument,
    DashboardDocumentVersion,
    FigureResult,
    PaginatedList,
    ProjectDigest,
    RecipeReference,
    SentPlot,
    StudyDigest,
    _build_endpoint,
    _parse_list_response,
)

#: Plots one :meth:`DashboardClient.render` call may request (the API's cap).
MAX_RENDER_BATCH = 50

#: Document ids one list request may name (the API's cap on ``ids``).
MAX_IDS_PER_REQUEST = 100


def mixed_plot_title(x_axis: str, y_axis: str) -> str:
    """The default title of a plot of simulations against measurements.

    The axes without their units, as the app's plot builders name one, e.g.
    ``"Voltage vs Time (measured and simulated)"`` for ``Voltage [V]`` against
    ``Time [h]``.

    Parameters
    ----------
    x_axis, y_axis : str
        The plotted variables, with or without a ``[unit]`` suffix.

    Returns
    -------
    str
        The title.
    """

    def bare(name: str) -> str:
        return re.sub(r"\s*\[[^\]]*\]\s*$", "", name)

    return f"{bare(y_axis)} vs {bare(x_axis)} (measured and simulated)"


class DashboardClient:
    """Client for dashboards, saved plots, and recipe execution in a project.

    Every method accepts ``project_id`` as an optional argument. When omitted,
    the value falls back to the ``project_id`` configured on the parent
    :class:`~ionworks.api.Client` client (resolved from the
    ``IONWORKS_PROJECT_ID`` env var if not passed explicitly).
    """

    def __init__(self, client: Any) -> None:
        """Initialize the DashboardClient.

        Parameters
        ----------
        client : Any
            The HTTP client instance for making API requests.
        """
        self.client = client

    def _prefix(self, project_id: str | None) -> str:
        """Build the base URL prefix for dashboard endpoints."""
        project_id = resolve_project_id(self.client, project_id)
        return f"/projects/{project_id}/dashboards"

    # --- Documents --- #

    def list(
        self,
        project_id: str | None = None,
        limit: int | None = None,
        offset: int | None = None,
        *,
        kind: str | None = "dashboard",
        study_id: str | None = None,
    ) -> PaginatedList[DashboardDocument]:
        """List a project's dashboards (or its plots), newest first.

        Only dashboards are study-scoped; plots are always project-level.
        Pass ``study_id`` to list a study's dashboard, then use :meth:`get_plots`
        to fetch its plots.

        Parameters
        ----------
        project_id : str | None, optional
            The project ID. Defaults to the project_id set on the Ionworks client.
        limit : int | None, optional
            Maximum number of documents to return (the API caps a page at 100).
        offset : int | None, optional
            Number of documents to skip for pagination.
        kind : str | None, optional
            ``"dashboard"`` (the default), ``"plot"``, ``"draft"``, or None for
            every kind.
        study_id : str | None, optional
            List this study's dashboard instead of the project's own documents.
            Combining this with ``kind="plot"`` returns no documents.

        Returns
        -------
        PaginatedList[DashboardDocument]
            One page of documents, with ``.total`` for the full count.
        """
        endpoint = _build_endpoint(
            self._prefix(project_id),
            {"limit": limit, "offset": offset, "kind": kind, "study_id": study_id},
        )
        return _parse_list_response(self.client.get(endpoint), DashboardDocument)

    def get(self, document_id: str, project_id: str | None = None) -> DashboardDocument:
        """Get a dashboard, plot, or draft by ID.

        Parameters
        ----------
        document_id : str
            The ID of the dashboard or plot.
        project_id : str | None, optional
            The project ID. Defaults to the project_id set on the Ionworks client.

        Returns
        -------
        DashboardDocument
            The document. For a dashboard, ``plot_ids`` lists its plots in order.
        """
        endpoint = f"{self._prefix(project_id)}/{document_id}"
        return DashboardDocument(**self.client.get(endpoint))

    def get_plots(
        self, dashboard: str | DashboardDocument, project_id: str | None = None
    ) -> list[DashboardDocument]:
        """Get the saved plots on a dashboard, in display order.

        Parameters
        ----------
        dashboard : str | DashboardDocument
            The dashboard, or its ID (one more request).
        project_id : str | None, optional
            The project ID. Defaults to the project_id set on the Ionworks client.

        Returns
        -------
        list[DashboardDocument]
            The plots in the dashboard's ``plot_ids`` order, read one request per
            hundred. An id the API no longer returns (a plot deleted or hidden from
            the caller) is left out rather than failing the whole read.
        """
        if isinstance(dashboard, str):
            dashboard = self.get(dashboard, project_id)
        # Plots live in their dashboard's project, not necessarily the default.
        prefix = self._prefix(project_id or dashboard.project_id)
        plot_ids = dashboard.plot_ids
        by_id: dict[str, DashboardDocument] = {}
        for start in range(0, len(plot_ids), MAX_IDS_PER_REQUEST):
            chunk = plot_ids[start : start + MAX_IDS_PER_REQUEST]
            endpoint = _build_endpoint(
                prefix, {"ids": ",".join(chunk), "limit": MAX_IDS_PER_REQUEST}
            )
            page = _parse_list_response(self.client.get(endpoint), DashboardDocument)
            by_id.update((plot.id, plot) for plot in page)
        return [by_id[plot_id] for plot_id in plot_ids if plot_id in by_id]

    def create_dashboard(
        self,
        name: str,
        description: str | None = None,
        plot_ids: list[str] | None = None,
        project_id: str | None = None,
    ) -> DashboardDocument:
        """Create a dashboard.

        Parameters
        ----------
        name : str
            Display name (1-200 characters).
        description : str | None, optional
            What the dashboard shows and how its plots select records.
        plot_ids : list[str] | None, optional
            Saved plots to show, in order (at most 50, each a ``plot`` in this
            project). Defaults to an empty dashboard.
        project_id : str | None, optional
            The project ID. Defaults to the project_id set on the Ionworks client.

        Returns
        -------
        DashboardDocument
            The new dashboard.
        """
        return self._create(
            {
                "kind": "dashboard",
                "name": name,
                "description": description,
                "config": {"plotIds": list(plot_ids or []), "layout": {}},
            },
            project_id,
        )

    def create_plot(
        self,
        name: str,
        config: dict[str, Any],
        description: str | None = None,
        dashboard_id: str | None = None,
        project_id: str | None = None,
    ) -> DashboardDocument:
        """Save a plot recipe, optionally appending it to a dashboard.

        Parameters
        ----------
        name : str
            Display name (1-200 characters).
        config : dict[str, Any]
            The recipe, ``{"plan": ..., "transform": ..., "params": ...}``. See
            :meth:`reference` for the format; the API rejects an invalid recipe
            with a ``BAD_REQUEST`` naming the offending field.
        description : str | None, optional
            What the plot shows and which records it selects.
        dashboard_id : str | None, optional
            A dashboard to append the new plot to (see :meth:`add_plot`).
        project_id : str | None, optional
            The project ID. Defaults to the project_id set on the Ionworks client.

        Returns
        -------
        DashboardDocument
            The new plot.

        Raises
        ------
        IonworksError
            If the plot cannot be put on ``dashboard_id`` (it already holds 50
            plots, or another editor saved it meanwhile). Cleanup of the new
            plot is attempted; a cleanup failure preserves the original error.

        Examples
        --------
        Check a recipe, then save it onto a dashboard::

            result = client.dashboard.dry_run(recipe)
            if result.ok:
                client.dashboard.create_plot(
                    "Capacity fade", recipe, dashboard_id=dashboard.id
                )
        """
        # Read first, so a missing dashboard fails before anything is saved.
        dashboard = self.get(dashboard_id, project_id) if dashboard_id else None
        plot = self._create(
            {
                "kind": "plot",
                "name": name,
                "description": description,
                "config": config,
            },
            project_id,
        )
        if dashboard is not None:
            try:
                self._set_plot_ids(
                    dashboard, [*dashboard.plot_ids, plot.id], project_id
                )
            except IonworksError:
                # The caller never sees the new id, so a retry would save a
                # second copy; undo the save rather than leave an orphan.
                try:
                    self.delete(plot.id, project_id)
                except IonworksError:
                    pass
                raise
        return plot

    def _run_member(self, simulation_id: str) -> dict[str, Any]:
        """A run as the simulation builder lists it: named, with its model and protocol.

        Parameters
        ----------
        simulation_id : str
            The run to describe.

        Returns
        -------
        dict[str, Any]
            The run's id, its legend name ``"model (run) · protocol"``, and the
            ``Model`` and ``Protocol`` details the plot's legend and hover read.
        """
        run = self.client.get(f"/simulations/{simulation_id}?summary=true") or {}
        model = run.get("parameterized_model") or {}
        name = model.get("name")
        if name and model.get("is_current_version") is False:
            if model.get("version_number") is not None:
                name = f"{name} · v{model['version_number']}"
        protocol = ((run.get("experiment") or {}).get("template") or {}).get("name")
        details = {
            key: value
            for key, value in (("Model", name), ("Protocol", protocol))
            if isinstance(value, str) and value
        }
        label = " · ".join(
            part
            for part in (name and f"{name} ({simulation_id[:8]})", protocol)
            if part
        )
        return {
            "id": simulation_id,
            "name": label or simulation_id[:8],
            "details": details,
        }

    def compare_simulations_with_measurements(
        self,
        simulation_ids: list[str],
        measurement_ids: list[str],
        x_axis: str = "Time [s]",
        y_axis: str = "Voltage [V]",
        title: str | None = None,
        dashboard_id: str | None = None,
        new_dashboard_name: str | None = None,
        project_id: str | None = None,
    ) -> SentPlot:
        """Save a plot drawing simulations as lines and measurements as markers.

        Both are read on the same axes: a time axis in minutes or hours reads a
        measurement's ``Time [s]`` and converts it, a time axis starts each
        measurement at zero as a simulation starts, and ``Capacity [A.h]`` reads a
        measurement's ``Net capacity [A.h]`` when it has no ``Capacity [A.h]``. The
        server renders the plot before saving it and refuses one in which no
        measurement has data on both axes.

        Parameters
        ----------
        simulation_ids : list[str]
            Completed simulations to draw, at most 50.
        measurement_ids : list[str]
            Time-series measurements to overlay, at most 10.
        x_axis, y_axis : str, optional
            The variables to plot, as the simulation names them. Defaults to voltage
            against time.
        title : str | None, optional
            The plot's name. Defaults to its axes without units, as the app names
            one: ``"Voltage vs Time (measured and simulated)"``.
        dashboard_id : str | None, optional
            A dashboard to put the plot on. Give this or ``new_dashboard_name``.
        new_dashboard_name : str | None, optional
            Create a dashboard with this name for the plot instead.
        project_id : str | None, optional
            The project ID. Defaults to the project_id set on the Ionworks client.

        Returns
        -------
        SentPlot
            The new plot's ``plot_id`` and the ``dashboard_id`` it was put on.

        Raises
        ------
        IonworksError
            If the plot cannot be drawn (no measurement has data on both axes, a
            simulation has not completed) or the dashboard cannot be found.

        Examples
        --------
        Overlay a cycler run on the simulation of its protocol::

            sent = client.dashboard.compare_simulations_with_measurements(
                [simulation.id], [measurement.id], new_dashboard_name="Validation"
            )
        """
        if (dashboard_id is None) == (new_dashboard_name is None):
            raise ValueError("Give exactly one of dashboard_id or new_dashboard_name")
        if title is None:
            title = mixed_plot_title(x_axis, y_axis)
        measurements = [
            {"id": mid, "name": self.client.get(f"/cell_measurements/{mid}")["name"]}
            for mid in measurement_ids
        ]
        members = [self._run_member(sid) for sid in simulation_ids]
        body: dict[str, Any] = {
            "title": title,
            "origin": {
                "kind": "simulation_plot",
                "config": {
                    "type": "line-chart",
                    "plotType": "Time series",
                    "xAxis": x_axis,
                    "yAxis": y_axis,
                },
                "members": members,
                "single": len(simulation_ids) == 1,
                "measurements": measurements,
            },
        }
        if dashboard_id is not None:
            body["dashboardId"] = dashboard_id
        else:
            body["newDashboardName"] = new_dashboard_name
        return SentPlot.model_validate(
            self.client.post(f"{self._prefix(project_id)}/send-plot", body)
        )

    def _create(
        self, body: dict[str, Any], project_id: str | None
    ) -> DashboardDocument:
        response_data = self.client.post(self._prefix(project_id), body)
        return DashboardDocument(**response_data)

    def update(
        self,
        document_id: str,
        data: dict[str, Any],
        project_id: str | None = None,
        *,
        expected_updated_at: str | None = None,
    ) -> DashboardDocument:
        """Update a dashboard or plot (partial update).

        Each save records the previous state as a version (see :meth:`versions`).

        Parameters
        ----------
        document_id : str
            The ID of the dashboard or plot.
        data : dict[str, Any]
            Any of ``name``, ``description`` (None clears it) and ``config``
            (replaced whole: a dashboard's ``{"plotIds", "layout"}`` or a plot's
            recipe).
        project_id : str | None, optional
            The project ID. Defaults to the project_id set on the Ionworks client.
        expected_updated_at : str | None, optional
            The ``updated_at`` of the copy you edited. The save is rejected with a
            ``CONFLICT`` if the document changed since. When omitted, the current
            value is read first, so the save overwrites any concurrent edit.

        Returns
        -------
        DashboardDocument
            The updated document.
        """
        if expected_updated_at is None:
            expected_updated_at = self.get(document_id, project_id).updated_at
        endpoint = f"{self._prefix(project_id)}/{document_id}"
        response_data = self.client.patch(
            endpoint, {**data, "expected_updated_at": expected_updated_at}
        )
        return DashboardDocument(**response_data)

    def add_plot(
        self,
        dashboard_id: str,
        plot_id: str,
        project_id: str | None = None,
        *,
        position: int | None = None,
    ) -> DashboardDocument:
        """Put a saved plot on a dashboard.

        Parameters
        ----------
        dashboard_id : str
            The ID of the dashboard.
        plot_id : str
            The ID of a saved plot in the same project.
        project_id : str | None, optional
            The project ID. Defaults to the project_id set on the Ionworks client.
        position : int | None, optional
            Index to insert at. Defaults to the end. A plot already on the
            dashboard is moved rather than duplicated.

        Returns
        -------
        DashboardDocument
            The updated dashboard.
        """
        dashboard = self.get(dashboard_id, project_id)
        plot_ids = [existing for existing in dashboard.plot_ids if existing != plot_id]
        plot_ids.insert(len(plot_ids) if position is None else position, plot_id)
        return self._set_plot_ids(dashboard, plot_ids, project_id)

    def remove_plot(
        self, dashboard_id: str, plot_id: str, project_id: str | None = None
    ) -> DashboardDocument:
        """Take a plot off a dashboard. The plot itself is kept.

        Parameters
        ----------
        dashboard_id : str
            The ID of the dashboard.
        plot_id : str
            The ID of the plot to remove from it.
        project_id : str | None, optional
            The project ID. Defaults to the project_id set on the Ionworks client.

        Returns
        -------
        DashboardDocument
            The updated dashboard (unchanged if the plot was not on it).
        """
        dashboard = self.get(dashboard_id, project_id)
        plot_ids = [existing for existing in dashboard.plot_ids if existing != plot_id]
        if len(plot_ids) == len(dashboard.plot_ids):
            return dashboard
        return self._set_plot_ids(dashboard, plot_ids, project_id)

    def _set_plot_ids(
        self,
        dashboard: DashboardDocument,
        plot_ids: list[str],
        project_id: str | None,
    ) -> DashboardDocument:
        # Optimistic against the copy just read, so a concurrent edit of the
        # dashboard surfaces as a CONFLICT instead of being overwritten.
        return self.update(
            dashboard.id,
            {"config": {**dashboard.config, "plotIds": plot_ids}},
            project_id,
            expected_updated_at=dashboard.updated_at,
        )

    def delete(self, document_id: str, project_id: str | None = None) -> None:
        """Delete a dashboard or plot.

        Deleting a dashboard keeps its plots. A plot still on any dashboard
        cannot be deleted (``CONFLICT``, with that dashboard's id in
        ``detail["existing_id"]``); :meth:`remove_plot` it first.

        Parameters
        ----------
        document_id : str
            The ID of the dashboard or plot.
        project_id : str | None, optional
            The project ID. Defaults to the project_id set on the Ionworks client.
        """
        self.client.delete(f"{self._prefix(project_id)}/{document_id}")

    def versions(
        self, document_id: str, project_id: str | None = None
    ) -> list[DashboardDocumentVersion]:
        """List the prior saved states of a dashboard or plot, newest first.

        Parameters
        ----------
        document_id : str
            The ID of the dashboard or plot.
        project_id : str | None, optional
            The project ID. Defaults to the project_id set on the Ionworks client.

        Returns
        -------
        list[DashboardDocumentVersion]
            Up to the 50 most recent versions.
        """
        endpoint = f"{self._prefix(project_id)}/{document_id}/versions"
        items = self.client.get(endpoint).get("items", [])
        return [DashboardDocumentVersion(**item) for item in items]

    # --- Rendering --- #

    def render(
        self,
        plot_ids: list[str],
        params: dict[str, dict[str, Any]] | None = None,
        project_id: str | None = None,
    ) -> list[FigureResult]:
        """Render saved plots against the project's current data.

        Parameters
        ----------
        plot_ids : list[str]
            The plots to render (1-50).
        params : dict[str, dict[str, Any]] | None, optional
            Control values per plot, ``{plot_id: {param_name: value}}``. Unset
            params take the recipe's defaults.
        project_id : str | None, optional
            The project ID. Defaults to the project_id set on the Ionworks client.

        Returns
        -------
        list[FigureResult]
            One result per requested plot, in order. A plot that fails has
            ``ok=False`` and an ``error`` instead of raising.

        Raises
        ------
        ValueError
            If ``plot_ids`` is empty or longer than 50.
        """
        if not 1 <= len(plot_ids) <= MAX_RENDER_BATCH:
            raise ValueError(
                f"render takes 1 to {MAX_RENDER_BATCH} plot ids; got {len(plot_ids)}."
            )
        params = params or {}
        body = {
            "plots": [
                {"plot_id": plot_id, "params": params.get(plot_id, {})}
                for plot_id in plot_ids
            ]
        }
        response_data = self.client.post(
            f"{self._prefix(project_id)}/figures", body, read_only=True
        )
        return [FigureResult(**item) for item in response_data.get("figures", [])]

    def render_dashboard(
        self, dashboard_id: str, project_id: str | None = None
    ) -> list[FigureResult]:
        """Render every plot on a dashboard with its default control values.

        Parameters
        ----------
        dashboard_id : str
            The ID of the dashboard.
        project_id : str | None, optional
            The project ID. Defaults to the project_id set on the Ionworks client.

        Returns
        -------
        list[FigureResult]
            One result per plot, in dashboard order (empty for an empty dashboard).
        """
        plot_ids = self.get(dashboard_id, project_id).plot_ids
        if not plot_ids:
            return []
        return self.render(plot_ids, project_id=project_id)

    def dry_run(
        self,
        config: dict[str, Any],
        params: dict[str, Any] | None = None,
        project_id: str | None = None,
    ) -> FigureResult:
        """Execute an unsaved recipe once, without saving or caching it.

        This is how to validate a recipe: the result reports whether it rendered,
        the trace and point counts, axis ranges, per-step row counts and
        per-column statistics, and data warnings.

        Parameters
        ----------
        config : dict[str, Any]
            The recipe, ``{"plan": ..., "transform": ..., "params": ...}``.
        params : dict[str, Any] | None, optional
            Control values to render with. Unset params take their defaults.
        project_id : str | None, optional
            The project ID. Defaults to the project_id set on the Ionworks client.

        Returns
        -------
        FigureResult
            The rendered figure, or ``ok=False`` with an ``error`` explaining
            what failed at execution time.

        Raises
        ------
        IonworksError
            With HTTP 400 (``BAD_REQUEST``) if the recipe does not match the
            format at all (an unknown step op, a missing field).
        """
        body = {"config": config, "params": params or {}}
        response_data = self.client.post(
            f"{self._prefix(project_id)}/dry-run", body, read_only=True
        )
        return FigureResult(**response_data)

    # --- Authoring context --- #

    def reference(self, project_id: str | None = None) -> RecipeReference:
        """Get the plot-recipe format and what each data source may read.

        Parameters
        ----------
        project_id : str | None, optional
            The project ID. Defaults to the project_id set on the Ionworks client.

        Returns
        -------
        RecipeReference
            ``text`` documents the plan step kinds, transform rules and controls;
            ``sources`` lists the readable fields and accepted filters per source.
        """
        response_data = self.client.get(f"{self._prefix(project_id)}/reference")
        return RecipeReference(**response_data)

    def digest(self, project_id: str | None = None) -> ProjectDigest:
        """Summarise everything the project holds, for choosing what to plot.

        Parameters
        ----------
        project_id : str | None, optional
            The project ID. Defaults to the project_id set on the Ionworks client.

        Returns
        -------
        ProjectDigest
            Counts, names, measurement tags, JSON property keys and analysis
            columns per source, with the same facts as markdown in ``text``.
        """
        project_id = resolve_project_id(self.client, project_id)
        return ProjectDigest(**self.client.get(f"/projects/{project_id}/digest"))

    def study_digest(
        self,
        study_id: str,
        project_id: str | None = None,
        variables: bool = False,
    ) -> StudyDigest:
        """Summarise one simulation study's runs, for plotting them.

        Parameters
        ----------
        study_id : str
            The study whose simulations are summarised.
        project_id : str | None, optional
            The project ID. Defaults to the project_id set on the Ionworks client.
        variables : bool, optional
            Also list each model's variables that a series step can name beyond the
            stored columns; one not yet stored is computed the first time a plot
            reads it. Slower, because the first listing builds each model. Defaults
            to False.

        Returns
        -------
        StudyDigest
            Run counts by status, the models and protocols used, the protocol inputs
            and design parameters the runs vary, metric keys and stored columns, with
            the same facts as markdown in ``text``.
        """
        project_id = resolve_project_id(self.client, project_id)
        endpoint = _build_endpoint(
            f"/projects/{project_id}/studies/{study_id}/digest",
            {"variables": "true" if variables else None},
        )
        return StudyDigest(**self.client.get(endpoint))

    def describe(
        self,
        source: str,
        ids: list[str],
        project_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Summarise stored sources without loading their data.

        Parameters
        ----------
        source : str
            ``"measurements"`` (step types, discharge steps with rates and
            capacities, cycle counts, first/last capacity), ``"analyses"`` or
            ``"materialProperties"`` (column lists).
        ids : list[str]
            The records to describe (1-50).
        project_id : str | None, optional
            The project ID. Defaults to the project_id set on the Ionworks client.

        Returns
        -------
        list[dict[str, Any]]
            One item per id. An id that cannot be read has ``ok=False`` and an
            ``error`` rather than failing the batch.
        """
        body = {"source": source, "ids": list(ids)}
        response_data = self.client.post(
            f"{self._prefix(project_id)}/describe", body, read_only=True
        )
        return list(response_data.get("items", []))

    def ideas(
        self, dashboard_id: str, project_id: str | None = None
    ) -> list[dict[str, str]]:
        """Suggest starter plots this project's data can answer.

        Parameters
        ----------
        dashboard_id : str
            The dashboard the suggestions are for.
        project_id : str | None, optional
            The project ID. Defaults to the project_id set on the Ionworks client.

        Returns
        -------
        list[dict[str, str]]
            ``{"title", "prompt"}`` pairs; empty when the project holds no data.
        """
        endpoint = f"{self._prefix(project_id)}/{dashboard_id}/ideas"
        return list(self.client.post(endpoint, {}).get("ideas", []))
