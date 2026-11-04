"""
SimplePipeline client for fire-and-forget single-datafit pipeline runs.

This module provides the :class:`SimplePipelineClient` for creating and managing
SimplePipelines — a lightweight pipeline endpoint restricted to at most one
datafit or validation element. Unlike the full pipeline API, configs are
submitted as a single payload and executed end-to-end as one job.

.. deprecated::
    SimplePipeline is deprecated and will be removed in a future release. Use
    ``client.pipeline`` with an ``iw.pipeline.Pipeline`` instead: it runs the same
    elements, has methods of the same names, and its runs appear in the web app.
    Results are read differently; see
    https://docs.ionworks.com/build/parameterize/api#migrating-to-pipeline.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any
import warnings

from pydantic import BaseModel, PrivateAttr, ValidationError

from ._project_id import resolve_project_id
from .errors import IonworksError
from .models import PaginatedList, _build_endpoint, _parse_list_response
from .validators import run_validators_outbound

if TYPE_CHECKING:
    from ..pipeline import BaseResults, SimplePipeline


#: Where every deprecation warning in this module sends the caller.
MIGRATION_GUIDE_URL = (
    "https://docs.ionworks.com/build/parameterize/api#migrating-to-pipeline"
)


def _warn_deprecated(method: str) -> None:
    """Warn that ``client.simple_pipeline.<method>`` is deprecated.

    ``stacklevel=3`` attributes the warning to the caller of the public method,
    so it is shown for user scripts and notebooks under the default filters.
    """
    warnings.warn(
        f"client.simple_pipeline.{method}() is deprecated and will be removed in "
        f"a future release. Use client.pipeline.{method}() instead, passing an "
        "iw.pipeline.Pipeline rather than an iw.pipeline.SimplePipeline; its runs "
        "appear in the Ionworks web app. Results are read differently and a few arguments are "
        f"keyword-only, so see the migration guide: {MIGRATION_GUIDE_URL}",
        DeprecationWarning,
        stacklevel=3,
    )


def _coerce_simple_pipeline_to_dict(
    config: SimplePipeline | dict[str, Any],
) -> dict[str, Any]:
    """Return a serialised config dict, accepting a pipeline schema object or a dict.

    An ``iw.pipeline.Pipeline`` / ``iw.pipeline.SimplePipeline`` instance is serialised
    via ``to_config()`` (so it matches ``PipelineClient.create``, which already
    accepts schema instances); a dict is returned unchanged, its shape validated
    server-side against the endpoint's own SimplePipeline constraint.

    ``ionworks.pipeline`` is imported lazily so importing ``ionworks.api`` doesn't
    drag in pybamm.
    """
    if isinstance(config, dict):
        return config
    from .. import pipeline as iws

    if isinstance(config, iws.Pipeline):
        return config.to_config()
    raise TypeError(
        "SimplePipelineClient.create expects an ionworks.pipeline.SimplePipeline "
        f"or a dict, got {type(config).__name__}"
    )


class SimplePipelineSubmissionResponse(BaseModel):
    """Response from creating, getting, listing, or cancelling a SimplePipeline."""

    id: str
    project_id: str
    organization_id: str
    status: str
    created_at: str
    updated_at: str
    user_id: str | None = None
    name: str | None = None
    description: str | None = None
    created_by_email: str | None = None
    job_id: str | None = None
    error: str | None = None
    error_code: str | None = None
    config_path: str | None = None
    #: Server-derived, so the client never hard-codes the status taxonomy.
    is_terminal: bool
    is_failed: bool
    result: dict[str, Any] | None = None

    #: HTTP client backing result_object's lazy fetchers; None when unset.
    _client: Any = PrivateAttr(default=None)

    def __init__(self, **data: Any) -> None:
        """Build the response, accepting the HTTP client as a keyword argument.

        Pydantic silently drops underscore-prefixed keyword arguments, so
        ``client`` is popped here and assigned to ``_client``. Passing it at
        construction keeps a response from ever existing without it — the lazy
        fetchers no-op on a missing client, which would otherwise surface much
        later as an empty overlay.

        Parameters
        ----------
        ``**data``
            The backend's response fields, plus an optional ``client``.
        """
        client = data.pop("client", None)
        super().__init__(**data)
        self._client = client

    @property
    def result_object(self) -> BaseResults:
        """The typed ``ionworks.pipeline`` result decoded from :attr:`result`.

        A SimplePipeline runs a single data-fit or validation element, so its
        flat ``result`` dict is decoded directly, with the overlay/trace/posterior
        fetchers bound to this pipeline's ``job_id``.

        Returns
        -------
        ionworks.pipeline.BaseResults
            The typed result object. A ``BaseResults`` when ``result`` is not
            yet available (e.g. the pipeline has not completed).
        """
        from .pipeline import _coerce_element_result

        result = _coerce_element_result(
            self.name or "result", self.result, self._client, self.job_id
        )
        result.explain_no_plots(
            f"SimplePipeline {self.id} stored no model-vs-data plot data, so "
            "there is nothing to draw. A SimplePipeline data fit stores an "
            "overlay only when the pipeline includes a Validation element — add "
            "one, or run the same elements as a full Pipeline, whose data fit "
            "validates its best-fit parameters and stores the overlay itself."
        )
        return result


class SimplePipelineClient:
    """Client for creating and managing SimplePipeline runs.

    .. deprecated::
        Every method emits a :class:`DeprecationWarning`, and the client will be
        removed in a future release. Use ``client.pipeline``, which has methods
        of the same names. The migration guide lists what differs:
        https://docs.ionworks.com/build/parameterize/api#migrating-to-pipeline

    SimplePipeline is headless: a run is not shown in the web app and no
    model is saved from it. Fitted parameters are returned to the caller
    through :meth:`get` / :meth:`wait_for_completion`.
    """

    def __init__(self, client: Any) -> None:
        """Initialize the SimplePipeline client.

        Parameters
        ----------
        client : Any
            The HTTP client to use for API requests.
        """
        self.client = client

    def _build_response(
        self, response_data: dict[str, Any]
    ) -> SimplePipelineSubmissionResponse:
        """Build a response with the client attached so result_object's lazy
        fetchers can reach the API."""
        return SimplePipelineSubmissionResponse(**response_data, client=self.client)

    def create(
        self,
        config: SimplePipeline | dict[str, Any],
        project_id: str | None = None,
        name: str | None = None,
        description: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> SimplePipelineSubmissionResponse:
        """Create and submit a SimplePipeline for execution.

        .. deprecated::
            Use ``client.pipeline.create()`` instead.

        Parameters
        ----------
        config : iw.pipeline.SimplePipeline | dict[str, Any]
            An ``ionworks.pipeline.SimplePipeline`` instance, or a raw config dict
            with an ``elements`` dict. May contain at most one ``data_fit`` or
            ``validation`` element.
        project_id : str | None, optional
            Project ID to associate the pipeline with. Falls back to the project_id
            on the Ionworks client (resolved from ``IONWORKS_PROJECT_ID``).
        name : str | None, optional
            Optional human-readable name for the pipeline.
        description : str | None, optional
            Optional human-readable description for the pipeline.
        options : dict[str, Any], optional
            Submission options (e.g. ``{"live_progress_updates": True}``).
            Falls back to ``config["options"]`` (dict form).

        Returns
        -------
        SimplePipelineSubmissionResponse
            The created SimplePipeline record (status starts as ``pending``).

        Raises
        ------
        ValueError
            If ``project_id`` is not provided and not set on the client.
        """
        _warn_deprecated("create")
        config_copy = dict(_coerce_simple_pipeline_to_dict(config))
        project_id = (
            project_id
            if project_id is not None
            else config_copy.pop("project_id", None)
        )
        options = options if options is not None else config_copy.pop("options", None)
        name = name if name is not None else config_copy.pop("name", None)
        description = (
            description
            if description is not None
            else config_copy.pop("description", None)
        )

        resolved_project_id = resolve_project_id(self.client, project_id)
        serialized_config = run_validators_outbound(config_copy)

        payload: dict[str, Any] = {
            "project_id": resolved_project_id,
            "config": serialized_config,
        }
        if name is not None:
            payload["name"] = name
        if description is not None:
            payload["description"] = description
        if options is not None:
            payload["options"] = options

        response_data = self.client.post("/simple_pipelines", payload)
        try:
            return self._build_response(response_data)
        except ValidationError as e:
            raise ValueError(f"Invalid response from /simple_pipelines: {e}") from e

    def update(
        self,
        simple_pipeline_id: str,
        name: str | None = None,
        description: str | None = None,
    ) -> SimplePipelineSubmissionResponse:
        """Partially update a SimplePipeline's name and/or description.

        .. deprecated::
            Use ``client.pipeline.update()`` instead.

        Parameters
        ----------
        simple_pipeline_id : str
            The SimplePipeline ID to update.
        name : str | None, optional
            New name. Omit (or pass ``None``) to leave unchanged.
        description : str | None, optional
            New description. Omit (or pass ``None``) to leave unchanged.

        Returns
        -------
        SimplePipelineSubmissionResponse
            The updated record.

        Raises
        ------
        ValueError
            If neither ``name`` nor ``description`` is provided.
        """
        _warn_deprecated("update")
        payload: dict[str, Any] = {}
        if name is not None:
            payload["name"] = name
        if description is not None:
            payload["description"] = description
        if not payload:
            raise ValueError(
                "At least one of 'name' or 'description' must be provided."
            )

        response_data = self.client.patch(
            f"/simple_pipelines/{simple_pipeline_id}", payload
        )
        return self._build_response(response_data)

    def get(self, simple_pipeline_id: str) -> SimplePipelineSubmissionResponse:
        """Fetch a SimplePipeline by ID.

        .. deprecated::
            Use ``client.pipeline.get()`` instead.

        Parameters
        ----------
        simple_pipeline_id : str
            The SimplePipeline ID returned by :meth:`create`.

        Returns
        -------
        SimplePipelineSubmissionResponse
            The current record, including ``status`` and (if completed) ``result``.
        """
        _warn_deprecated("get")
        return self._get(simple_pipeline_id)

    def _get(self, simple_pipeline_id: str) -> SimplePipelineSubmissionResponse:
        """Fetch a SimplePipeline without warning, for internal polling."""
        response_data = self.client.get(f"/simple_pipelines/{simple_pipeline_id}")
        return self._build_response(response_data)

    def list(
        self,
        project_id: str | None = None,
        limit: int = 10,
        offset: int = 0,
        name: str | None = None,
        description: str | None = None,
        status: str | None = None,
        created_by_email: str | None = None,
        created_at: str | None = None,
        updated_at: str | None = None,
        created_at_gt: str | None = None,
        created_at_lt: str | None = None,
        updated_at_gt: str | None = None,
        updated_at_lt: str | None = None,
        order_by: str = "created_at",
        order: str = "desc",
    ) -> PaginatedList[SimplePipelineSubmissionResponse]:
        """List SimplePipelines for a project.

        .. deprecated::
            Use ``client.pipeline.list()`` instead.

        Parameters
        ----------
        project_id : str | None, optional
            Project ID to filter by. Falls back to the project_id on the
            Ionworks client (resolved from ``IONWORKS_PROJECT_ID``).
        limit : int, optional
            Maximum items per page. Defaults to 10. Server-enforced max is 100.
        offset : int, optional
            Number of items to skip for pagination. Defaults to 0.
        name, description, status, created_by_email : str | None, optional
            Optional filters. Pass values directly for exact match or use
            Supabase operator syntax (e.g. ``"ilike.%foo%"``,
            ``"in.(completed,failed)"``).
        created_at, updated_at : str | None, optional
            Optional Supabase-operator filter on the timestamp field
            (e.g. ``"gte.2025-01-01"``).
        created_at_gt, created_at_lt, updated_at_gt, updated_at_lt :
            str | None, optional
            Inclusive lower / upper bounds for between-style date queries.
        order_by : str, optional
            Sort column. One of ``id``, ``name``, ``description``, ``status``,
            ``created_at``, ``updated_at``, ``created_by_email``. Defaults to
            ``"created_at"``.
        order : str, optional
            Sort direction (``"asc"`` or ``"desc"``). Defaults to ``"desc"``.

        Returns
        -------
        PaginatedList[SimplePipelineSubmissionResponse]
            A list-like page of SimplePipeline records, with ``.count`` and
            ``.total`` for pagination.

        Raises
        ------
        ValueError
            If ``project_id`` is not provided and not set on the client.
        """
        _warn_deprecated("list")
        resolved_project_id = resolve_project_id(self.client, project_id)

        endpoint = _build_endpoint(
            "/simple_pipelines",
            {
                "project_id": resolved_project_id,
                "limit": limit,
                "offset": offset,
                "order_by": order_by,
                "order": order,
                "name": name,
                "description": description,
                "status": status,
                "created_by_email": created_by_email,
                "created_at": created_at,
                "updated_at": updated_at,
                "created_at_gt": created_at_gt,
                "created_at_lt": created_at_lt,
                "updated_at_gt": updated_at_gt,
                "updated_at_lt": updated_at_lt,
            },
        )
        response_data = self.client.get(endpoint)
        page = _parse_list_response(response_data, SimplePipelineSubmissionResponse)
        # Listed items are pydantic-parsed, not built here, so wire the client on
        # afterwards or a completed run's result_object can't fetch its overlay.
        for item in page.items:
            item._client = self.client
        return page

    def cancel(self, simple_pipeline_id: str) -> SimplePipelineSubmissionResponse:
        """Cancel a running SimplePipeline.

        .. deprecated::
            Use ``client.pipeline.cancel()`` instead.

        Parameters
        ----------
        simple_pipeline_id : str
            The SimplePipeline ID to cancel.

        Returns
        -------
        SimplePipelineSubmissionResponse
            The updated record (status will be ``canceled`` if cancellation
            took effect; otherwise the current state is returned).
        """
        _warn_deprecated("cancel")
        response_data = self.client.post(
            f"/simple_pipelines/{simple_pipeline_id}/cancel", {}
        )
        return self._build_response(response_data)

    def delete(self, simple_pipeline_id: str) -> None:
        """Delete a SimplePipeline and its associated job.

        .. deprecated::
            Use ``client.pipeline.delete()`` instead.

        Parameters
        ----------
        simple_pipeline_id : str
            The SimplePipeline ID to delete.
        """
        _warn_deprecated("delete")
        self.client.delete(f"/simple_pipelines/{simple_pipeline_id}")

    def wait_for_completion(
        self,
        simple_pipeline_id: str,
        timeout: int = 600,
        poll_interval: int = 2,
        verbose: bool = True,
        raise_on_failure: bool = True,
    ) -> SimplePipelineSubmissionResponse:
        """Poll a SimplePipeline until it reaches a terminal state or times out.

        .. deprecated::
            Use ``client.pipeline.wait_for_completion()`` instead.

        Parameters
        ----------
        simple_pipeline_id : str
            The SimplePipeline ID to wait for.
        timeout : int, optional
            Maximum time to wait in seconds. Defaults to 600.
        poll_interval : int, optional
            Time between polls in seconds. Defaults to 2.
        verbose : bool, optional
            Print status updates while polling. Defaults to True.
        raise_on_failure : bool, optional
            Raise :class:`IonworksError` when the pipeline ends in ``failed`` or
            ``canceled``. Defaults to True.

        Returns
        -------
        SimplePipelineSubmissionResponse
            The terminal record.

        Raises
        ------
        TimeoutError
            If the pipeline does not reach a terminal state within ``timeout``.
        IonworksError
            If the pipeline failed or was canceled and ``raise_on_failure``
            is True.
        """
        _warn_deprecated("wait_for_completion")
        deadline = time.time() + timeout
        pipeline = self._get(simple_pipeline_id)

        if verbose:
            print(f"Polling simple_pipeline {simple_pipeline_id} for completion...")

        while not pipeline.is_terminal:
            if time.time() >= deadline:
                raise TimeoutError(
                    f"SimplePipeline {simple_pipeline_id} did not complete within "
                    f"{timeout} seconds (status: {pipeline.status})"
                )
            time.sleep(poll_interval)
            pipeline = self._get(simple_pipeline_id)
            if verbose:
                elapsed = int(timeout - (deadline - time.time()))
                print(f"  Status: {pipeline.status} (elapsed: {elapsed}s)")

        if verbose:
            print(f"SimplePipeline finished with status: {pipeline.status}")
            if pipeline.error:
                print(f"  Error: {pipeline.error}")

        if pipeline.is_failed and raise_on_failure:
            error_msg = f"SimplePipeline {simple_pipeline_id} {pipeline.status}"
            if pipeline.error:
                error_msg += f": {pipeline.error}"
            raise IonworksError(error_msg)

        return pipeline
