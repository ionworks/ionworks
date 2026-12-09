"""Pipeline template client for project-scoped, slot-filled pipelines.

A pipeline template is an ``iws.Pipeline`` whose ``S.*`` markers are the values a
user fills in to run it (see ``ionworks.pipeline.templates``). Templates are authored
with the SDK and submitted to a project, then filled and run from the Studio UI or with
:meth:`PipelineTemplateClient.instantiate`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._project_id import resolve_project_id
from .errors import IonworksError
from .models import (
    PaginatedList,
    _build_endpoint,
    _extract_existing_id,
    _parse_list_response,
)
from .pipeline import PipelineSubmissionResponse

if TYPE_CHECKING:
    from .. import pipeline as iws


class PipelineTemplate:
    """A stored pipeline template, its slots and pipeline config."""

    id: str

    def __init__(self, **data: Any) -> None:
        """Set every field from the API response as an attribute."""
        self.__dict__.update(data)


def _coerce_template_to_dict(
    pipeline: iws.Pipeline | dict[str, Any],
    name: str | None,
    description: str | None,
) -> dict[str, Any]:
    """Return the template's ``name``/``description``/``slots``/``pipeline``.

    Accepts an ``iws.Pipeline`` holding ``S.*`` markers, or an already-serialised
    template dict. ``name`` and ``description`` override the pipeline's own.
    """
    from .. import pipeline as iws

    if isinstance(pipeline, iws.Pipeline):
        return iws.template_config(pipeline, name, description)
    body = dict(pipeline)
    if name is not None:
        body["name"] = name
    if description is not None:
        body["description"] = description
    return body


class PipelineTemplateClient:
    """Client for creating and managing project-scoped pipeline templates."""

    _BASE = "/pipeline_templates"

    def __init__(self, client: Any) -> None:
        """Initialize the PipelineTemplateClient.

        Parameters
        ----------
        client : Any
            The HTTP client instance for making API requests.
        """
        self.client = client

    def create(
        self,
        pipeline: iws.Pipeline | dict[str, Any],
        *,
        project_id: str | None = None,
        name: str | None = None,
        description: str | None = None,
        replace: bool = False,
    ) -> PipelineTemplate:
        """Store a pipeline template in a project.

        Parameters
        ----------
        pipeline : ionworks.pipeline.Pipeline or dict[str, Any]
            An ``iws.Pipeline`` with at least one ``S.*`` marker, or a template dict
            from ``iws.template_config`` (``name``, ``description``, ``slots``,
            ``pipeline``). A pipeline without markers is refused: run it with
            ``client.pipeline.create`` instead.
        project_id : str | None, optional
            Project to create the template in. Defaults to the project_id set
            on the Ionworks client.
        name : str | None, optional
            Template name. Defaults to the pipeline's ``name``, which one of the two
            must set.
        description : str | None, optional
            Template description. Defaults to the pipeline's ``description``.
        replace : bool, optional
            If True, a 409 name clash is resolved by ``PATCH``-ing the
            existing template (from the error's ``existing_id``) with the new
            body instead of raising. Makes a showcase script safely
            re-runnable. Defaults to False.

        Returns
        -------
        PipelineTemplate
            The created (or, with ``replace=True``, updated) template.
        """
        project_id = resolve_project_id(self.client, project_id)
        body = {
            "project_id": project_id,
            **_coerce_template_to_dict(pipeline, name, description),
        }
        try:
            response_data = self.client.post(self._BASE, body)
            return PipelineTemplate(**response_data)
        except IonworksError as e:
            if replace and (e.error_code == "CONFLICT" or e.status_code == 409):
                existing_id = _extract_existing_id(e)
                if not existing_id:
                    raise
                body.pop("project_id", None)
                return self.update(existing_id, **body)
            raise

    def list(
        self,
        project_id: str | None = None,
        limit: int | None = None,
        offset: int | None = None,
    ) -> PaginatedList[PipelineTemplate]:
        """List a project's pipeline templates, newest first.

        Parameters
        ----------
        project_id : str | None, optional
            Project to list templates for. Defaults to the project_id set on
            the Ionworks client.
        limit : int | None, optional
            Maximum number of templates to return per page.
        offset : int | None, optional
            Number of templates to skip for pagination.

        Returns
        -------
        PaginatedList[PipelineTemplate]
            A paginated list of pipeline templates. Each item omits
            ``pipeline`` — use :meth:`get` for the full config.
        """
        project_id = resolve_project_id(self.client, project_id)
        endpoint = _build_endpoint(
            self._BASE, {"project_id": project_id, "limit": limit, "offset": offset}
        )
        response_data = self.client.get(endpoint)
        return _parse_list_response(response_data, PipelineTemplate)

    def get(self, template_id: str) -> PipelineTemplate:
        """Get one pipeline template, including its full pipeline config.

        Parameters
        ----------
        template_id : str
            The ID of the template to retrieve.

        Returns
        -------
        PipelineTemplate
            The requested template.
        """
        return PipelineTemplate(**self.client.get(f"{self._BASE}/{template_id}"))

    def update(self, template_id: str, **fields: Any) -> PipelineTemplate:
        """Partially update a pipeline template.

        Parameters
        ----------
        template_id : str
            The ID of the template to update.
        **fields : Any
            Any of ``name``, ``description``, ``slots``, ``pipeline``. Omitted
            fields are left unchanged.

        Returns
        -------
        PipelineTemplate
            The updated template.
        """
        response_data = self.client.patch(f"{self._BASE}/{template_id}", fields)
        return PipelineTemplate(**response_data)

    def delete(self, template_id: str) -> None:
        """Delete a pipeline template.

        Pipelines already instantiated from it are kept.

        Parameters
        ----------
        template_id : str
            The ID of the template to delete.
        """
        self.client.delete(f"{self._BASE}/{template_id}")

    def preview(self, template_id: str, fills: dict[str, Any]) -> dict[str, Any]:
        """Render the pipeline elements a set of fills produces, without running them.

        Parameters
        ----------
        template_id : str
            The ID of the template to fill.
        fills : dict[str, Any]
            Slot key -> value, keyed as in the template's ``slots``. A scalar takes a
            number (omit it to use its default); a measurement takes
            ``{"measurement_id", "first_step"?, "last_step"?}``, a list of them for a
            ``multiple`` one, each also holding its ``item_slots`` values; a model
            takes ``{"model_id"}`` or ``{"parameterized_model_id"}``; a pipeline
            ``{"pipeline_id"}``; and a cell spec ``{"cell_spec_id"}``.

        Returns
        -------
        dict[str, Any]
            ``{"elements": ...}``, the pipeline elements the fills render to.

        Raises
        ------
        IonworksError
            A 400 if a fill is missing or invalid; ``data["detail"]["slot"]`` names
            the slot.
        """
        return self.client.post(f"{self._BASE}/{template_id}/preview", {"fills": fills})

    def instantiate(
        self,
        template_id: str,
        fills: dict[str, Any],
        *,
        name: str | None = None,
    ) -> PipelineSubmissionResponse:
        """Fill a template and start the pipeline it renders, in the template's project.

        Parameters
        ----------
        template_id : str
            The ID of the template to run.
        fills : dict[str, Any]
            Slot key -> value, as for :meth:`preview`.
        name : str | None, optional
            The pipeline's name. Defaults to the template's.

        Returns
        -------
        PipelineSubmissionResponse
            The started pipeline; wait on it with
            ``client.pipeline.wait_for_completion``.

        Raises
        ------
        IonworksError
            A 400 if a fill is missing or invalid; ``data["detail"]["slot"]`` names
            the slot.
        """
        body: dict[str, Any] = {"fills": fills}
        if name is not None:
            body["name"] = name
        response_data = self.client.post(
            f"{self._BASE}/{template_id}/instantiate", body
        )
        return PipelineSubmissionResponse(**response_data)
