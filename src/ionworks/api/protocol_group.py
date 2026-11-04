"""Manage project-scoped families of related protocols."""

from __future__ import annotations

from typing import Any

from ._project_id import resolve_project_id
from ._unset import UNSET, Unset
from .models import (
    PaginatedList,
    ProtocolGroup,
    _build_endpoint,
    _build_filter_params,
    _parse_list_response,
)


class ProtocolGroupClient:
    """Manage groups; assign members with ``client.protocol.create/update``.

    Groups belong to one project and have unique names within that project.
    They organize protocols without changing their immutable bodies or ids.
    """

    _BASE = "/protocol_groups"

    def __init__(self, client: Any) -> None:
        self.client = client

    def list(
        self,
        project_id: str | None = None,
        limit: int | None = None,
        offset: int | None = None,
        *,
        name: str | None = None,
        created_by_email: str | None = None,
        created_after: str | None = None,
        created_before: str | None = None,
        updated_after: str | None = None,
        updated_before: str | None = None,
        order_by: str | None = None,
        order: str | None = None,
    ) -> PaginatedList[ProtocolGroup]:
        """List groups with member counts, pagination, and server-side filters.

        ``project_id`` defaults to the client's project. ``name`` and
        ``created_by_email`` are case-insensitive substring filters. Date bounds
        are ISO datetimes; order by name, created_at, or updated_at.
        """
        params = {
            "project_id": resolve_project_id(self.client, project_id),
            "limit": limit,
            "offset": offset,
            **_build_filter_params(
                name=name,
                created_by_email=created_by_email,
                created_after=created_after,
                created_before=created_before,
                updated_after=updated_after,
                updated_before=updated_before,
                order_by=order_by,
                order=order,
            ),
        }
        return _parse_list_response(
            self.client.get(_build_endpoint(self._BASE, params)), ProtocolGroup
        )

    def get(self, group_id: str) -> ProtocolGroup:
        """Fetch a group by id."""
        return ProtocolGroup(**self.client.get(f"{self._BASE}/{group_id}"))

    def create(
        self,
        name: str,
        project_id: str | None = None,
        *,
        description: str | None = None,
    ) -> ProtocolGroup:
        """Create a group; an existing name in this project raises a conflict.

        Search existing groups before creating a family for debugging variants.
        ``project_id`` defaults to the client's project.
        """
        body = {
            "name": name,
            "project_id": resolve_project_id(self.client, project_id),
        }
        if description is not None:
            body["description"] = description
        return ProtocolGroup(**self.client.post(self._BASE, body))

    def update(
        self,
        group_id: str,
        *,
        name: str | None = None,
        description: str | None | Unset = UNSET,
    ) -> ProtocolGroup:
        """Rename or describe a group without changing membership.

        Omit description to preserve it; pass ``None`` to clear it.
        """
        body: dict[str, Any] = {}
        if name is not None:
            body["name"] = name
        if description is not UNSET:
            body["description"] = description
        return ProtocolGroup(**self.client.patch(f"{self._BASE}/{group_id}", body))

    def delete(self, group_id: str) -> None:
        """Delete the group, ungrouping its protocols without deleting them."""
        self.client.delete(f"{self._BASE}/{group_id}")
