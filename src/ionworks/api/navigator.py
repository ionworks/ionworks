"""Cached navigator over the cell spec → instance → measurement hierarchy.

:class:`Navigator` fetches each entity at most once per instance and lists by name,
so scripts that iterate the hierarchy are deterministic. It is an optional layer on
:class:`Client`; the ``cell_spec``, ``cell_instance`` and ``cell_measurement``
sub-clients remain the primary API.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from ._project_id import resolve_project_id
from .models import collect_all_pages

if TYPE_CHECKING:
    from .client import Client
    from .models import CellInstance, CellMeasurement, CellSpecification
    from .validators import DataFrame


class Navigator:
    """Cached navigator over the cell-spec hierarchy on the Ionworks platform.

    Every list and fetch is memoised, and listings are sorted by ``name``.
    Uploaded data never changes, so a cache goes stale only when a new sibling
    appears: :meth:`clear` drops everything, :meth:`invalidate` one subtree.

    Parameters
    ----------
    client : Client, optional
        An existing client. If omitted, a default :class:`Client` is
        constructed (which reads ``IONWORKS_API_KEY`` from the environment).
    page_size : int, optional
        Number of items per page when paginating ``cell_instance.list`` and
        ``cell_measurement.list``. Defaults to 200.
    project_id : str, optional
        Project whose specs the navigator walks. Defaults to the project
        configured on the client (``IONWORKS_PROJECT_ID`` or the ``project_id``
        constructor argument). Spec names are unique per project, not per
        organization, so the name-keyed methods (:meth:`specs`, :meth:`spec`,
        :meth:`instances`) require one and raise :class:`ValueError` if neither
        this argument nor a client default is set. Navigating by id
        (:meth:`measurements`, :meth:`steps`, :meth:`time_series`) needs no
        project, so a navigator without one is still usable for those.

    Examples
    --------
    >>> import ionworks as iw
    >>> nav = iw.api.Navigator(iw.api.Client())
    >>> for spec_name in nav.specs():
    ...     for inst in nav.instances(spec_name):
    ...         for m in nav.measurements(inst.id):
    ...             ts = nav.time_series(m.id)
    """

    def __init__(
        self,
        client: Client | None = None,
        page_size: int = 200,
        *,
        project_id: str | None = None,
    ) -> None:
        if client is None:
            from .client import Client

            client = Client()
        self.client = client
        self.page_size = page_size
        # Resolved leniently here and required only by the name-keyed methods
        # (see _require_project_id). The ID-keyed walk — measurements(),
        # steps(), time_series() — never consults a project, so a client
        # without one must still be able to build a navigator and use them.
        self.project_id = resolve_project_id(client, project_id, required=False)
        self._specs: dict[str, CellSpecification] | None = None
        self._instances: dict[str, list[CellInstance]] = {}
        self._measurements: dict[str, list[CellMeasurement]] = {}
        self._steps: dict[str, DataFrame] = {}
        self._time_series: dict[str, DataFrame] = {}
        self._instance_spec: dict[str, str] = {}
        self._measurement_instance: dict[str, str] = {}

    def specs(self) -> dict[str, CellSpecification]:
        """Return the navigator's project's cell specifications, keyed by name.

        Scoped to :attr:`project_id`, which is what makes keying by name
        lossless: names are unique within a project but not across the
        organization, so an org-wide listing would let a sibling project's
        spec overwrite this project's entry.

        Returns
        -------
        dict[str, CellSpecification]
            Mapping of ``spec.name -> CellSpecification``. Cached after the
            first call.
        """
        if self._specs is None:
            self._specs = {
                s.name: s
                for s in self.client.cell_spec.list(
                    project_id=self._require_project_id()
                )
            }
        return self._specs

    def _require_project_id(self) -> str:
        """Return the navigator's project, raising if it has none.

        Called by the name-keyed methods only. Names are unique per project,
        so keying specs by name across an organization would let a sibling
        project's spec overwrite this one's.
        """
        if not self.project_id:
            raise ValueError(
                "project_id is required to look up specs by name. Pass it to "
                "Navigator(project_id=...), set it on the Ionworks client, or "
                "set the IONWORKS_PROJECT_ID environment variable. Navigating "
                "by id (measurements, steps, time_series) needs no project."
            )
        return self.project_id

    def spec(self, name: str) -> CellSpecification:
        """Return the cell specification with the given name.

        Parameters
        ----------
        name : str
            Exact spec name.

        Returns
        -------
        CellSpecification
            The matching spec.

        Raises
        ------
        KeyError
            If no spec with the given name exists in the navigator's project.
            The message lists the available spec names to make typos easy to
            spot.
        """
        specs = self.specs()
        if name not in specs:
            raise KeyError(
                f"No cell specification named {name!r} in project "
                f"{self.project_id!r}. Available: {sorted(specs)}"
            )
        return specs[name]

    def instances(self, spec_name: str) -> list[CellInstance]:
        """Return all cell instances for a spec, sorted by name.

        Parameters
        ----------
        spec_name : str
            Exact spec name.

        Returns
        -------
        list[CellInstance]
            All instances belonging to the spec, paginated under the hood and
            cached for subsequent calls.
        """
        if spec_name not in self._instances:
            spec = self.spec(spec_name)
            items = self._collect_all_pages(
                lambda limit, offset: self.client.cell_instance.list(
                    spec.id, limit=limit, offset=offset
                )
            )
            sorted_items = sorted(items, key=lambda i: i.name)
            self._instances[spec_name] = sorted_items
            for inst in sorted_items:
                self._instance_spec[inst.id] = spec_name
        return self._instances[spec_name]

    def measurements(self, instance_id: str) -> list[CellMeasurement]:
        """Return all measurements for a cell instance, sorted by name.

        Parameters
        ----------
        instance_id : str
            Cell-instance ID.

        Returns
        -------
        list[CellMeasurement]
            All measurements belonging to the instance, paginated under the
            hood and cached for subsequent calls.
        """
        if instance_id not in self._measurements:
            items = self._collect_all_pages(
                lambda limit, offset: self.client.cell_measurement.list(
                    instance_id, limit=limit, offset=offset
                )
            )
            sorted_items = sorted(items, key=lambda m: m.name)
            self._measurements[instance_id] = sorted_items
            for m in sorted_items:
                self._measurement_instance[m.id] = instance_id
        return self._measurements[instance_id]

    def _collect_all_pages(self, fetch_page: Callable[[int, int], Any]) -> list[Any]:
        """Page through a paginated SDK endpoint and return every item."""
        return collect_all_pages(fetch_page, self.page_size)

    def steps(self, measurement_id: str) -> DataFrame | None:
        """Return the step summary DataFrame for a measurement (cached).

        Parameters
        ----------
        measurement_id : str
            Cell-measurement ID.

        Returns
        -------
        DataFrame | None
            Step summary in the currently configured DataFrame backend
            (pandas or polars; see :func:`set_dataframe_backend`), or None for a
            measurement with no time axis, such as an OCP curve.
        """
        if measurement_id not in self._steps:
            self._steps[measurement_id] = self.client.cell_measurement.steps(
                measurement_id
            )
        steps = self._steps[measurement_id]
        return None if steps is None else steps.copy()

    def time_series(self, measurement_id: str) -> DataFrame:
        """Return the time-series DataFrame for a measurement (cached).

        Parameters
        ----------
        measurement_id : str
            Cell-measurement ID.

        Returns
        -------
        DataFrame
            Time-series data in the currently configured DataFrame backend
            (pandas or polars; see :func:`set_dataframe_backend`).
        """
        if measurement_id not in self._time_series:
            self._time_series[measurement_id] = (
                self.client.cell_measurement.time_series(measurement_id)
            )
        return self._time_series[measurement_id].copy()

    def clear(self) -> None:
        """Drop the entire cache.

        Battery data is immutable once uploaded, so the only staleness mode is
        "new sibling appeared on the platform." Call this from a long-running
        notebook to force a fresh fetch on the next access without
        re-instantiating the navigator.
        """
        self._specs = None
        self._instances.clear()
        self._measurements.clear()
        self._steps.clear()
        self._time_series.clear()
        self._instance_spec.clear()
        self._measurement_instance.clear()

    def invalidate(
        self,
        *,
        spec_name: str | None = None,
        instance_id: str | None = None,
        measurement_id: str | None = None,
    ) -> None:
        """Invalidate cached entries for a specific spec, instance, or measurement.

        Invalidation cascades downward: dropping a spec also drops its
        instances and their measurements; dropping an instance also drops its
        measurements. Calling with no arguments is equivalent to
        :meth:`clear`.

        Parameters
        ----------
        spec_name : str, optional
            Drop the cached spec listing and the instances + measurements
            belonging to this spec. The next :meth:`specs` / :meth:`spec` call
            will refetch.
        instance_id : str, optional
            Drop the cached instance listing for its parent spec and the
            measurements belonging to this instance.
        measurement_id : str, optional
            Drop the cached steps and time series for this measurement, plus
            the parent instance's measurement listing so a newly uploaded
            sibling shows up on the next call.
        """
        if spec_name is None and instance_id is None and measurement_id is None:
            self.clear()
            return

        if spec_name is not None:
            self._specs = None
            for inst in self._instances.pop(spec_name, []):
                self._invalidate_instance_downstream(inst.id)

        if instance_id is not None:
            parent_spec = self._instance_spec.get(instance_id)
            if parent_spec is not None:
                self._instances.pop(parent_spec, None)
            self._invalidate_instance_downstream(instance_id)

        if measurement_id is not None:
            self._steps.pop(measurement_id, None)
            self._time_series.pop(measurement_id, None)
            parent_inst = self._measurement_instance.pop(measurement_id, None)
            if parent_inst is not None:
                self._measurements.pop(parent_inst, None)

    def _invalidate_instance_downstream(self, instance_id: str) -> None:
        for m in self._measurements.pop(instance_id, []):
            self._steps.pop(m.id, None)
            self._time_series.pop(m.id, None)
            self._measurement_instance.pop(m.id, None)
        self._instance_spec.pop(instance_id, None)
