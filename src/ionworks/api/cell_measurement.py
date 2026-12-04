"""Cell measurement client for managing battery cell test data.

This module provides the :class:`CellMeasurementClient` for uploading,
retrieving, and managing measurement data from battery cell testing. It
supports time series data (signed URL upload, redirect-based download),
file measurements (signed URL upload, redirect-based download), and
properties measurements (direct JSON).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
import io
import os
import time
from typing import Any

import polars as pl

from ._cycle_columns import with_missing_cycle_columns
from ._dataframe import parquet_to_dataframe, parquet_upload_body, to_polars
from ._uploads import upload_file
from .cache import _load_from_cache, _save_to_cache
from .errors import IonworksError, MeasurementProcessingError
from .models import (
    CellMeasurement,
    CellMeasurementBundleResponse,
    CellMeasurementDetail,
    InitiateUploadResponse,
    MeasurementTagUsage,
    MeasurementType,
    PaginatedList,
    RawData,
    StepsAndCycles,
    _build_endpoint,
    _build_filter_params,
    _parse_list_response,
)
from .validators import (
    DataFrame,
    MeasurementValidationError,
    df_to_dict_validator,
    dict_to_df_validator,
    get_dataframe_backend,
    validate_measurement_data,
    validate_time_monotonic,
)


def _convert_cached_df(value: pl.DataFrame | None) -> DataFrame | None:
    """Convert a polars DataFrame to the active DataFrame backend."""
    if value is None:
        return None
    if get_dataframe_backend() == "pandas":
        return value.to_pandas()
    return value


def _steps_frame(content: bytes) -> DataFrame | None:
    """A steps download as a frame; None for the empty 204 of a series with no time axis."""
    return parquet_to_dataframe(content) if content else None


def _as_id_list(measurement_ids: str | Iterable[str]) -> list[str]:
    """Normalise a single id string or an iterable of ids into a list."""
    if isinstance(measurement_ids, str):
        return [measurement_ids]
    return list(measurement_ids)


def _as_tag_list(tags: Iterable[str] | None) -> list[str] | None:
    """Turn a tag filter into a list, so a bare string is one tag, not letters."""
    if tags is None:
        return None
    if isinstance(tags, str):
        return [tags]
    return list(tags) or None


def _build_measurement_payload(
    name: str,
    notes: str | None = None,
    protocol: dict[str, Any] | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
    test_setup: dict[str, Any] | None = None,
    tags: Iterable[str] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Build a measurement metadata dict, omitting None-valued optional fields.

    Parameters
    ----------
    name : str
        Measurement name (required).
    notes : str | None, optional
        Optional notes.
    protocol : dict[str, Any] | None, optional
        Protocol information.
    start_time : str | None, optional
        ISO-formatted start time.
    end_time : str | None, optional
        ISO-formatted time an already-finished run ended, for an upload after
        the fact: the run is created complete. Leave it None for a run still
        going, and call :meth:`CellMeasurementClient.complete` when it ends.
    test_setup : dict[str, Any] | None, optional
        Test setup metadata.
    tags : Iterable[str] | None, optional
        Free-form labels for the measurement.
    **extra : Any
        Additional fields to include unconditionally.

    Returns
    -------
    dict[str, Any]
        Payload dict with only non-None values.
    """
    payload: dict[str, Any] = {"name": name, **extra}
    if notes is not None:
        payload["notes"] = notes
    if protocol is not None:
        payload["protocol"] = protocol
    if start_time is not None:
        payload["start_time"] = start_time
    if end_time is not None:
        payload["end_time"] = end_time
    if test_setup is not None:
        payload["test_setup"] = test_setup
    if tags is not None:
        payload["tags"] = _as_tag_list(tags) or []
    return payload


#: How long to wait for the server to derive an upload's steps before giving
#: up. Generous: the work is queued, so it covers both a busy queue and a large
#: file, and giving up only stops the waiting, never the processing.
PROCESSING_TIMEOUT_SECONDS = 600.0

#: Seconds between ``processing_status`` polls while waiting.
PROCESSING_POLL_SECONDS = 2.0

#: Worker threads used to upload a measurement's attachments in parallel.
ATTACHMENT_POOL_WORKERS = 4

#: Multipart connections per attachment upload. Parts in flight are
#: ATTACHMENT_POOL_WORKERS x this, and each must beat the storage edge's timeout.
ATTACHMENT_MAX_CONCURRENCY = 1


def _processing_failure_message(failures: dict[str, str], total: int) -> str:
    """Summarise the failures of a processing wait.

    Parameters
    ----------
    failures : dict[str, str]
        Reason keyed by failed measurement id.
    total : int
        How many measurements were waited on, failures included.

    Returns
    -------
    str
        For a single measurement, the server's reason verbatim — the id is
        added by the error's ``__str__``. For a batch, a summary counting the
        failures against the batch and listing each one.
    """
    if total == 1:
        return next(iter(failures.values()))
    listed = "\n".join(f"  {mid}: {reason}" for mid, reason in failures.items())
    return f"{len(failures)} of {total} uploads could not be processed:\n{listed}"


class CellMeasurementClient:
    """Client for managing cell measurement data."""

    #: Timeout for uploads as (connect, read) in seconds. Passed through to the
    #: shared transport, so overriding it takes effect on both paths; on the
    #: multipart path the read timeout applies per part, not per transfer.
    UPLOAD_TIMEOUT: tuple[float, float] = (10, 300)

    def __init__(self, client: Any) -> None:
        """Initialize the CellMeasurementClient.

        Parameters
        ----------
        client : Any
            The HTTP client instance for making API calls.
        """
        self.client = client

    def list(
        self,
        cell_instance_id: str,
        limit: int | None = None,
        offset: int | None = None,
        measurement_type: str | None = None,
        *,
        name: str | None = None,
        name_exact: str | None = None,
        created_by_email: str | None = None,
        started_after: str | None = None,
        started_before: str | None = None,
        created_after: str | None = None,
        created_before: str | None = None,
        updated_after: str | None = None,
        updated_before: str | None = None,
        tags_all: Iterable[str] | None = None,
        tags_any: Iterable[str] | None = None,
        order_by: str | None = None,
        order: str | None = None,
    ) -> PaginatedList[CellMeasurement]:
        """List cell measurements for a cell instance with optional filtering.

        Always returns a :class:`PaginatedList` which behaves like a regular
        ``list``. Use ``limit`` and ``offset`` to control the page.

        Parameters
        ----------
        cell_instance_id : str
            The ID of the cell instance.
        limit : int | None, optional
            Maximum number of measurements to return per page.
        offset : int | None, optional
            Number of measurements to skip for pagination.
        measurement_type : str | None, optional
            Filter by measurement type (e.g. ``"time_series"``, ``"file"``,
            ``"properties"``). If None, returns all types.
        name : str | None, optional
            Case-insensitive substring match on measurement name.
        name_exact : str | None, optional
            Exact match on measurement name. Takes precedence over ``name``.
        created_by_email : str | None, optional
            Case-insensitive substring match on the creator's email.
        started_after : str | None, optional
            ISO datetime; return measurements started after this time.
        started_before : str | None, optional
            ISO datetime; return measurements started before this time.
        created_after : str | None, optional
            ISO datetime; return measurements created after this time.
        created_before : str | None, optional
            ISO datetime; return measurements created before this time.
        updated_after : str | None, optional
            ISO datetime; return measurements updated after this time.
        updated_before : str | None, optional
            ISO datetime; return measurements updated before this time.
        tags_all : Iterable[str] | None, optional
            Only measurements carrying every one of these tags. Matched
            case-insensitively.
        tags_any : Iterable[str] | None, optional
            Only measurements carrying at least one of these tags. Matched
            case-insensitively.
        order_by : str | None, optional
            Column to sort by (``"name"``, ``"created_at"``, ``"updated_at"``,
            ``"start_time"``).
        order : str | None, optional
            Sort direction: ``"asc"`` or ``"desc"``.

        Returns
        -------
        PaginatedList[CellMeasurement]
            All measurements for the cell instance.
        """
        filter_params = _build_filter_params(
            name=name,
            name_exact=name_exact,
            created_by_email=created_by_email,
            created_after=created_after,
            created_before=created_before,
            updated_after=updated_after,
            updated_before=updated_before,
            order_by=order_by,
            order=order,
        )
        # Add measurement-specific filters
        if started_after is not None:
            filter_params["start_time_gt"] = started_after
        if started_before is not None:
            filter_params["start_time_lt"] = started_before

        endpoint = _build_endpoint(
            f"/cell_instances/{cell_instance_id}/cell_measurements",
            {
                "limit": limit,
                "offset": offset,
                "measurement_type": measurement_type,
                "tags_all": _as_tag_list(tags_all),
                "tags_any": _as_tag_list(tags_any),
                **filter_params,
            },
        )
        response_data = self.client.get(endpoint)
        return _parse_list_response(response_data, CellMeasurement)

    def list_by_project(
        self,
        project_id: str,
        limit: int | None = None,
        offset: int | None = None,
        measurement_type: str | None = None,
        *,
        q: str | None = None,
        tags_all: Iterable[str] | None = None,
        tags_any: Iterable[str] | None = None,
        order_by: str | None = None,
        order: str | None = None,
    ) -> PaginatedList[CellMeasurement]:
        """List every cell measurement in a project, across all its cells.

        The way to find measurements by tag: ``list_by_project(project_id,
        tags_all=["hppc", "25degC"])``.

        Parameters
        ----------
        project_id : str
            The project to list measurements from.
        limit : int | None, optional
            Maximum number of measurements to return per page (server default 25,
            at most 1000).
        offset : int | None, optional
            Number of measurements to skip for pagination.
        measurement_type : str | None, optional
            Filter by measurement type (``"time_series"``, ``"file"``,
            ``"properties"``).
        q : str | None, optional
            Free-text search over name, notes, protocol name and tags.
        tags_all : Iterable[str] | None, optional
            Only measurements carrying every one of these tags. Matched
            case-insensitively.
        tags_any : Iterable[str] | None, optional
            Only measurements carrying at least one of these tags. Matched
            case-insensitively.
        order_by : str | None, optional
            Column to sort by (``"name"``, ``"created_at"``, ``"updated_at"``,
            ``"start_time"``).
        order : str | None, optional
            Sort direction: ``"asc"`` or ``"desc"``.

        Returns
        -------
        PaginatedList[CellMeasurement]
            The page of measurements.
        """
        endpoint = _build_endpoint(
            "/cell_measurements",
            {
                "project_id": project_id,
                "limit": limit,
                "offset": offset,
                "measurement_type": measurement_type,
                "q": q,
                "tags_all": _as_tag_list(tags_all),
                "tags_any": _as_tag_list(tags_any),
                "order_by": order_by,
                "order": order,
            },
        )
        response_data = self.client.get(endpoint)
        return _parse_list_response(response_data, CellMeasurement)

    def list_tags(
        self, project_id: str, q: str | None = None, limit: int | None = None
    ) -> PaginatedList[MeasurementTagUsage]:
        """List the distinct tags used on a project's measurements.

        Parameters
        ----------
        project_id : str
            The project whose tags to list.
        q : str | None, optional
            Case-insensitive substring the tag must contain.
        limit : int | None, optional
            Maximum number of tags to return (server default 50, at most 1000).

        Returns
        -------
        PaginatedList[MeasurementTagUsage]
            Tags with the number of measurements carrying each, most used first.
            ``total`` says whether more exist than were returned.
        """
        endpoint = _build_endpoint(
            "/cell_measurements/tags",
            {"project_id": project_id, "q": q, "limit": limit},
        )
        response_data = self.client.get(endpoint)
        return _parse_list_response(response_data, MeasurementTagUsage)

    def add_tags(
        self, measurement_ids: str | Iterable[str], tags: Iterable[str]
    ) -> int:
        """Add tags to one or more measurements.

        Tags a measurement already has are left alone, so calling this twice is
        harmless. Each added tag takes the spelling already used in its project.

        Parameters
        ----------
        measurement_ids : str | Iterable[str]
            One measurement id or up to 1000 of them.
        tags : Iterable[str]
            Tags to add.

        Returns
        -------
        int
            Number of measurements whose tags changed.

        Raises
        ------
        IonworksError
            ``NOT_FOUND`` (404) if a measurement does not exist or is not
            visible to you; ``FORBIDDEN`` (403) if you can read but not update
            one; ``BAD_REQUEST`` (400) if a tag is invalid or a measurement would
            exceed 50 tags.
        """
        return self._bulk_tags(measurement_ids, add=list(tags), remove=[])

    def remove_tags(
        self, measurement_ids: str | Iterable[str], tags: Iterable[str]
    ) -> int:
        """Remove tags from one or more measurements, matched case-insensitively.

        Parameters
        ----------
        measurement_ids : str | Iterable[str]
            One measurement id or up to 1000 of them.
        tags : Iterable[str]
            Tags to remove. A tag a measurement does not have is ignored.

        Returns
        -------
        int
            Number of measurements whose tags changed.

        Raises
        ------
        IonworksError
            ``NOT_FOUND`` (404) or ``FORBIDDEN`` (403) as for :meth:`add_tags`.
        """
        return self._bulk_tags(measurement_ids, add=[], remove=list(tags))

    def _bulk_tags(
        self, measurement_ids: str | Iterable[str], add: list[str], remove: list[str]
    ) -> int:
        response_data = self.client.post(
            "/cell_measurements/tags/bulk",
            {
                "measurement_ids": _as_id_list(measurement_ids),
                "add": add,
                "remove": remove,
            },
        )
        return int(response_data["updated_count"])

    def get(self, measurement_id: str) -> CellMeasurement:
        """Get a specific cell measurement by its ID only."""
        endpoint = f"/cell_measurements/{measurement_id}"
        response_data = self.client.get(endpoint)
        return CellMeasurement(**response_data)

    def detail(
        self,
        measurement_id: str,
        use_cache: bool = True,
        include_steps: bool = True,
        include_cycles: bool = True,
        include_time_series: bool = True,
    ) -> CellMeasurementDetail:
        """Fetch measurement data.

        Automatically adapts to the measurement type:

        - **time_series**: fetches steps, cycles, and time series data
        - **file**: fetches signed download URLs for files
        - **properties**: returns properties from the measurement metadata

        Uses flat endpoints with parallel requests and downloads time series
        and steps via signed URL.

        Use the ``include_*`` flags to skip fetching data you don't need,
        which avoids unnecessary requests. These flags only apply to
        time_series-type measurements.

        Parameters
        ----------
        measurement_id : str
            The ID of the cell measurement.
        use_cache : bool, optional
            If True (default), check the local file cache before making API
            calls and store results for future use. Applies to time_series
            measurements (steps, cycles, and time series data). File URLs are
            never cached because signed URLs are short-lived.
        include_steps : bool, optional
            Whether to fetch step data. Defaults to True.
            Only applies to time_series measurements.
        include_cycles : bool, optional
            Whether to fetch cycle metrics. Defaults to True.
            Only applies to time_series measurements.
        include_time_series : bool, optional
            Whether to fetch time series data. Defaults to
            True. Only applies to time_series measurements.

        Returns
        -------
        CellMeasurementDetail
            Measurement details with requested data fields.
            Fields not requested will be None.
        """
        base = f"/cell_measurements/{measurement_id}"

        # Always fetch metadata first to determine measurement type
        metadata = self.client.get(base)
        measurement = CellMeasurement(**metadata)
        measurement_type = measurement.measurement_type

        if measurement_type == MeasurementType.file:
            return self._detail_file(measurement, use_cache=use_cache)

        if measurement_type == MeasurementType.properties:
            return CellMeasurementDetail(
                **measurement.model_dump(),
                instance_id=measurement.cell_instance_id,
            )

        # time_series: fetch data in parallel
        return self._detail_time_series(
            measurement,
            use_cache=use_cache,
            include_steps=include_steps,
            include_cycles=include_cycles,
            include_time_series=include_time_series,
        )

    def _detail_time_series(
        self,
        measurement: CellMeasurement,
        use_cache: bool = True,
        include_steps: bool = True,
        include_cycles: bool = True,
        include_time_series: bool = True,
    ) -> CellMeasurementDetail:
        """Fetch time_series measurement detail with parallel requests."""
        measurement_id = measurement.id

        # Check cache for all requested keys before making any API calls
        cached = _load_from_cache(measurement_id) if use_cache else None
        have_steps = cached is not None and "steps" in cached
        have_cycles = cached is not None and "cycles" in cached
        have_ts = cached is not None and "time_series" in cached

        need_steps = include_steps and not have_steps
        need_cycles = include_cycles and not have_cycles
        need_ts = include_time_series and not have_ts

        base = f"/cell_measurements/{measurement_id}"
        futures: dict[str, Any] = {}

        with ThreadPoolExecutor(max_workers=3) as pool:
            if need_steps:
                futures["steps"] = pool.submit(
                    self.client.request_raw,
                    "GET",
                    f"{base}/steps/download",
                )
            if need_cycles:
                futures["sc"] = pool.submit(
                    self.client.get,
                    f"{base}/steps_and_cycles",
                )
            if need_ts:
                futures["ts"] = pool.submit(
                    self.client.request_raw,
                    "GET",
                    f"{base}/time_series/download",
                )

        steps = None
        cycles = None
        to_cache: dict[str, Any] = {}

        if include_steps:
            if have_steps:
                steps = _convert_cached_df(cached["steps"])
            elif "steps" in futures:
                try:
                    steps = _steps_frame(futures["steps"].result())
                    to_cache["steps"] = steps
                except IonworksError:
                    # Legacy measurements created before signed-URL upload
                    # was introduced may not have a ``steps.parquet`` in
                    # storage. Treat as "no steps" rather than failing the
                    # whole detail fetch. New measurements always have the
                    # file (backend writes it even for empty step lists).
                    steps = None

        if include_cycles:
            if have_cycles:
                cycles = _convert_cached_df(cached["cycles"])
            elif "sc" in futures:
                sc_result = futures["sc"].result()
                cycles = dict_to_df_validator(sc_result.get("cycles"))
                to_cache["cycles"] = cycles

        time_series = None
        if include_time_series:
            if have_ts:
                time_series = cached["time_series"]
            elif "ts" in futures:
                time_series = parquet_to_dataframe(futures["ts"].result())
                to_cache["time_series"] = time_series

        if use_cache and to_cache:
            _save_to_cache(measurement_id, to_cache)

        return CellMeasurementDetail(
            **measurement.model_dump(),
            instance_id=measurement.cell_instance_id,
            steps=steps,
            cycles=cycles,
            time_series=time_series,
        )

    def _detail_file(
        self,
        measurement: CellMeasurement,
        use_cache: bool = True,
    ) -> CellMeasurementDetail:
        """Fetch file measurement detail, downloading and caching file bytes."""
        files = self.download_files(measurement.id, use_cache=use_cache)
        return CellMeasurementDetail(
            **measurement.model_dump(),
            instance_id=measurement.cell_instance_id,
            files=files,
        )

    def _cached_fetch(
        self,
        measurement_id: str,
        cache_key: str,
        fetch: Callable[[], Any],
        use_cache: bool,
    ) -> Any:
        """Check the local cache, call *fetch* on miss, and store the result.

        Parameters
        ----------
        measurement_id : str
            Measurement whose data is being fetched.
        cache_key : str
            Key inside the per-measurement cache dict (e.g. ``"steps"``).
        fetch : Callable[[], Any]
            Zero-arg callable that performs the actual API/download call and
            returns the value to cache and return.
        use_cache : bool
            Whether to consult / populate the local file cache.

        Returns
        -------
        Any
            The cached value (converted via ``dict_to_df_validator`` on a cache
            hit) or the fresh result returned by *fetch* on a cache miss.
        """
        if use_cache:
            cached = _load_from_cache(measurement_id)
            if cached is not None and cache_key in cached:
                return _convert_cached_df(cached[cache_key])

        result = fetch()

        if use_cache:
            _save_to_cache(measurement_id, {cache_key: result})

        return result

    def steps(self, measurement_id: str, use_cache: bool = True) -> DataFrame | None:
        """Download step data via redirect.

        Downloads the raw parquet file directly from storage. Returns None for a
        measurement with no time axis, such as an OCP curve, which has no steps.

        Parameters
        ----------
        measurement_id : str
            The ID of the cell measurement.
        use_cache : bool, optional
            If True (default), check the local file cache before making an API
            call and store the result for future use.

        Returns
        -------
        DataFrame | None
            Step data (polars or pandas based on config), or None when the
            measurement has no steps.
        """

        def fetch() -> DataFrame | None:
            content = self.client.request_raw(
                "GET",
                f"/cell_measurements/{measurement_id}/steps/download",
            )
            return _steps_frame(content)

        return self._cached_fetch(measurement_id, "steps", fetch, use_cache)

    def cycles(self, measurement_id: str, use_cache: bool = True) -> DataFrame:
        """Get cycle metrics for a measurement.

        Parameters
        ----------
        measurement_id : str
            The ID of the cell measurement.
        use_cache : bool, optional
            If True (default), check the local file cache before making an API
            call and store the result for future use.

        Returns
        -------
        DataFrame
            Cycle metrics (polars or pandas based on config).
        """

        def fetch() -> DataFrame:
            data = self.client.get(f"/cell_measurements/{measurement_id}/cycles")
            return dict_to_df_validator(data["cycles"])

        return self._cached_fetch(measurement_id, "cycles", fetch, use_cache)

    def steps_and_cycles(
        self, measurement_id: str, use_cache: bool = True
    ) -> StepsAndCycles:
        """Get steps and cycles in one call.

        More efficient than calling :meth:`steps` and :meth:`cycles` separately
        since cycles are derived from steps on the server.

        Parameters
        ----------
        measurement_id : str
            The ID of the cell measurement.
        use_cache : bool, optional
            If True (default), check the local file cache before making an API
            call and store the result for future use.

        Returns
        -------
        StepsAndCycles
            Object with ``steps`` and ``cycles`` DataFrames.
        """
        if use_cache:
            cached = _load_from_cache(measurement_id)
            if cached is not None and "steps" in cached and "cycles" in cached:
                return StepsAndCycles(
                    steps=_convert_cached_df(cached["steps"]),
                    cycles=_convert_cached_df(cached["cycles"]),
                )

        endpoint = f"/cell_measurements/{measurement_id}/steps_and_cycles"
        data = self.client.get(endpoint)
        result = StepsAndCycles(**data)

        if use_cache:
            _save_to_cache(
                measurement_id,
                {"steps": result.steps, "cycles": result.cycles},
            )

        return result

    def time_series(
        self,
        measurement_id: str,
        use_cache: bool = True,
        row_range: tuple[int, int] | None = None,
    ) -> DataFrame:
        """Download time series as a parquet file.

        The API endpoint redirects to storage; the HTTP client follows the
        redirect automatically and returns the raw parquet bytes.

        Parameters
        ----------
        measurement_id : str
            The ID of the cell measurement.
        use_cache : bool, optional
            If True (default), check the local file cache before making an API
            call and store the result for future use.
        row_range : tuple[int, int], optional
            Half-open window of absolute row offsets to fetch. Only the row
            groups holding those rows are transferred, which for a window of a
            long history is a fraction of the file. Omit for the whole series.

        Returns
        -------
        DataFrame
            The requested rows, or the full time series when ``row_range`` is
            omitted.
        """
        endpoint = f"/cell_measurements/{measurement_id}/time_series/download"

        if row_range is None:

            def fetch_all() -> DataFrame:
                return parquet_to_dataframe(self.client.request_raw("GET", endpoint))

            return self._cached_fetch(
                measurement_id, "time_series", fetch_all, use_cache
            )

        start, stop = int(row_range[0]), int(row_range[1])

        if use_cache:
            cached = _load_from_cache(measurement_id)
            if cached is not None and cached.get("time_series") is not None:
                return _convert_cached_df(
                    cached["time_series"].slice(start, stop - start)
                )

        # Not cached: a window is two range requests, and one file per window
        # would make every later cache read deserialise them all.
        frame = pl.scan_parquet(self.client.redirect_url(endpoint))
        return _convert_cached_df(frame.slice(start, stop - start).collect())

    def update(self, measurement_id: str, data: dict[str, Any]) -> CellMeasurement:
        """Update an existing cell measurement.

        Parameters
        ----------
        measurement_id : str
            The ID of the cell measurement to update.
        data : dict[str, Any]
            Dictionary containing the fields to update. This is the path for
            attaching a ``protocol_id`` once the protocol a run executed is known (it must
            belong to the measurement's own project). Passing ``tags``
            replaces the measurement's tags; use :meth:`add_tags` /
            :meth:`remove_tags` to change some without restating the rest.

        Returns
        -------
        CellMeasurement
            The updated cell measurement.

        Setting ``end_time`` on a time series marks its run complete at that
        time (null reopens it); prefer :meth:`complete`. Setting ``channel_id``
        moves its run to that channel (null takes it off), to fix a run on the
        wrong channel.
        """
        endpoint = f"/cell_measurements/{measurement_id}"
        response_data = self.client.patch(endpoint, data)
        return CellMeasurement(**response_data)

    def complete(self, measurement_id: str, at: str | None = None) -> dict[str, Any]:
        """Mark the run a measurement belongs to complete, freeing its channel.

        Whether a run is over belongs to its run (its raw-data test), and a
        measurement reads it back as ``end_time``; where its data stops is
        ``data_end_at``. Data arriving afterwards is still accepted. A run
        already complete is left as it is.

        Parameters
        ----------
        measurement_id : str
            The measurement.
        at : str, optional
            When the run ended (ISO 8601, timezone-aware). Defaults to now.

        Returns
        -------
        dict[str, Any]
            The run afterwards, with ``completed_at`` and ``completed_reason``.
        """
        payload = {"completed_at": at} if at is not None else {}
        return self.client.post(
            f"/cell_measurements/{measurement_id}/complete", payload
        )

    def reopen(self, measurement_id: str) -> dict[str, Any]:
        """Clear the completion of the run a measurement belongs to.

        A run that a later run on its channel followed comes back completed for
        that reason (``next_test_on_channel``).

        Parameters
        ----------
        measurement_id : str
            The measurement.

        Returns
        -------
        dict[str, Any]
            The run afterwards.
        """
        return self.client.post(f"/cell_measurements/{measurement_id}/reopen", {})

    def delete(self, measurement_id: str) -> None:
        """Delete a cell measurement by measurement ID only."""
        endpoint = f"/cell_measurements/{measurement_id}"
        self.client.delete(endpoint)

    def attach_raw_data(
        self, cell_measurement_id: str, raw_data_ids: list[str]
    ) -> None:
        """Attach raw-data records to this measurement (bulk, idempotent).

        Parameters
        ----------
        cell_measurement_id : str
            The ID of the cell measurement to attach raw data to.
        raw_data_ids : list[str]
            IDs of the raw-data records to link to this measurement.
        """
        self.client.post(
            f"/cell_measurements/{cell_measurement_id}/raw_data",
            {"raw_data_ids": raw_data_ids},
        )

    def detach_raw_data(self, cell_measurement_id: str, raw_data_id: str) -> None:
        """Remove one raw-data link from this measurement.

        Parameters
        ----------
        cell_measurement_id : str
            The ID of the cell measurement to detach raw data from.
        raw_data_id : str
            ID of the raw-data record to unlink from this measurement.
        """
        self.client.delete(
            f"/cell_measurements/{cell_measurement_id}/raw_data/{raw_data_id}"
        )

    def watch(self, measurement_id: str) -> None:
        """Start watching a measurement (the "watch this channel" action).

        A watch is per-user and keyed on the measurement, but reads as watching
        the channel the measurement is running on: it powers the lab "my
        channels" view (``client.lab.watched_channels``) and clears itself once
        the test finishes, so you are no longer watching a channel whose test
        has ended. Idempotent -- watching an already-watched measurement is a
        no-op.

        Parameters
        ----------
        measurement_id : str
            The ID of the (live) measurement to watch -- typically the one on
            test on a channel (``channel.measurement.id`` in the lab status).

        Raises
        ------
        IonworksError
            ``NOT_FOUND`` (404) if the measurement does not exist.
        """
        self.client.post(f"/cell_measurements/{measurement_id}/watch", {})

    def unwatch(self, measurement_id: str) -> None:
        """Stop watching a measurement (the "unwatch this channel" action).

        Idempotent -- unwatching a measurement you are not watching is a no-op.

        Parameters
        ----------
        measurement_id : str
            The ID of the measurement to stop watching.
        """
        self.client.delete(f"/cell_measurements/{measurement_id}/watch")

    def list_raw_data(
        self, cell_measurement_id: str, limit: int = 100, offset: int = 0
    ) -> PaginatedList[RawData]:
        """List raw-data records linked to this measurement.

        Parameters
        ----------
        cell_measurement_id : str
            The ID of the cell measurement whose raw-data links to list.
        limit : int, optional
            Maximum number of raw-data records to return per page. Defaults
            to 100.
        offset : int, optional
            Number of raw-data records to skip for pagination. Defaults to 0.

        Returns
        -------
        PaginatedList[RawData]
            Raw-data records linked to this measurement.
        """
        endpoint = _build_endpoint(
            f"/cell_measurements/{cell_measurement_id}/raw_data",
            {"limit": limit, "offset": offset},
        )
        return _parse_list_response(self.client.get(endpoint), RawData)

    def _initiate_upload(
        self,
        cell_instance_id: str,
        name: str,
        notes: str | None = None,
    ) -> InitiateUploadResponse:
        """Initiate a signed URL upload for a new measurement.

        Parameters
        ----------
        cell_instance_id : str
            The ID of the cell instance.
        name : str
            Name for the new measurement.
        notes : str | None
            Optional notes for the measurement.

        Returns
        -------
        InitiateUploadResponse
            Response containing measurement_id and uploads list.
        """
        endpoint = (
            f"/cell_instances/{cell_instance_id}/cell_measurements/initiate-upload"
        )
        payload = {"measurement": _build_measurement_payload(name, notes=notes)}
        response_data = self.client.post(endpoint, payload)
        return InitiateUploadResponse(**response_data)

    def _upload_upload_target(
        self,
        target: Any,
        data: io.IOBase,
        size_bytes: int,
        content_type: str = "application/octet-stream",
        max_concurrency: int | None = None,
    ) -> None:
        """Upload data to an upload target, single-PUT or S3 multipart by size.

        Takes the whole ``UploadInfo`` rather than just its signed URL because
        the multipart credentials live alongside it, and a seekable handle
        rather than bytes because only a handle can take the multipart path.

        Parameters
        ----------
        target : UploadInfo
            Upload target from an ``initiate-upload`` response.
        data : io.IOBase
            Seekable binary handle holding the file content.
        size_bytes : int
            Body length, used to choose between single PUT and multipart.
        content_type : str, optional
            MIME type for the upload. Defaults to "application/octet-stream".
        max_concurrency : int | None, optional
            Caps multipart connections. Callers running their own thread pool
            pass a reduced value so the product of the two stays bounded.

        Raises
        ------
        IonworksError
            If the upload fails.
        """
        upload_file(
            target,
            data,
            size_bytes,
            timeout=self.UPLOAD_TIMEOUT,
            content_type=content_type,
            max_concurrency=max_concurrency,
        )

    @staticmethod
    def _require_upload(initiate_result: InitiateUploadResponse, filename: str):
        """Pick the named upload target out of an initiate response.

        Parameters
        ----------
        initiate_result : InitiateUploadResponse
            Response from an initiate-upload / initiate-extend call.
        filename : str
            Leaf file name to match, e.g. ``"time_series.parquet"``. Matching is
            on the leaf name, not the path, so a claim-scoped upload path still
            resolves.

        Returns
        -------
        UploadInfo
            The matching upload entry.

        Raises
        ------
        IonworksError
            If the server returned no upload for *filename*.
        """
        upload = next(
            (u for u in initiate_result.uploads if u.filename == filename), None
        )
        if upload is None:
            raise IonworksError(f"No {filename} upload URL returned from server")
        return upload

    def wait_for_processing(
        self,
        measurement_ids: str | Iterable[str],
        timeout: float = PROCESSING_TIMEOUT_SECONDS,
    ) -> dict[str, dict]:
        """Block until the server finishes deriving uploads' steps.

        Polls ``processing_status`` until every measurement is terminal. Steps
        are excluded from the reads, since the server refuses them while
        processing is in flight.

        Pass a whole batch in one call: uploads process concurrently, so the
        batch takes about as long as its slowest member and shares one
        *timeout*. Not fail-fast — every failure is reported once, together,
        when the batch settles.

        Parameters
        ----------
        measurement_ids : str | Iterable[str]
            The measurement, or measurements, to wait on.
        timeout : float, optional
            Seconds to wait before giving up on whatever is still processing.
            Shared across the whole batch. Defaults to
            ``PROCESSING_TIMEOUT_SECONDS``.

        Returns
        -------
        dict[str, dict]
            The last measurement payload read for each id, keyed by id. Returned
            so a caller that needs the settled row does not have to re-read what
            the final poll already fetched.

        Raises
        ------
        MeasurementProcessingError
            If the server rejected any upload, or if any did not finish within
            *timeout*. Inspect ``failures`` for the per-measurement reasons. A
            timeout does not cancel the work — it only stops waiting — so a
            measurement may still complete afterwards.
        """
        ids = _as_id_list(measurement_ids)
        pending = list(ids)
        failures: dict[str, str] = {}
        settled: dict[str, dict] = {}
        deadline = time.monotonic() + timeout

        while pending:
            still_pending = []
            for measurement_id in pending:
                data = self.client.get(
                    f"/cell_measurements/{measurement_id}"
                    f"?include_steps=false&include_time_series=false"
                )
                settled[measurement_id] = data
                status = data.get("processing_status")
                # Measurements that never process steps (file, properties) and
                # records predating async processing report ready or nothing.
                if status is None or status == "ready":
                    continue
                if status == "failed":
                    failures[measurement_id] = (
                        data.get("processing_error")
                        or "The server could not process this upload."
                    )
                    continue
                still_pending.append(measurement_id)

            pending = still_pending
            if not pending:
                break
            if time.monotonic() >= deadline:
                for measurement_id in pending:
                    failures[measurement_id] = (
                        f"Still processing after {timeout:.0f}s. The upload "
                        f"may yet finish — check processing_status to find out."
                    )
                break
            time.sleep(PROCESSING_POLL_SECONDS)

        if failures:
            raise MeasurementProcessingError(
                _processing_failure_message(failures, len(ids)),
                failures,
            )
        return settled

    def _confirm_upload(
        self,
        measurement_id: str,
        cell_instance_id: str,
        measurement_data: dict[str, Any],
        measurement_type: str | MeasurementType = MeasurementType.time_series,
        filenames: list[str] | None = None,
        wait_for_processing: bool = True,
    ) -> CellMeasurementBundleResponse:
        """Confirm a signed URL upload after successful file upload.

        This creates the measurement record in the database. The measurement
        data must be passed again (same as initiate) to ensure no orphaned
        records are created if the file upload fails.

        Parameters
        ----------
        measurement_id : str
            The pre-generated ID for the measurement (from initiate).
        cell_instance_id : str
            The ID of the parent cell instance.
        measurement_data : dict[str, Any]
            Measurement metadata (name, notes, etc.) — same as passed to
            initiate.
        measurement_type : str
            Type of measurement being confirmed. Defaults to "time_series".
        filenames : list[str] | None
            Filenames that were uploaded.  Passed to the backend so it can
            persist them in ``file_metadata`` and skip the slow storage
            listing.
        wait_for_processing : bool, optional
            Block until the server has finished deriving the steps, raising if
            it could not. Defaults to True. This call returning is otherwise no
            evidence the upload was usable: the record is created before the
            file is parsed, so a file the server cannot read still yields a
            successful response, and the rejection would surface nowhere.
            Pass False when uploading a batch, then wait on all the ids at once
            with :meth:`wait_for_processing`.

        Returns
        -------
        CellMeasurementBundleResponse
            Response containing measurement fields and steps_created. Note that
            ``steps_created`` is always 0 — steps are derived after this call
            returns, so the count is not known here.

        Raises
        ------
        MeasurementProcessingError
            If ``wait_for_processing`` and the server could not process the
            upload (or did not finish in time).
        """
        endpoint = f"/cell_measurements/{measurement_id}/confirm-upload"
        payload: dict[str, Any] = {
            "cell_instance_id": cell_instance_id,
            "measurement": measurement_data,
            "measurement_type": measurement_type,
        }
        if filenames:
            payload["filenames"] = filenames

        response_data = self.client.post(endpoint, payload)
        response_data.pop("instance", None)
        bundle = CellMeasurementBundleResponse(**response_data)
        if wait_for_processing and bundle.processing_status in (
            "pending",
            "running",
        ):
            self.wait_for_processing(measurement_id)
        return bundle

    def create(
        self,
        cell_instance_id: str,
        measurement_detail: dict[str, Any],
        validate_strict: bool = False,
        rated_capacity: float | None = None,
        voltage_window: tuple[float, float] | None = None,
        skip_checks: Iterable[str] | None = None,
        wait_for_processing: bool = True,
    ) -> CellMeasurementBundleResponse:
        """Create a new cell measurement with steps and time series data.

        Uses signed URL upload for better performance with large datasets.
        Data is uploaded directly to storage as parquet, bypassing backend
        JSON parsing. No database record is created until the upload is
        confirmed, preventing orphaned records if upload fails.

        Parameters
        ----------
        cell_instance_id : str
            The ID of the cell instance to create the measurement for.
        measurement_detail : dict[str, Any]
            Dictionary containing 'measurement', 'steps', and 'time_series'.

            - measurement: dict with 'name' (required) and 'notes'. An optional
              'data_type' key routes validation: ``"ocp"`` for open-circuit
              potential data and ``"eis"`` for impedance spectra (validates the
              EIS columns and, in strict mode, the ``Z_Im`` sign and impedance
              magnitude). It is a client-side validation hint only and is not
              persisted. May also carry ``channel_id`` (the physical lab channel
              the test ran on) and ``start_time``. If ``channel_id`` is set, this
              measurement is a channel-linked run, which requires ``start_time``;
              runs may overlap, and a later one on the channel completes the
              earlier — see the Raises note below and the ``manage-equipment``
              skill.
              May also carry ``tags`` (a list of free-form labels, normalised as
              in :meth:`create_properties`).
            - time_series: pandas DataFrame or dict with time series data
            - steps: optional dict with pre-calculated steps data
        validate_strict : bool, optional
            If False (default), runs only the always-on checks (positive
            current convention, time starts at 0, time monotonic, step
            count sequential, cumulative capacity/energy reset per step).
            If True, additionally runs: minimum points per step, cycle
            constant within step, time-gap check (> 5 h), and — when the
            corresponding inputs are provided — voltage continuity and
            consecutive-full-step / per-step capacity checks.
        rated_capacity : float, optional
            Rated (nominal) cell capacity in A.h. Used only when
            ``validate_strict=True`` together with a ``steps`` entry in
            ``measurement_detail``; enables the consecutive same-direction
            full-step check (hard) and the per-step capacity 500 % soft
            warning.
        voltage_window : tuple[float, float], optional
            Rated ``(V_min, V_max)`` voltage window of the cell. Used only
            when ``validate_strict=True``; enables the voltage-continuity
            check that detects time series rows that are out of
            chronological order.
        skip_checks : Iterable[str], optional
            Names of strict-mode checks to skip while keeping
            ``validate_strict=True`` for everything else. Prefer this over
            disabling strict mode entirely when only a single check is a
            known false positive for the dataset. See
            :data:`ionworks.api.validators.STRICT_CHECK_NAMES` for valid names.
        wait_for_processing : bool, optional
            Block until the server has finished deriving the steps, raising if
            it could not. Defaults to True, because this call returning is
            otherwise no evidence the upload was usable: the record is created
            before the file is parsed, so a file the server cannot read still
            yields a successful response.

            Pass False when uploading a batch. The server processes uploads
            concurrently, so submitting all of them and then waiting on every
            id at once with :meth:`wait_for_processing` takes about as long as
            the slowest single upload, where waiting inside each call would
            take the sum.

        Returns
        -------
        CellMeasurementBundleResponse
            Response containing the created measurement, steps count, and
            file path. ``steps_created`` is always 0 — steps are derived after
            the call returns, so the count is not known yet.

        Raises
        ------
        MeasurementProcessingError
            If ``wait_for_processing`` and the server could not process the
            upload, or did not finish in time.
        MeasurementValidationError
            If data validation fails. Non-strict checks cover the sign
            convention, time axis, step-count monotonicity, and cumulative
            reset. Strict-only checks additionally cover time gaps,
            voltage continuity, and consecutive same-direction full steps.
        IonworksError
            When a ``channel_id`` in ``measurement`` breaks a channel rule:
            ``BAD_REQUEST`` (HTTP 400) if the channel is in another project,
            the measurement is not ``time_series``, or ``start_time`` is
            missing; ``CONFLICT`` (HTTP 409) if the channel is out of
            commission.
        """
        measurement_info = measurement_detail["measurement"]
        name = measurement_info["name"]
        notes = measurement_info.get("notes")

        # Step 1: Convert time_series to polars DataFrame
        # Accepts pandas DataFrame, polars DataFrame, or dict
        time_series = to_polars(measurement_detail["time_series"])
        raw_steps = measurement_detail.get("steps")
        steps_df_for_validation = (
            to_polars(raw_steps) if raw_steps is not None else None
        )

        # Step 2: Validate the data before any upload
        data_type = measurement_info.get("data_type")
        validate_measurement_data(
            time_series,
            strict=validate_strict,
            data_type=data_type,
            steps_df=steps_df_for_validation,
            rated_capacity=rated_capacity,
            voltage_window=voltage_window,
            skip_checks=skip_checks,
            start_time=measurement_info.get("start_time"),
            end_time=measurement_info.get("end_time"),
        )

        # Step 3: Initiate upload (validates metadata, returns signed URL, no DB record)
        initiate_result = self._initiate_upload(cell_instance_id, name, notes)

        # Step 4/5: Serialise to parquet and upload the time series.
        # `parquet_upload_body` yields a seekable handle (only a handle can
        # take the multipart path) and spills a large frame to a temporary file
        # rather than holding the parquet in RAM alongside the frame itself.
        ts_upload = self._require_upload(initiate_result, "time_series.parquet")
        time_series = with_missing_cycle_columns(time_series)
        with parquet_upload_body(time_series) as (body, size_bytes):
            self._upload_upload_target(ts_upload, body, size_bytes)

        # Step 6: Upload steps if provided
        steps = measurement_detail.get("steps")
        if steps is not None:
            steps_upload = self._require_upload(initiate_result, "steps.parquet")
            steps_pl = to_polars(df_to_dict_validator(steps))
            with parquet_upload_body(steps_pl) as (body, size_bytes):
                self._upload_upload_target(steps_upload, body, size_bytes)

        # Step 7: Confirm upload (creates the measurement record)
        api_measurement_info = {
            k: v for k, v in measurement_info.items() if k != "data_type"
        }
        return self._confirm_upload(
            measurement_id=initiate_result.measurement_id,
            cell_instance_id=cell_instance_id,
            measurement_data=api_measurement_info,
            wait_for_processing=wait_for_processing,
        )

    def extend(
        self,
        measurement_id: str,
        time_series: Any,
        wait_for_processing: bool = True,
    ) -> CellMeasurementBundleResponse:
        """Append a delta time series to a time_series measurement.

        Uploads the delta parquet via signed URL, then confirms so the server
        stitches it on and recomputes steps. Client-side checks are lighter
        than :meth:`create`: empty frame, required columns, and monotonic time
        only — time need not start at zero.

        Stitching runs after confirm returns, so this waits for it by default
        (see *wait_for_processing*). A measurement must be done processing and
        may have only one extend in flight; both refusals are a ``409``, so
        retry after waiting rather than treating them as fatal.

        Parameters
        ----------
        measurement_id : str
            ID of the time_series measurement to extend. A completed run still
            accepts data and stays complete; ``data_end_at`` follows the data.
        time_series : Any
            Delta rows as a pandas/polars DataFrame or dict. Must include
            ``Time [s]`` and ``Step count``, be non-empty, and have
            monotonically non-decreasing time.
        wait_for_processing : bool, optional
            Block until the server has stitched the delta on, and raise if it
            could not. Defaults to True. Pass False to return as soon as the
            work is queued, then wait yourself with :meth:`wait_for_processing`
            — note that a failed extend leaves the measurement readable, so it
            reports as ready and you must check ``processing_error`` to see
            whether the delta actually applied.

        Returns
        -------
        CellMeasurementBundleResponse
            Updated measurement fields. ``steps_created`` is always 0 — steps
            are recomputed after this call returns, so the count is not known
            here.

        Raises
        ------
        IonworksError
            If the delta is empty, missing required columns, or the server
            returns no extend upload URL.
        MeasurementValidationError
            If ``Time [s]`` is not monotonically non-decreasing.
        MeasurementProcessingError
            If ``wait_for_processing`` and the server could not apply the delta
            (or did not finish in time).
        """
        df = to_polars(time_series)

        if len(df) == 0:
            raise IonworksError(
                "Extend delta time series is empty. Provide at least one row to append."
            )

        required = ("Time [s]", "Step count")
        missing = [col for col in required if col not in df.columns]
        if missing:
            raise IonworksError(
                "Extend delta must include columns "
                f"{list(required)}. Missing: {missing}."
            )

        issues = validate_time_monotonic(df)
        if issues:
            raise MeasurementValidationError(issues[0].message, errors=issues)

        initiate_result = InitiateUploadResponse(
            **self.client.post(
                f"/cell_measurements/{measurement_id}/initiate-extend",
                {},
            )
        )
        extend_upload = self._require_upload(
            initiate_result, "time_series_extend.parquet"
        )
        with parquet_upload_body(df) as (body, size_bytes):
            self._upload_upload_target(extend_upload, body, size_bytes)

        response_data = self.client.post(
            f"/cell_measurements/{measurement_id}/confirm-extend",
            {},
        )
        response_data.pop("instance", None)
        bundle = CellMeasurementBundleResponse(**response_data)
        if not wait_for_processing:
            return bundle

        # The wait's final poll already read the settled row, so reuse it rather
        # than spending another round-trip on the identical GET.
        refreshed = self.wait_for_processing(measurement_id)[measurement_id]
        # A failed extend returns to ready, so only processing_error detects
        # it. Claiming cleared any earlier error, so this one is ours.
        error = refreshed.get("processing_error")
        if error:
            raise MeasurementProcessingError(
                _processing_failure_message({measurement_id: error}, 1),
                {measurement_id: error},
            )
        # Report the settled row, not the mid-flight one, keeping only the
        # bundle's own fields (detail carries extras).
        known = CellMeasurementBundleResponse.model_fields
        merged = {**response_data, **{k: v for k, v in refreshed.items() if k in known}}
        return CellMeasurementBundleResponse(**merged)

    def create_or_get(
        self,
        cell_instance_id: str,
        measurement_detail: dict[str, Any],
        validate_strict: bool = False,
        rated_capacity: float | None = None,
        voltage_window: tuple[float, float] | None = None,
        skip_checks: Iterable[str] | None = None,
        wait_for_processing: bool = True,
    ) -> CellMeasurement:
        """Create a new cell measurement or get existing.

        Always returns a :class:`CellMeasurement` regardless
        of whether the measurement was newly created or
        already existed.

        Parameters
        ----------
        cell_instance_id : str
            The ID of the cell instance.
        measurement_detail : dict[str, Any]
            Dictionary containing ``measurement`` and
            ``time_series`` (same as :meth:`create`).
        validate_strict : bool, optional
            If False (default), skips strict validation.
            If True, runs strict validation including
            minimum points per step.
        rated_capacity : float, optional
            Rated (nominal) cell capacity in A.h. Forwarded to
            :meth:`create` to enable the consecutive-full-step and
            per-step capacity checks.
        voltage_window : tuple[float, float], optional
            Rated ``(V_min, V_max)`` voltage window. Forwarded to
            :meth:`create` to enable the voltage-continuity check.
        skip_checks : Iterable[str], optional
            Names of strict-mode checks to skip. Forwarded to
            :meth:`create`. Prefer skipping a specific check over
            disabling strict mode entirely.
        wait_for_processing : bool, optional
            Forwarded to :meth:`create`. Defaults to True. Pass False when
            uploading a batch and wait on the ids together afterwards with
            :meth:`wait_for_processing`. Note that a measurement returned
            because it already existed has processed long ago, so only the
            newly created ids are worth waiting on.

        Returns
        -------
        CellMeasurement
            The measurement (newly created or existing).
        """
        try:
            bundle = self.create(
                cell_instance_id,
                measurement_detail,
                validate_strict,
                rated_capacity=rated_capacity,
                voltage_window=voltage_window,
                skip_checks=skip_checks,
                wait_for_processing=wait_for_processing,
            )
            return CellMeasurement(**bundle.model_dump(exclude={"steps_created"}))
        except IonworksError as e:
            if e.error_code == "CONFLICT" or e.status_code == 409:
                # Try to get existing measurement by ID from error detail
                if e.data is not None:
                    detail = e.data.get("detail", {})
                    existing_id = (
                        detail.get("existing_id") if isinstance(detail, dict) else None
                    )
                    if existing_id:
                        return self.get(existing_id)
                # Fall back to listing and matching by name
                measurement_name = measurement_detail["measurement"]["name"]
                measurements = self.list(cell_instance_id)
                for m in measurements:
                    if m.name == measurement_name:
                        return m
                raise ValueError(
                    f"Measurement "
                    f"'{measurement_name}' reported "
                    f"as duplicate but could not be "
                    f"found"
                ) from e
            raise

    # --- Properties Measurements --- #

    def create_properties(
        self,
        cell_instance_id: str,
        name: str,
        properties: dict[str, Any],
        *,
        notes: str | None = None,
        protocol: dict[str, Any] | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
        test_setup: dict[str, Any] | None = None,
        tags: Iterable[str] | None = None,
    ) -> CellMeasurement:
        """Create a properties-type measurement (no file upload).

        Use this for manual measurements like thickness, weight, or
        capacity that are stored as key-value pairs with units.

        Parameters
        ----------
        cell_instance_id : str
            The ID of the parent cell instance.
        name : str
            Name for the measurement.
        properties : dict[str, Any]
            Key-value measurements using Quantity format for numerics.
            Example: ``{"thickness": {"value": 0.52, "unit": "mm"}}``.
        notes : str | None, optional
            Optional notes for the measurement.
        protocol : dict[str, Any] | None, optional
            Protocol information.
        start_time : str | None, optional
            ISO-formatted start time for the measurement.
        end_time : str | None, optional
            ISO-formatted end time. Set once the test is complete; leave None
            while it is still running.
        test_setup : dict[str, Any] | None, optional
            Test setup metadata.
        tags : Iterable[str] | None, optional
            Free-form labels, e.g. ``["baseline", "batch-7"]``. Whitespace is
            trimmed, duplicates are dropped case-insensitively, and a tag already
            used in the project keeps its existing spelling. At most 50 tags of up
            to 50 characters each.

        Returns
        -------
        CellMeasurement
            The created measurement.
        """
        endpoint = f"/cell_instances/{cell_instance_id}/cell_measurements/create"
        payload = _build_measurement_payload(
            name,
            notes=notes,
            protocol=protocol,
            start_time=start_time,
            end_time=end_time,
            test_setup=test_setup,
            tags=tags,
            measurement_type=MeasurementType.properties.value,
            properties=properties,
        )
        response_data = self.client.post(endpoint, payload)
        return CellMeasurement(**response_data)

    # --- File Measurements --- #

    #: Allowed image file extensions for upload.
    ALLOWED_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
        {"jpg", "jpeg", "png", "gif", "webp", "tiff", "bmp"}
    )

    #: Magic byte signatures by extension, used for client-side content validation.
    _IMAGE_SIGNATURES: dict[str, list[bytes]] = {
        "jpg": [b"\xff\xd8\xff"],
        "jpeg": [b"\xff\xd8\xff"],
        "png": [b"\x89PNG\r\n\x1a\n"],
        "gif": [b"GIF87a", b"GIF89a"],
        "webp": [b"RIFF"],  # Full check: RIFF....WEBP
        "tiff": [b"II\x2a\x00", b"MM\x00\x2a"],
        "bmp": [b"BM"],
    }

    #: MIME types by extension for setting Content-Type on uploads.
    _IMAGE_MIME_TYPES: dict[str, str] = {
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "png": "image/png",
        "gif": "image/gif",
        "webp": "image/webp",
        "tiff": "image/tiff",
        "bmp": "image/bmp",
    }

    @classmethod
    def _validate_image_content(cls, filepath: str, data: bytes) -> None:
        """Validate that file content matches its image extension.

        Parameters
        ----------
        filepath : str
            Path to the file (used for extension detection and error messages).
        data : bytes
            File content to validate.

        Raises
        ------
        IonworksError
            If the file extension is not allowed or the file content does not
            match the expected image format.
        """

        ext = os.path.splitext(filepath)[1].lstrip(".").lower()
        if ext not in cls.ALLOWED_IMAGE_EXTENSIONS:
            raise IonworksError(
                f"File '{os.path.basename(filepath)}' has unsupported "
                f"extension '.{ext}'. Allowed: "
                f"{', '.join(sorted(cls.ALLOWED_IMAGE_EXTENSIONS))}"
            )

        # WebP needs a special check: bytes 0-3 = RIFF, bytes 8-11 = WEBP
        if ext == "webp":
            if not (data[:4] == b"RIFF" and data[8:12] == b"WEBP"):
                raise IonworksError(
                    f"File '{os.path.basename(filepath)}' does not appear to "
                    f"be a valid WEBP image. The file content does not match "
                    f"the expected format."
                )
            return

        signatures = cls._IMAGE_SIGNATURES.get(ext, [])
        if signatures and not any(data.startswith(sig) for sig in signatures):
            raise IonworksError(
                f"File '{os.path.basename(filepath)}' does not appear to be "
                f"a valid {ext.upper()} image. The file content does not match "
                f"the expected format."
            )

    def create_file(
        self,
        cell_instance_id: str,
        name: str,
        filepaths: list[str],
        *,
        validate_images: bool = False,
        notes: str | None = None,
        protocol: dict[str, Any] | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
        test_setup: dict[str, Any] | None = None,
        tags: Iterable[str] | None = None,
    ) -> CellMeasurementBundleResponse:
        """Create a file-type measurement by uploading files.

        Uses a three-step signed URL flow: initiate (get signed URLs),
        upload each file, then confirm (create DB record). Supports any
        file type (PDFs, numpy arrays, images, etc.).

        Set ``validate_images=True`` to opt into client-side image
        validation when uploading image files specifically.

        Parameters
        ----------
        cell_instance_id : str
            The ID of the parent cell instance.
        name : str
            Name for the measurement.
        filepaths : list[str]
            Local file paths to upload.
        validate_images : bool, optional
            When True, validate that each file is a real image with an
            allowed extension before uploading. Defaults to False.
        notes : str | None, optional
            Optional notes for the measurement.
        protocol : dict[str, Any] | None, optional
            Protocol information.
        start_time : str | None, optional
            ISO-formatted start time for the measurement.
        end_time : str | None, optional
            ISO-formatted end time. Set once the test is complete; leave None
            while it is still running.
        test_setup : dict[str, Any] | None, optional
            Test setup metadata.
        tags : Iterable[str] | None, optional
            Free-form labels, e.g. ``["baseline", "batch-7"]``. Whitespace is
            trimmed, duplicates are dropped case-insensitively, and a tag already
            used in the project keeps its existing spelling. At most 50 tags of up
            to 50 characters each.

        Returns
        -------
        CellMeasurementBundleResponse
            Response containing the created measurement and steps_created (0).

        Raises
        ------
        IonworksError
            If ``validate_images`` is True and any file is not a valid image,
            or if upload fails.
        FileNotFoundError
            If any file path does not exist.
        """

        # Step 1: Validate all files exist (and optionally validate image content)
        _MAX_SIGNATURE_LEN = 16
        for filepath in filepaths:
            if not os.path.isfile(filepath):
                raise FileNotFoundError(f"File not found: {filepath}")
            if validate_images:
                with open(filepath, "rb") as f:
                    header = f.read(_MAX_SIGNATURE_LEN)
                self._validate_image_content(filepath, header)

        filenames = [os.path.basename(fp) for fp in filepaths]

        # Step 2: Initiate upload (get signed URLs for each file)
        initiate_result = self._initiate_file_upload(
            cell_instance_id, name, filenames, notes=notes
        )

        # Step 3: Upload files in parallel
        def _upload_one(upload_info: Any, filepath: str) -> None:
            ext = os.path.splitext(filepath)[1].lstrip(".").lower()
            content_type = self._IMAGE_MIME_TYPES.get(ext, "application/octet-stream")
            size_bytes = os.path.getsize(filepath)
            with open(filepath, "rb") as f:
                self._upload_upload_target(
                    upload_info,
                    f,
                    size_bytes,
                    content_type=content_type,
                    max_concurrency=ATTACHMENT_MAX_CONCURRENCY,
                )

        with ThreadPoolExecutor(
            max_workers=min(len(initiate_result.uploads), ATTACHMENT_POOL_WORKERS)
        ) as pool:
            futures = [
                pool.submit(_upload_one, info, fp)
                for info, fp in zip(initiate_result.uploads, filepaths, strict=True)
            ]
            for future in futures:
                future.result()  # raises on first failure

        # Step 4: Confirm upload (creates DB record)
        return self._confirm_upload(
            measurement_id=initiate_result.measurement_id,
            cell_instance_id=cell_instance_id,
            measurement_data=_build_measurement_payload(
                name,
                notes=notes,
                protocol=protocol,
                start_time=start_time,
                end_time=end_time,
                test_setup=test_setup,
                tags=tags,
            ),
            measurement_type=MeasurementType.file,
            filenames=filenames,
        )

    def list_files(self, measurement_id: str) -> list[str]:
        """List filenames in a file-type measurement.

        Parameters
        ----------
        measurement_id : str
            The ID of a file-type cell measurement.

        Returns
        -------
        list[str]
            Filenames stored in the measurement.

        Raises
        ------
        IonworksError
            If the measurement is not a file type or does not exist.
        """
        endpoint = f"/cell_measurements/{measurement_id}/files"
        response_data = self.client.get(endpoint)
        return response_data["filenames"]

    def download_files(
        self,
        measurement_id: str,
        use_cache: bool = True,
        filenames: list[str] | None = None,
    ) -> dict[str, bytes]:
        """Download files for a file-type measurement.

        When ``filenames`` is provided the ``list_files`` round-trip is
        skipped, which avoids the slow storage-listing endpoint.  Use this
        when you already know the filenames (e.g. from a previous
        ``list_files`` call or from the upload response).

        Parameters
        ----------
        measurement_id : str
            The ID of a file-type cell measurement.
        use_cache : bool, optional
            If True (default), check the local file cache before downloading
            and store results for future use.
        filenames : list[str] | None, optional
            Explicit list of filenames to download.  When provided, the
            ``GET /cell_measurements/{id}/files`` listing call is skipped.

        Returns
        -------
        dict[str, bytes]
            Mapping of filename to file content bytes.

        Raises
        ------
        IonworksError
            If the measurement is not a file type, does not exist, or a
            download fails.
        """
        if use_cache:
            cached = _load_from_cache(measurement_id)
            if cached is not None and "files" in cached:
                return cached["files"]

        if filenames is None:
            filenames = self.list_files(measurement_id)
        if not filenames:
            return {}

        def _download_one(filename: str) -> tuple[str, bytes]:
            return filename, self.get_file(measurement_id, filename)

        with ThreadPoolExecutor(max_workers=min(len(filenames), 4)) as pool:
            results = list(pool.map(_download_one, filenames))

        result = dict(results)

        if use_cache:
            _save_to_cache(measurement_id, {"files": result})

        return result

    def get_file(
        self,
        measurement_id: str,
        filename: str,
    ) -> bytes:
        """Download a single file from a file-type measurement.

        This is a convenience wrapper that fetches one file directly without
        any listing call, making it the fastest way to retrieve a known file.

        Parameters
        ----------
        measurement_id : str
            The ID of a file-type cell measurement.
        filename : str
            Name of the file to download.

        Returns
        -------
        bytes
            Raw file content.

        Raises
        ------
        IonworksError
            If the measurement or file does not exist.
        """
        return self.client.request_raw(
            "GET",
            f"/cell_measurements/{measurement_id}/files/{filename}",
        )

    def _initiate_file_upload(
        self,
        cell_instance_id: str,
        name: str,
        filenames: list[str],
        notes: str | None = None,
    ) -> InitiateUploadResponse:
        """Initiate a signed URL upload for files.

        Parameters
        ----------
        cell_instance_id : str
            The ID of the cell instance.
        name : str
            Name for the new measurement.
        filenames : list[str]
            List of filenames to upload.
        notes : str | None
            Optional notes for the measurement.

        Returns
        -------
        InitiateUploadResponse
            Response containing measurement_id and signed URL info per file.
        """
        endpoint = (
            f"/cell_instances/{cell_instance_id}/cell_measurements/initiate-upload"
        )
        payload: dict[str, Any] = {
            "measurement": _build_measurement_payload(name, notes=notes),
            "measurement_type": "file",
            "filenames": filenames,
        }
        response_data = self.client.post(endpoint, payload)
        return InitiateUploadResponse(**response_data)
