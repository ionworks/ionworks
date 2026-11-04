"""The cycle-cumulative capacity and energy columns a stored time series carries.

The server adds them to an upload that lacks them, by rewriting it after the upload.
Adding them here first spares that rewrite. The values match
``ionworks.data.transform.get_cycle_cumulative``, which ``ionworks.api`` does not import.
"""

from __future__ import annotations

import polars as pl

#: Each cycle-cumulative column, keyed to the per-step column it re-accumulates.
CYCLE_COLUMN_SOURCES = {
    f"Cycle {kind.lower()} {quantity} [{unit}]": f"{kind} {quantity} [{unit}]"
    for kind in ("Discharge", "Charge")
    for quantity, unit in (("capacity", "A.h"), ("energy", "W.h"))
}


def cycle_cumulative(data: pl.DataFrame, column: str) -> pl.Series:
    """Re-accumulate a per-step running quantity so it resets per cycle instead.

    Each row gains the final value of every earlier step in its cycle. A step belongs
    to the cycle it starts in, and null or NaN rows contribute nothing to later steps.

    Parameters
    ----------
    data : pl.DataFrame
        Time series with "Step count", "Cycle count" and ``column``.
    column : str
        The per-step running column to re-accumulate, e.g. "Discharge capacity [A.h]".

    Returns
    -------
    pl.Series
        The cycle-cumulative values, one per row of ``data``, named ``column``.
    """
    # Contiguous runs, not ids: a repeated step id must not merge distant rows.
    rows = data.select(
        pl.col(column),
        pl.col("Step count").rle_id().alias("_step"),
        pl.col("Cycle count"),
    )
    step_ends = (
        rows.group_by("_step", maintain_order=True)
        .agg(
            pl.col("Cycle count").first().alias("_cycle"),
            pl.col(column)
            .fill_nan(None)
            .drop_nulls()
            .last()
            .fill_null(0.0)
            .alias("_end"),
        )
        .with_columns(pl.col("_cycle").rle_id())
        .with_columns(
            (pl.col("_end").cum_sum().over("_cycle") - pl.col("_end")).alias("_offset")
        )
        .select("_step", "_offset")
    )
    return (
        rows.join(step_ends, on="_step", how="left", maintain_order="left")
        .select((pl.col(column) + pl.col("_offset")).alias(column))
        .to_series()
    )


def with_missing_cycle_columns(data: pl.DataFrame) -> pl.DataFrame:
    """``data`` with each cycle column it has the sources for but lacks.

    Columns already present are kept as given.

    Parameters
    ----------
    data : pl.DataFrame
        A measurement time series.

    Returns
    -------
    pl.DataFrame
        ``data`` with the missing columns added; ``data`` itself when none can be,
        including when it has no "Step count" or "Cycle count".
    """
    if "Step count" not in data.columns or "Cycle count" not in data.columns:
        return data
    missing = [
        name
        for name, source in CYCLE_COLUMN_SOURCES.items()
        if source in data.columns and name not in data.columns
    ]
    if not missing:
        return data
    return data.with_columns(
        cycle_cumulative(data, CYCLE_COLUMN_SOURCES[name]).alias(name)
        for name in missing
    )
