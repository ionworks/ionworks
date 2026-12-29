"""Schema for Validation pipeline element."""

from typing import Annotated

from pydantic import AfterValidator, Field

from .base import BaseSchema
from .objective_functions.objective_functions import (
    MAE,
    MSE,
    RMSE,
    SSE,
    ChiSquare,
    Max,
    Wasserstein,
)
from .objectives.objectives import ObjectiveUnion

_SummaryStat = RMSE | MAE | Max | MSE | SSE | ChiSquare | Wasserstein
_SUMMARY_STAT_FIELDS = {
    "type",
    "normalization",
    "nan_values",
    "variable_standard_deviations",
}


def _check_summary_stat(stat: _SummaryStat) -> _SummaryStat:
    """Reject weights and scoping, which a per-variable statistic has no use for."""
    unsupported = [
        field
        for field, value in stat
        if value is not None and field not in _SUMMARY_STAT_FIELDS
    ]
    if unsupported:
        raise ValueError(
            f"Summary statistic {stat.type} was given {unsupported}, but summary "
            "statistics are reported per variable and unweighted. Remove these "
            "arguments."
        )
    return stat


_SummaryStatLike = Annotated[
    _SummaryStat, Field(discriminator="type"), AfterValidator(_check_summary_stat)
]


class Validation(BaseSchema):
    """Check a fitted model against held-out experimental data.

    A ``Validation`` step takes the parameters produced earlier in the
    pipeline, simulates the experiments listed in ``objectives``, and
    compares those simulations to the measured data. The result tells
    you how well the model generalises beyond the data you fit on.

    Each ``objective`` describes one comparison (e.g. "current vs.
    time for this discharge"). The ``summary_stats`` list controls
    which scalar error metrics — RMSE, MAE, max error, … — get
    reported alongside the full time-series comparison.

    Parameters
    ----------
    objectives : dict of name to objective or dict
        One entry per experiment you want to compare against. The key
        is a human-readable label (used in the report); the value is
        the objective describing what to simulate and what to compare.
    summary_stats : list[Cost | dict], optional
        Which scalar error metrics to report (e.g. ``RMSE()``,
        ``MAE()``, ``Max()``) for each fitting objective. If you leave
        this unset, RMSE, MAE and max error are reported if every
        objective is a fitting objective; if any is a design objective
        there is no default, and the fitting objectives report none. A
        design objective always reports its own metrics instead. Each entry
        is an ``RMSE``, ``MAE``, ``Max``, ``MSE``, ``SSE``, ``ChiSquare``
        or ``Wasserstein``, reported per variable and unweighted. It is in
        the variable's units, e.g. ``"RMSE [mV] (Voltage [V])"``, or their
        square for ``MSE`` and ``SSE``, unless it sets ``normalization``,
        when it is divided by the quantity its label names, e.g.
        ``"RMSE [normalized by mean] (Voltage [V])"``. A fitting cost's
        default normalization of ``"mean"`` does not apply. ``ChiSquare``
        has no unit, and has no value for a variable without a standard
        deviation: ``None`` in results fetched from the API, NaN when run
        locally.

    Examples
    --------
    >>> obj1 = iw.pipeline.objectives.CurrentDriven(
    ...     data_input="path/to/cycle_1C.csv", options={"model": "SPM"}
    ... )
    >>> obj2 = iw.pipeline.objectives.CurrentDriven(
    ...     data_input="path/to/cycle_C2.csv", options={"model": "SPM"}
    ... )
    >>> val = iw.pipeline.Validation(
    ...     objectives={"1C": obj1, "C/2": obj2},
    ...     summary_stats=[iw.pipeline.costs.RMSE(), iw.pipeline.costs.MAE()],
    ... )
    >>> config = iw.pipeline.Pipeline({"validate": val}).to_config()
    >>> # then submit `config` via ionworks.api
    """

    objectives: dict[str, ObjectiveUnion] = Field(
        ...,
        description=(
            "One entry per experiment you want to validate against. "
            "The key is the label that appears in the validation "
            "report; the value is an ``iw.pipeline.objectives.*`` instance "
            "(e.g. ``CurrentDriven``, ``MSMRHalfCell``) describing "
            "what to simulate and which measured curve to compare to."
        ),
    )
    summary_stats: list[_SummaryStatLike] | None = Field(
        default=None,
        description=(
            "Scalar error metrics (e.g. ``RMSE()``, ``MAE()``, "
            "``Max()``) to report alongside the time-series comparison. "
            "Leave unset to report RMSE, MAE and max error if every objective is a "
            "fitting objective; if any is a design objective there is no default, "
            "and the fitting objectives report none. A design objective always "
            "reports its own metrics instead. Each entry is an ``RMSE``, ``MAE``, "
            "``Max``, ``MSE``, ``SSE``, ``ChiSquare`` or ``Wasserstein``, reported per variable and "
            "unweighted. It is in the variable's units, or their square for "
            "``MSE`` and ``SSE``, unless it sets ``normalization``, when it is "
            "divided by the quantity its label names. A fitting cost's default "
            'normalization of ``"mean"`` does not apply. ``ChiSquare`` has no '
            "unit, and has no value for a variable without a standard deviation: "
            "``None`` in results fetched from the API, NaN when run locally."
        ),
    )

    def __init__(
        self,
        objectives: dict[str, ObjectiveUnion],
        summary_stats: list[_SummaryStatLike] | None = None,
    ):
        super().__init__(objectives=objectives, summary_stats=summary_stats)
