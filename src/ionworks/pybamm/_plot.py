"""``QuickPlot`` and ``dynamic_plot`` for remote solutions, as pybamm's."""

from ..api._pybamm_plot import dynamic_plot, quick_plot_class

QuickPlot = quick_plot_class()

__all__ = ["QuickPlot", "dynamic_plot"]
