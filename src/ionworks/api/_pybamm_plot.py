"""``pybamm.QuickPlot`` and ``pybamm.dynamic_plot``, taking remote solutions too.

``ionworks.pybamm`` exports both; they live here so a remote solution's ``plot`` can
use them, and pybamm is imported only when one is first used.
"""

from functools import cache
from types import SimpleNamespace
from typing import Any

from .pybamm_solution import _Readable


@cache
def quick_plot_class() -> type:
    """``pybamm.QuickPlot``, which also takes solutions run on Ionworks.

    Returns
    -------
    type
        The ``QuickPlot`` subclass ``ionworks.pybamm`` exports.
    """
    import pybamm

    class QuickPlot(pybamm.QuickPlot):
        """``pybamm.QuickPlot``, which also takes solutions run on Ionworks.

        pybamm's accepts only ``pybamm.Solution`` and ``pybamm.Simulation``. Past that
        check it reads each solution's times, model and variables, which a remote
        solution serves under pybamm's names, so only the check differs. Remote
        variables are interpolated linearly between the solution's times, so none are
        added between them. Arguments are pybamm's.
        """

        @staticmethod
        def preprocess_solutions(solutions: Any) -> list[Any]:
            """Each solution, or simulation's solution, in the form ``QuickPlot`` reads.

            Parameters
            ----------
            solutions : solution, simulation, or list of them
                ``pybamm.Solution``, ``ionworks.pybamm`` remote solutions, or
                simulations holding either.

            Returns
            -------
            list
                The solutions.

            Raises
            ------
            TypeError
                If a solution is of another kind, or there are none.
            """
            if not isinstance(solutions, list | tuple):
                solutions = [solutions]
            if not solutions:
                raise TypeError("QuickPlot requires at least 1 solution or simulation.")
            prepared = []
            for one in solutions:
                if isinstance(one, pybamm.BaseSimulation):
                    one = one.solution
                if isinstance(one, _Readable):
                    prepared.append(_Plottable(one))
                elif isinstance(one, pybamm.Solution):
                    prepared.append(one)
                else:
                    raise TypeError(
                        "Solutions must be 'pybamm.Solution' or 'pybamm.Simulation' "
                        "or list"
                    )
            return prepared

    QuickPlot.__module__ = "ionworks.pybamm"
    QuickPlot.__qualname__ = "QuickPlot"
    return QuickPlot


def dynamic_plot(*args: Any, **kwargs: Any) -> Any:
    """``pybamm.dynamic_plot``, which also takes solutions run on Ionworks.

    Builds a ``QuickPlot`` and calls its ``dynamic_plot``; ``show_plot`` goes to that
    call. ``backend="vtk"`` is pybamm's own, for local solutions only.

    Returns
    -------
    pybamm.QuickPlot or pybamm.VTKQuickPlot
        The plot.
    """
    if kwargs.get("backend", "matplotlib") != "matplotlib":
        import pybamm

        return pybamm.dynamic_plot(*args, **kwargs)
    kwargs.pop("backend", None)
    show_plot = kwargs.pop("show_plot", True)
    plot = quick_plot_class()(*args, **kwargs)
    plot.dynamic_plot(show_plot)
    return plot


class _Plottable:
    """A remote solution with the attributes ``QuickPlot`` reads off a solution."""

    #: Remote variables interpolate linearly between the solution's times.
    hermite_interpolation = False
    t_additive = None

    def __init__(self, solution: _Readable) -> None:
        self._solution = solution
        self.sub_solutions = [self]
        model = solution._root._model
        if model is None:
            model = SimpleNamespace(
                name=f"Ionworks simulation {solution._root.simulation_id}",
                # QuickPlot refuses a model with no variables.
                variables={"Time [s]": None},
                default_quick_plot_variables=["Voltage [V]", "Current [A]"],
            )
        self.all_models = [model]

    @property
    def t(self) -> Any:
        return self._solution.t

    def __getitem__(self, name: str) -> Any:
        return self._solution[name]

    def _build_missing(self, names: list[str]) -> None:
        self._solution._build_missing(names)
