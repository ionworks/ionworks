"""A pybamm.BatchStudy whose runs are submitted to Ionworks as batch requests."""

from itertools import product
from typing import Any

import pybamm

from ._config import is_local
from ._plot import QuickPlot, dynamic_plot
from ._simulation import Simulation, _check_remote_solve, _submit_batch


class BatchStudy(pybamm.BatchStudy):
    """A pybamm.BatchStudy whose ``solve`` submits every run to Ionworks at once.

    Construct it exactly like ``pybamm.BatchStudy``. ``solve`` builds one
    :class:`Simulation` per combination, as pybamm does, and submits them all with
    ``client.simulation.submit_batch``: runs that share a model, parameter values
    and protocol go out as one batch request. Each ``sims[i].solution`` is a
    :class:`~ionworks.RemoteSolution`, returned without waiting.
    """

    def solve(
        self,
        t_eval: Any = None,
        solver: Any = None,
        save_at_cycles: Any = None,
        calc_esoh: bool = True,
        starting_solution: Any = None,
        initial_soc: float | str | None = None,
        t_interp: Any = None,
        **kwargs: Any,
    ) -> None:
        """Submit every run of the study to Ionworks.

        In local mode (``configure(local=True)`` or ``IONWORKS_PYBAMM_LOCAL=1``)
        this is ``pybamm.BatchStudy.solve`` unchanged.

        Parameters
        ----------
        t_eval : array-like, optional
            Required for runs without an experiment, starting at 0.
        solver : pybamm.BaseSolver, optional
            Used by runs the study gives no solver of their own.
        save_at_cycles : int or list of int, optional
            Which cycles each run's solution keeps, as in pybamm.
        t_interp : array-like, optional
            Times to record each run at, as in :meth:`Simulation.solve`.
        starting_solution
            Not supported on Ionworks yet; raises ``NotImplementedError`` when set.
        calc_esoh : bool, optional
            Whether each run's ``summary_variables`` include the eSOH variables, as
            in pybamm. Defaults to True.
        initial_soc : float or str, optional
            Initial state of charge as a fraction between 0 and 1, or a start
            voltage such as ``"4.0 V"``, for every run.
            Omitted, each run starts from its parameter set's initial
            concentrations, as in :meth:`Simulation.solve`.
        **kwargs
            ``inputs`` (one dict for every run) is sent as each run's design
            parameters, and ``direction`` is applied as in
            :meth:`Simulation.solve`; any other argument raises
            ``NotImplementedError``.
        """
        if is_local():
            return super().solve(
                t_eval,
                solver,
                save_at_cycles,
                calc_esoh,
                starting_solution,
                initial_soc,
                t_interp,
                **kwargs,
            )
        inputs = kwargs.pop("inputs", None)
        direction = kwargs.pop("direction", None)
        kwargs.pop("showprogress", None)
        named = {"starting_solution": starting_solution}
        _check_remote_solve(
            "BatchStudy.solve",
            [*kwargs, *(name for name, value in named.items() if value is not None)],
        )
        if isinstance(inputs, list):
            raise NotImplementedError(
                "BatchStudy.solve takes one inputs dict for every run; to sweep "
                "inputs, pass a list to Simulation.solve(inputs=[...])."
            )

        self.sims = self._simulations(solver)
        solutions: list[Any] = []
        try:
            solutions = _submit_batch(
                self.sims,
                t_eval,
                initial_soc,
                inputs,
                calc_esoh=calc_esoh,
                save_at_cycles=save_at_cycles,
                direction=direction,
                t_interp=t_interp,
            )
        except Exception as error:
            # Runs submitted before the failure are billed: keep their solutions.
            solutions = getattr(error, "solutions", [])
            raise
        finally:
            for sim, solution in zip(self.sims, solutions, strict=False):
                sim._solution = solution
        return None

    def _simulations(self, solver: Any) -> list[Simulation]:
        """One :class:`Simulation` per combination, paired as pybamm pairs them."""
        iter_func = product if self.permutations else zip
        columns = []
        for name in self.INPUT_LIST:
            values = getattr(self, name)
            if values:
                columns.append(list(values.values()))
            elif self.permutations:
                columns.append([None])
            else:
                columns.append([None] * len(self.models))
        sims = []
        for (
            model,
            experiment,
            geometry,
            parameter_value,
            submesh_type,
            var_pt,
            spatial_method,
            solver_input,
            output_variable,
            c_rate,
        ) in iter_func(self.models.values(), *columns):
            sims.append(
                Simulation(
                    model,
                    experiment=experiment,
                    geometry=geometry,
                    parameter_values=parameter_value,
                    submesh_types=submesh_type,
                    var_pts=var_pt,
                    spatial_methods=spatial_method,
                    solver=solver if solver_input is None else solver_input,
                    output_variables=output_variable,
                    C_rate=c_rate,
                )
            )
        return sims

    def plot(self, output_variables: list[str] | None = None, **kwargs: Any) -> Any:
        """Plot every run with ``pybamm.QuickPlot``, as ``pybamm.BatchStudy.plot``.

        Remote runs are plotted as local ones are. With ``permutations`` each run is
        labelled ``run 0``, ``run 1``, ..., otherwise by its model's key, unless
        ``labels`` says otherwise.

        Parameters
        ----------
        output_variables : list of str, optional
            Variables to plot. Defaults to the model's default plot variables.
        **kwargs
            ``show_plot`` and the other ``pybamm.QuickPlot`` arguments.

        Returns
        -------
        pybamm.QuickPlot
            The plot.
        """
        if not hasattr(self, "sims"):
            raise ValueError("The simulations have not been solved yet.")
        kwargs.setdefault(
            "labels",
            [f"run {i}" for i in range(len(self.sims))]
            if self.permutations
            else list(self.models),
        )
        self.quick_plot = dynamic_plot(
            self.sims, output_variables=output_variables, **kwargs
        )
        return self.quick_plot

    def create_gif(
        self,
        number_of_images: int = 80,
        duration: float = 0.1,
        output_filename: str = "plot.gif",
    ) -> None:
        """Save the plot over time as a GIF, as ``pybamm.BatchStudy.create_gif``.

        Parameters
        ----------
        number_of_images : int, optional
            Frames in the GIF. Defaults to 80.
        duration : float, optional
            Seconds each frame shows. Defaults to 0.1.
        output_filename : str, optional
            File to write. Defaults to ``plot.gif``.
        """
        if not hasattr(self, "sims"):
            raise ValueError("The simulations have not been solved yet.")
        if self.quick_plot is None:
            self.quick_plot = QuickPlot(self.sims)
        self.quick_plot.create_gif(
            number_of_images=number_of_images,
            duration=duration,
            output_filename=output_filename,
        )
