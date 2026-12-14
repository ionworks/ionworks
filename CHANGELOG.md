# Changelog — ionworks

All notable changes to this package are documented here. The format
is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this package follows [Semantic Versioning](https://semver.org/).

Release notes for the packages `ionworks` replaces are kept in the docs:
[ionworks-api](https://packages.docs.ionworks.com/ionworks/history/ionworks-api.html),
[ionworks-schema](https://packages.docs.ionworks.com/ionworks/history/ionworks-schema.html),
[ionworksdata](https://packages.docs.ionworks.com/ionworks/history/ionworksdata.html),
[iwutil](https://packages.docs.ionworks.com/ionworks/history/iwutil.html).

<!-- New release sections are prepended below by the release-packages skill. -->

## [0.10.0] - 2026-12-14

### Added
- `ionworks.pybamm` runs any battery model with `Current [A]` and `Voltage [V]`, such as sodium-ion and lead-acid, which were refused; one pybamm sets no SOC for starts from its parameter values and refuses `initial_soc` (#3166)
- `ionworks.pybamm` runs a plain solve under the `voltage`, `power` and `resistance` operating modes, their differential and explicit forms, and time-varying controls, which were refused; `"CCCV"` is still refused (#3167)
- `client.dashboard.compare_simulations_with_measurements(...)` puts simulations and measurements on one dashboard plot and returns a `SentPlot` (#3049)
- `IonworksError.correlation_id` holds the failed request's `x-correlation-id`, which the error's text also quotes (#3093)

### Fixed
- A handled HTTP error no longer prints a stray `x-correlation-id` line (#3093)

## [0.9.0] - 2026-12-10

### Breaking changes
- `CurrentDriven`, `CalendarAgeing`, `CycleAgeing` and `EIS` name a stored model with `options={"model_id": ...}`; `parameterized_model_id` now raises, so pass the parameterized model's `model_id` field instead (#3149)

### Added
- `ionworks.pybamm` runs a `pybamm.equivalent_circuit.Thevenin` model with a `pybamm.Experiment`, which was refused (#3162)
- `ionworks.pybamm` runs an edited or subclassed `Thevenin` model by uploading it whole, which was refused (#3168)
- Templates fit a parameter separately per measurement: `m.parameter(name)` inside `S.each`, and `S.per_item(measurement, parameter)` in the fit's `parameters` (#3120)

### Changed
- An objective given both `model` and `model_id` is rejected when it is built (#3149)

## [0.8.0] - 2026-12-09

### Added
- Pipeline templates: mark values to fill in a pipeline with `ionworks.pipeline.Slot` (`Scalar`, `Measurement`, `Model`, `Pipeline`, `CellSpec`, `each`) and store it with `client.pipeline_template`; anyone in the project can then run it from Studio (#2176)
- `DEOptions(steady_state=...)` replaces population members as results arrive; on by default, and `False` waits for whole generations, which a seed reproduces exactly (#3044)
- `ionworks.pybamm` runs pybamm's `CustomTermination`, `CustomStepExplicit` and `CustomStepImplicit`, which were refused (#3037)

### Changed
- `ionworks.pybamm` runs stop at the model's own events, as a local solve does; an experiment widens the voltage cut-offs by 1 V, as pybamm does, and the dropped-events warning is gone (#3113)
- `sol.termination`, and each cycle's and step's, is worded as pybamm words it (#3113)
- Requires `pybamm>=26.12.0.0`; `RemoteSolution` evaluates particle variables on pybamm 26.12's polynomial particle mesh rather than interpolating linearly (#3148)

### Fixed
- A padding rest before a scheduled step is folded into the step before it, as pybamm does, so `cycle.steps` and their terminations match a local solve (#3147)

## [0.7.0] - 2026-12-03

### Breaking changes
- `ionworks.pybamm` runs store their output variables, not solver states, by default; list others in the solver's `output_variables` or call `configure(outputs_only=False)` (#3001)
- `RemoteSolution.plot` and `BatchStudy.plot` take pybamm's `show_plot` instead of `show` (#3006)
- `LFP - Verbrugge 2017` library parameters, and its seeded "MSMR parameters" dataset columns, are keyed `Positive electrode host site …` instead of `Negative …`; values unchanged. Old names raise `KeyError` (library) or `ValueError` (`material_property_dataset.to_prior`) (#2859)

### Added
- `ionworks.pybamm.configure(study=...)` files later remote runs in a study, by name or id; `client.simulation.submit` and `submit_batch` take `study_id` (#3012)
- `RemoteSolution.cancel()` stops a remote run and returns False if it had already finished (#3013)
- `ionworks.pybamm` runs custom 3D models, carrying their geometry, meshes and voltage cut-offs (#2952)
- `ionworks.pybamm` runs a model whose events were set to `[]` (#3017)
- `ionworks.pybamm` runs plain solves of an unedited `pybamm.equivalent_circuit.Thevenin` model (#3018)
- `Simulation.plot` plots a remote solution (#3006)
- `plot_voltage_components` works on a remote simulation or solution (#3040)
- `RemoteSolution` reads spatial variables such as electrolyte and particle concentrations, with pybamm's `entries` axis order and `t=`, `x=`, `r=` interpolation (#3035)
- `ionworks.pybamm.QuickPlot` and `dynamic_plot` take remote solutions; `client.simulation.spatial_variable` reads a variable on a 1D or 2D mesh at given times (#3035)
- `cell_measurement.complete` and `reopen` mark a run finished or open again; measurements have a read-only `data_end_at` (#2830)

### Changed
- `solve` prints each run's link, `repr(sol)` shows it, and a timed-out read says the run keeps going; `configure(verbose=False)` stops the printing (#3006)
- Lead-acid and sodium-ion models, edited ECMs and ECMs with an experiment raise `NotImplementedError` before submitting (#3018)
- Custom steps, resistance steps, `skip_ok=False` and remote `Simulation.step` raise `NotImplementedError` before submitting (#3040)
- Model stop events other than voltage cut-offs raise a `UserWarning`, since remote runs drop them (#3040)
- `sim.set_initial_state(...)` before `solve()` starts the remote run from those values, as in pybamm (#3040)
- Runs on one channel may overlap; a later run completes the earlier one, and a completed run still accepts `extend` (#2830)
- `sim.plot()`, `sol.plot()` and `BatchStudy.plot()` on remote solutions return pybamm's `QuickPlot`, with its time slider and spatial profiles; `create_gif` works on them (#3035)
- `RemoteSolution.summary_variables` reads the run's stored per-cycle table instead of its whole time series, and a linked batch fetches every finished run's at once (#3059)
- Requires `pybamm>=26.11.0.1` (#2952)

### Fixed
- A remote solver failure raises `ionworks.pybamm.RemoteSolverError`, a subclass of both `IonworksError` and `pybamm.SolverError` (#3016)
- `Discharge energy [W.h]` and the throughput variables are run-long, matching pybamm, instead of per-step (#2929)
- Step temperatures in an experiment no longer add extra steps to a remote run (#3015)
- A `BatchStudy` over several models with a new experiment no longer fails with a 409, and a failed group keeps the other groups' runs (#3014)
- A solver failure partway through a remote experiment keeps the steps solved before it and warns on first read, as pybamm does, instead of failing the run (#3058)
- `MSMR`, `BasicDFN`, `BasicDFN2D`, `BasicSPM`, `BasicDFNComposite` and `SplitOCVR` run instead of crashing before upload; `Basic3DThermalSPM` raises `NotImplementedError` (#3056)

## [0.6.0] - 2026-12-02

### Added
- `RemoteSolution.get_data_dict`, `save_data` and `data` work on a run, a cycle or a step, with the same keys and formats as a local pybamm solution (#2990)
- `ionworks.pybamm` runs a plain `solve(t_eval)` whose initial temperature differs from the ambient (#2991)
- `ionworks.pybamm` starts half-cell, composite and MSMR solves from the parameter set without `initial_soc`, raising `NotImplementedError` when no SOC reproduces it (#2993)

### Changed
- `ionworks.pybamm` runs come back at the times a local solve records, from each step's `period` or the solve's `t_interp`, so existing runs return a different time grid than 0.5.0's linear resample (#2994)

### Fixed
- `ionworks.pybamm` runs a power step that ends on a voltage, in text and step form (#2992)
- `ionworks.pybamm` compares step voltage cut-offs with the battery voltage when cells are connected in series, as pybamm does (#3003)
- `ionworks.pybamm` accepts a start voltage such as `initial_soc="4.0 V"` (#3007)
- `DataLoader.from_db` loads an OCP measurement (no `Time [s]` column); `cell_measurement.steps`, `Navigator.steps` and `detail()` give `None` steps for it; older releases raise a polars `ComputeError` (#2895)
- On Windows, saving a login retries when the lock file is refused (`ACCESS_DENIED`), and raises that `PermissionError` rather than a busy-lock `TimeoutError` if it never succeeds (#2846)

## [0.5.0] - 2026-11-30

### Added
- `force_rerun` on `client.simulation.submit`, `submit_batch`, `ProtocolSimulationBatchRequest` and `ionworks.pybamm.configure` solves again instead of reusing an identical run in the project, restarting it under the same id (#2972)
- `outputs_only` on `ProtocolSimulationBatchRequest` keeps only the run's output variables (default time series, `extra_variables`, what metrics read) instead of solver states; a variable not kept cannot be read later (#2949)
- `ionworks.pybamm` experiments run with a different recording `period` on each step, except alongside scheduled steps; `RemoteSolution` and `client.simulation.solution` take `period` as one list per cycle (#2972)

### Changed
- `ionworks.pybamm` solutions submitted together share one status poll and, read in order, download the next finished runs in the background; only the time series is fetched, one request per run instead of five (#2976)
- `RemoteSolution["Discharge capacity [A.h]"]` reads the run's continuous `Capacity [A.h]` from the server instead of rebuilding it from per-step totals (#2972)
- Requires `pydantic>=2.14.4` (#2986)

### Fixed
- A step skipped at its start no longer adds a duplicate point to `ionworks.pybamm` solution times; as in pybamm, a cycle of only that step is left out of `cycles` (#2972)

## [0.4.0] - 2026-11-27

### Breaking changes
- `iw.pipeline.objectives.Pulse` and `Resistance` raise on construction, and `PulseOptions` and `ResistanceOptions` are removed; fit pulse and GITT data with `CurrentDriven` instead (#2727)
- Requires `pybamm>=26.11.0.0` (was 26.9.0.0), the release Ionworks now runs (#2925)

### Added
- `ionworks.pybamm` solves without `initial_soc`, starting from the parameter set's initial concentrations as a local pybamm solve does; half-cell, composite and MSMR models still need it (#2964)
- `ionworks.pybamm` solves accept `direction="charge"` or `"discharge"`, which sets the starting hysteresis branch alongside `initial_soc`, as in pybamm (#2964)
- `sol.cycles[i]` and `sol.cycles[i].steps[j]` on `ionworks.pybamm` solutions, as in pybamm; `client.simulation.solution(id)` takes `experiment=False` for a run without one (#2959)
- `sol.summary_variables` on `ionworks.pybamm` solutions, eSOH variables included, and `calc_esoh` on `ionworks.pybamm` solves, `submit` and `submit_batch` (#2963)
- `save_at_cycles` on `ionworks.pybamm` solves, `submit` and `submit_batch` keeps the cycles pybamm would keep; the server still runs every cycle (#2965)
- `ionworks.pybamm` runs drive cycles: array-built current and power steps in an experiment, and a plain solve under an interpolated `"Current function [A]"` (#2921)
- `ionworks.pybamm` runs experiments with a time `termination` (e.g. `"10 hours"`) and no profile steps; capacity terminations still raise, now saying why (#2921)
- `ionworks.pybamm` runs voltage terminations (`termination="2.5 V"`, alone or with a time limit), checked against each cycle's minimum voltage as pybamm does (#2970)
- `ionworks.pybamm` runs step temperatures, an experiment-wide temperature, and an initial temperature that differs from the ambient (#2970)
- `ionworks.pybamm` runs scheduled steps (`start_time`), except in an experiment with a profile step (#2970)
- `DataLoader.initial_direction` (`"charge"`, `"discharge"` or `None`, from the last step before the window that moved charge) and `DataLoader.initial_temperature` (#2873)
- `ElectrodeBalancingOptions.voltage_limits` (`"voltage limits"`) drops points outside a voltage window before fitting, as `OCPHalfCell` and `MSMRHalfCell` do (#2860)
- `client.parameterized_model.create_version(..., model_id=...)` gives a new version another base model of the same PyBaMM class, e.g. a lumped-thermal DFN (#2923)
- `simulation.get_statuses` takes `deadline`, a `time.monotonic()` value after which a failed status request is not retried (#2957)

### Changed
- A remote `ionworks.pybamm` solve accepts any patch of the server's pybamm release (e.g. any `26.11.*`), not only its exact version; the error names the release to install (#2958)
- A batch of `ionworks.pybamm` runs larger than the account's concurrent-simulation limit goes out in groups of that size instead of being refused (#2960)
- Waiting for several simulations asks for their statuses in one request per poll (100 ids each, up to 8 at once), not one request per simulation (#2957)
- `wait_for_completion` trusts a completed status and reads only the full record, halving the requests to collect a finished batch; a completed run without `storage_folder` no longer waits out the timeout (#2957)

### Fixed
- A POST that only reads, such as a status lookup or a validation, is retried after a 5xx answer or a read timeout, as a GET is, so one failed status request no longer ends a wait (#2957)

## [0.3.0] - 2026-11-18

### Breaking changes
- With no key or token set, `Client()` now uses the login saved by `ionworks login` instead of raising; `client.credential_source` says which was used (#2581)

### Added
- `ionworks login` signs in through the browser (or `--no-browser` to paste a code) and saves a per-machine API key in the OS keychain, falling back to a 0600 file; `ionworks logout` revokes it and `ionworks whoami` shows the saved login (#2581)
- `sim.solve(t_eval, inputs=[{...}, ...], initial_soc=...)` in `ionworks.pybamm` returns one solution per inputs dict, sent as one batch request (#2792)
- `ionworks.pybamm.BatchStudy` takes `pybamm.BatchStudy`'s arguments, submits every run at once, and overlays them with `plot()` (#2792)
- `client.simulation.submit_batch` sends runs sharing a model, parameters and protocol as one batch request, and takes a list of `inputs` (#2792)

### Changed
- `ionworks.pybamm` solves in the project chosen at `ionworks login` when `IONWORKS_PROJECT_ID` is unset, and a first remote solve with no credentials opens the same browser login instead of failing, outside CI (#2865)
- `ionworks login` waits 15 minutes for the browser (was 5), so a new user can sign up and confirm their email first; the page it shows afterwards now matches the web app (#2865)
- Waiting for a simulation polls its summary instead of the full record plus its job, and `get_result` and `urls.simulation` read the summary too, so a `ionworks.pybamm` solve no longer downloads the resolved parameters on every poll (#2876)
- POST and PATCH wait at least 70 s for a response (was 10 s), so a sweep of about 90 simulations no longer times out; an unanswered write says it may have applied. Read-only POSTs keep 10 s (#2888)
- `DataFit` docs state that `priors` add regularizer terms only; every parameter to fit must be listed in `parameters` (#2735)

### Fixed
- Reading a variable a `RemoteSolution` did not store no longer fails with "still not available" just after it is evaluated (#2792)
- A Maccor export's start time takes its time of day from the first data row, not midnight (#2723)

## [0.2.0] - 2026-11-12

### Breaking changes
- `iw.pipeline.SimplePipeline` and `client.simple_pipeline` are removed; use `iw.pipeline.Pipeline` with `client.pipeline`, whose methods have the same names (see the [migration guide](https://docs.ionworks.com/build/parameterize/api#migrating-to-pipeline)) (#2327)
- `BaseResults.explain_no_plots` is removed; only SimplePipeline used it (#2327)
- `Analysis` and `MaterialPropertyDataset` no longer have `source_simple_pipeline_id`; a record whose only source was a SimplePipeline names it in `source_label` instead (#2327)

### Changed
- `client.study.list()` sorts by `order_by` (`name`, `created_at` or `updated_at`) and `order` (`asc` or `desc`), which were ignored before; any other value is now rejected with a 422 (#2663)

### Added
- `operating_limit` in a `client.simulation.protocol` config runs the protocol at the limit of one input, found by bisection: `iw.api.PeakPowerSpec` for peak power, or `iw.api.OperatingLimitSpec` for any input under variable bounds (#2786)
- `iw.pipeline.parameter_estimators.Bisection` (and `AskTellOptimizer(method="Bisection")` with `BisectionOptions`) minimizes one bounded parameter by bisecting its feasibility boundary, e.g. the largest power held before a voltage limit (#2799)
- `experiment_parameters` accepts `"Initial hysteresis state"`, from -1 (after a discharge) through 0 to 1 (after a charge), for models with hysteresis; it is rejected for a model without (#2728)
- Authentication failures raise subclasses of `iw.api.AuthenticationError`: `MissingCredentialsError`, `InvalidTokenError`, `InvalidApiKeyError` and `ApiKeyExpiredError`, whose `expires_at` says when the key expired. New API keys expire after one year (#1445)
- A failed or canceled job raises an `IonworksError` with `error_code` `"JOB_FAILED"` whose `data["detail"]` carries the failure's `job_error_code` and `job_error` (#2480)
- `import ionworks.pybamm as pybamm` is PyBaMM with `Simulation.solve` running on Ionworks: it returns a lazy `RemoteSolution` read like a `pybamm.Solution`, and `IONWORKS_PYBAMM_LOCAL=1` or `ionworks.pybamm.configure(local=True)` solves locally instead (#2450)
- `client.simulation.submit(sim, initial_soc=...)` runs a `pybamm.Simulation` on Ionworks, sending its model, parameters, experiment and numerics (`solver`, `var_pts`, `submesh_types`, `spatial_methods`, `discretisation_kwargs`) as data (#2450)
- `client.simulation.submit_batch([...], initial_soc=...)` submits a sweep concurrently, and `client.simulation.solution(simulation_id)` rebuilds a run's `RemoteSolution` in another session (#2450)
- Runs that would differ from a local solve, or a pybamm version other than the server's, are refused before submitting (#2450)

### Fixed
- PyBaMM remote discharge capacity now accumulates signed capacity across steps and cycles, staying constant during rest and decreasing during charge (#2450)
- Remote PyBaMM submissions reject changed model events and custom model classes with events before making requests, preventing silently lost stop conditions (#2450)

## 0.1.0

The first release of `ionworks`: one package for working with Ionworks from Python.
It brings `ionworks-api`, `ionworksdata`, `ionworks-schema` and `iwutil` together as
`ionworks.api`, `ionworks.data`, `ionworks.pipeline` and `ionworks.util`, laid out
like the app, so there is one install, one version that keeps every part in step,
and one place for the docs. Starting at 0.x leaves room to refine the API with your
feedback before 1.0.

```python
import ionworks as iw

client = iw.api.Client()
```

### Breaking changes
- `ionworks` replaces `ionworks-api`, `ionworksdata`, `ionworks-schema` and `iwutil`. The [migration guide](https://packages.docs.ionworks.com/ionworks/migration.html) maps every old import, and the `migrate-to-ionworks` skill lets your coding agent apply it (#2679)
- `ionworks` cannot share an environment with `ionworks-api`; `import ionworks` raises an error naming the fix, whichever was installed last, when `ionworks-api` is 0.41.0 or later (#2679)
- Requires Python 3.12 or later; supported on 3.12 to 3.15 (#2679)
