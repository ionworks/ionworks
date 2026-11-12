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
