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
