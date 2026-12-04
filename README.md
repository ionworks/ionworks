# ionworks

> **This is a read-only mirror.** The source of truth is a private repo.

The Python package for the [Ionworks](https://ionworks.com) platform.

```bash
pip install ionworks
```

```python
import ionworks as iw

client = iw.api.Client()  # the saved login, or IONWORKS_API_KEY
```

| Subpackage | Contents |
|---|---|
| `ionworks.api` | Client for the Ionworks API |
| `ionworks.pipeline` | Pydantic schemas for building pipeline configurations |
| `ionworks.data` | Reading, transforming and loading battery cycling data |
| `ionworks.pybamm` | PyBaMM, with `Simulation.solve` running on Ionworks compute |
| `ionworks.util` | Shared utilities |
| `ionworks.pybamm` | PyBaMM, with `Simulation.solve` running on Ionworks (beta) |

Each subpackage loads on first use, so `import ionworks` on its own is light.

## Configuration

| Variable | Required | Default | Description |
|---|---|---|---|
| `IONWORKS_API_KEY` | Unless logged in | — | API key from [account settings](https://app.ionworks.com/account) |
| `IONWORKS_API_URL` | No | `https://api.ionworks.com` | API base URL |
| `IONWORKS_PROJECT_ID` | For project-scoped calls | — | Default `project_id` for the client, from your project settings page |

## Logging in

```bash
ionworks login      # sign in through the browser; saves an API key and project
ionworks whoami     # show the account, organization, project and key in use
ionworks logout     # revoke the saved key and delete it
ionworks skills install   # install the Ionworks agent skills (also: update, list)
```

`ionworks login` opens the web app, where you choose an organization and project. The
key is kept in the system keychain when one is available, otherwise in
`~/.config/ionworks/credentials.json` (mode 0600; `%APPDATA%\ionworks` on Windows).
Over SSH, or with `--no-browser`, it prints a URL and asks you to paste the code shown.
Use `--profile NAME` (or `IONWORKS_PROFILE`) to keep several logins. Machines you have
signed in from are listed, and can be revoked, on your account page.

An explicit argument always wins, then the environment variables above, then the
saved login.

The client does not load `.env` files itself. Call `dotenv.load_dotenv()` before
creating the client if your variables live in one.

## Running PyBaMM on Ionworks

Change one import, and each `solve` runs on Ionworks and is saved to your project:

```python
import ionworks.pybamm as pybamm

sim = pybamm.Simulation(pybamm.lithium_ion.SPM())
sol = sim.solve([0, 3600], initial_soc=1)  # prints the run's link
sim.plot()
```

See the [`ionworks.pybamm` guide](https://packages.docs.ionworks.com/ionworks/pybamm/)
for what runs remotely, long runs and sweeps.

## Documentation

- API reference: [packages.docs.ionworks.com/ionworks](https://packages.docs.ionworks.com/ionworks/)
- Guides and tutorials: [docs.ionworks.com](https://docs.ionworks.com)
- [Changelog](./CHANGELOG.md)

## Upgrading

`ionworks` replaces `ionworks-api`, `ionworksdata`, `ionworks-schema` and `iwutil`,
and cannot be installed in the same environment as `ionworks-api`. See the
[migration guide](https://packages.docs.ionworks.com/ionworks/migration.html).
