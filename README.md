# ionworks

> **This is a read-only mirror.** The source of truth is a private repo.

The Python package for the [Ionworks](https://ionworks.com) platform.

```bash
pip install ionworks
```

```python
import ionworks as iw

client = iw.api.Client()  # reads IONWORKS_API_KEY from the environment
```

| Subpackage | Contents |
|---|---|
| `ionworks.api` | Client for the Ionworks API |
| `ionworks.pipeline` | Pydantic schemas for building pipeline configurations |
| `ionworks.data` | Reading, transforming and loading battery cycling data |
| `ionworks.util` | Shared utilities |

Each subpackage loads on first use, so `import ionworks` on its own is light.

## Configuration

| Variable | Required | Default | Description |
|---|---|---|---|
| `IONWORKS_API_KEY` | Yes | — | API key from [account settings](https://app.ionworks.com/account) |
| `IONWORKS_API_URL` | No | `https://api.ionworks.com` | API base URL |
| `IONWORKS_PROJECT_ID` | For project-scoped calls | — | Default `project_id` for the client, from your project settings page |

The client does not load `.env` files itself. Call `dotenv.load_dotenv()` before
creating the client if your variables live in one.

## Documentation

- API reference: [packages.docs.ionworks.com/ionworks](https://packages.docs.ionworks.com/ionworks/)
- Guides and tutorials: [docs.ionworks.com](https://docs.ionworks.com)
- [Changelog](./CHANGELOG.md)

## Upgrading

`ionworks` replaces `ionworks-api`, `ionworksdata`, `ionworks-schema` and `iwutil`,
and cannot be installed in the same environment as `ionworks-api`. See the
[migration guide](https://packages.docs.ionworks.com/ionworks/migration.html).
