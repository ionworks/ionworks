"""Credentials saved by ``ionworks login``.

Settings go to ``config.json`` and the key to the OS keychain, falling back to
a 0600 ``credentials.json`` where ``keyring`` has no usable backend. Both live
in :func:`config_dir`. Clients resolve an explicit argument first, then the
``IONWORKS_*`` environment variables, then the profile saved here.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import functools
import json
import os
from pathlib import Path
from secrets import token_hex
import sys
import tempfile
import threading
import time
from typing import Any

__all__ = [
    "DEFAULT_API_URL",
    "StoredCredentials",
    "config_dir",
    "delete_credentials",
    "install_id",
    "load_credentials",
    "resolve_profile",
    "save_credentials",
]

DEFAULT_API_URL = "https://api.ionworks.com"

DEFAULT_PROFILE = "default"

_KEYRING_SERVICE = "ionworks"
_CONFIG_FILE = "config.json"
_CREDENTIALS_FILE = "credentials.json"


@dataclass
class StoredCredentials:
    """One profile's saved login.

    ``api_key`` is the secret; everything else is written to ``config.json``.
    """

    #: Kept out of ``repr`` so a logged or traced object never shows the key.
    api_key: str = field(repr=False)
    api_url: str = DEFAULT_API_URL
    organization_id: str | None = None
    organization_name: str | None = None
    project_id: str | None = None
    project_name: str | None = None
    key_prefix: str | None = None
    key_name: str | None = None
    #: Where the key is kept: ``"keyring"`` or ``"file"``.
    key_store: str = "file"

    def settings(self) -> dict[str, Any]:
        """The non-secret fields, as written to ``config.json``."""
        data = asdict(self)
        data.pop("api_key")
        return data


def config_dir() -> Path:
    """Return the directory holding ``config.json`` and ``credentials.json``."""
    if sys.platform == "win32" and os.environ.get("APPDATA"):
        return Path(os.environ["APPDATA"]) / "ionworks"
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "ionworks"


def resolve_profile(profile: str | None = None) -> str:
    """Return ``profile``, else ``IONWORKS_PROFILE``, else ``"default"``."""
    return profile or os.environ.get("IONWORKS_PROFILE") or DEFAULT_PROFILE


def normalize_api_url(api_url: str) -> str:
    """Strip the trailing slash every endpoint concatenation would double."""
    return api_url.rstrip("/")


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        # Missing or corrupt reads as "not logged in" rather than a traceback on
        # every import; `ionworks login` rewrites it.
        return {}


def _write_json(path: Path, data: dict[str, Any], *, private: bool) -> None:
    """Write ``data`` atomically, owner-only when ``private``.

    The temporary file is created with mode 0600 from the start, so the secret
    is never readable by others even for the instant before a chmod.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(data, handle, indent=2)
            handle.write("\n")
        if not private:
            os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _keyring() -> Any | None:
    """Return the ``keyring`` module if it has a real backend, else None.

    ``keyring`` falls back to a "fail" or "null" backend when the OS offers no
    keychain (a headless Linux box, a container), and those either raise or
    silently drop the secret. Priority ≤ 0 identifies both.
    """
    if os.environ.get("IONWORKS_KEYRING", "").strip().lower() in {"0", "false", "no"}:
        return None
    try:
        import keyring

        backend = keyring.get_keyring()
        if getattr(backend, "priority", 0) <= 0:
            return None
        return keyring
    except Exception:
        return None


#: Held while this process changes the config files; re-entrant, so a locked
#: function may call another.
_process_lock = threading.RLock()
_held = threading.local()
#: A lock file older than this was left by a process that died holding it. Long
#: enough to outlast a keychain unlock prompt answered while the lock is held.
_STALE_LOCK_SECONDS = 300
_LOCK_TIMEOUT_SECONDS = 10


@contextmanager
def _config_lock() -> Iterator[None]:
    """Serialise changes to the config files across processes.

    Each write is atomic, but two ``ionworks login`` runs that read the same file
    and then write it back would each drop the other's profile. A lock file
    created with ``O_EXCL`` works the same on macOS, Linux and Windows.
    """
    with _process_lock:
        if getattr(_held, "depth", 0):
            _held.depth += 1
            try:
                yield
            finally:
                _held.depth -= 1
            return
        directory = config_dir()
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / ".lock"
        deadline = time.monotonic() + _LOCK_TIMEOUT_SECONDS
        denied: PermissionError | None = None
        while True:
            try:
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                break
            except FileExistsError:
                denied = None
                try:
                    if time.time() - path.stat().st_mtime > _STALE_LOCK_SECONDS:
                        path.unlink(missing_ok=True)
                        continue
                except FileNotFoundError:
                    continue
                except PermissionError:
                    # Windows: the holder still has it open, so it is not stale.
                    pass
            except PermissionError as exc:
                # Windows: creating over a lock still pending deletion is ACCESS_DENIED.
                if sys.platform != "win32":
                    raise
                denied = exc
            if time.monotonic() > deadline:
                # Refused to the end, not held: report the real cause, not a busy lock.
                if denied is not None:
                    raise denied
                raise TimeoutError(
                    f"Another ionworks process is saving its login ({path}). "
                    "Try again, or delete that file if no other one is running."
                ) from None
            time.sleep(0.05)
        _held.depth = 1
        try:
            yield
        finally:
            _held.depth = 0
            mine = os.fstat(fd)
            os.close(fd)
            # Reaped as stale and re-taken by another process: leave its lock.
            try:
                current = path.stat()
                if (current.st_dev, current.st_ino) == (mine.st_dev, mine.st_ino):
                    path.unlink(missing_ok=True)
            except FileNotFoundError:
                pass


def _locked[F: Callable[..., Any]](func: F) -> F:
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with _config_lock():
            return func(*args, **kwargs)

    return wrapper  # type: ignore[return-value]


@_locked
def install_id() -> str:
    """Return a random id for this machine's config, created on first use.

    Hostnames repeat across machines (every new laptop is ``MacBook-Pro.local``),
    so the id keeps two machines' CLI keys from sharing a name.

    Returns
    -------
    str
        Eight hex characters, stable for this config directory.
    """
    config_path = config_dir() / _CONFIG_FILE
    config = _read_json(config_path)
    if not config.get("install_id"):
        config["install_id"] = token_hex(4)
        _write_json(config_path, config, private=False)
    return str(config["install_id"])


def _keyring_account(profile: str, config: dict[str, Any]) -> str:
    """Name ``profile``'s keychain entry after this config directory's install id.

    The keychain is shared by every config directory on the machine, so the
    profile name alone would let two directories overwrite (and log out) each
    other's key, and pair one directory's key with the other's API URL.
    """
    return f"{profile}@{config.get('install_id', '')}"


@_locked
def save_credentials(
    credentials: StoredCredentials, profile: str | None = None
) -> StoredCredentials:
    """Save a login under ``profile``, the key in the keychain when available.

    Parameters
    ----------
    credentials : StoredCredentials
        The login to save. Its ``key_store`` is overwritten with where the key
        actually went.
    profile : str, optional
        Profile name; see :func:`resolve_profile`.

    Returns
    -------
    StoredCredentials
        ``credentials`` with ``key_store`` set.
    """
    profile = resolve_profile(profile)
    credentials.api_url = normalize_api_url(credentials.api_url)
    directory = config_dir()

    install_id()
    config_path = directory / _CONFIG_FILE
    config = _read_json(config_path)

    keyring = _keyring()
    stored_in_keyring = False
    if keyring is not None:
        try:
            keyring.set_password(
                _KEYRING_SERVICE,
                _keyring_account(profile, config),
                credentials.api_key,
            )
            stored_in_keyring = True
        except Exception:
            stored_in_keyring = False

    secrets_path = directory / _CREDENTIALS_FILE
    secrets = _read_json(secrets_path)
    profiles = secrets.setdefault("profiles", {})
    if stored_in_keyring:
        # Never leave a stale copy in the file once the keychain holds the key.
        if profiles.pop(profile, None) is not None:
            _write_json(secrets_path, secrets, private=True)
        credentials.key_store = "keyring"
    else:
        profiles[profile] = {"api_key": credentials.api_key}
        _write_json(secrets_path, secrets, private=True)
        credentials.key_store = "file"

    config.setdefault("profiles", {})[profile] = credentials.settings()
    _write_json(config_path, config, private=False)
    return credentials


def load_credentials(
    profile: str | None = None, *, api_url: str | None = None
) -> StoredCredentials | None:
    """Return the login saved under ``profile``, or None.

    Parameters
    ----------
    profile : str, optional
        Profile name; see :func:`resolve_profile`.
    api_url : str, optional
        The API URL the caller is about to use, if it chose one. A saved key is
        only returned for the URL it was issued by, so pointing a client at
        another deployment never sends it a key from this one.

    Returns
    -------
    StoredCredentials or None
        None when nothing is saved, the key is missing, or ``api_url`` names a
        different deployment.
    """
    profile = resolve_profile(profile)
    credentials = _read_credentials(profile, api_url)
    if (
        credentials is not None
        and credentials.key_prefix
        and not credentials.api_key.startswith(credentials.key_prefix)
    ):
        # Caught a save between writing the key and its settings: wait for it.
        with _config_lock():
            credentials = _read_credentials(profile, api_url)
    return credentials


def _read_credentials(profile: str, api_url: str | None) -> StoredCredentials | None:
    """Read one profile's settings and key, without taking the config lock."""
    directory = config_dir()
    config = _read_json(directory / _CONFIG_FILE)
    settings = config.get("profiles", {}).get(profile)
    if not settings:
        return None
    if api_url and normalize_api_url(api_url) != normalize_api_url(
        settings.get("api_url") or DEFAULT_API_URL
    ):
        return None

    api_key = None
    if settings.get("key_store") == "keyring":
        keyring = _keyring()
        if keyring is not None:
            try:
                api_key = keyring.get_password(
                    _KEYRING_SERVICE, _keyring_account(profile, config)
                )
            except Exception:
                api_key = None
    else:
        secrets = _read_json(directory / _CREDENTIALS_FILE)
        api_key = secrets.get("profiles", {}).get(profile, {}).get("api_key")
    if not api_key:
        return None

    known = set(StoredCredentials.__dataclass_fields__)
    return StoredCredentials(
        api_key=api_key, **{k: v for k, v in settings.items() if k in known}
    )


@_locked
def delete_credentials(profile: str | None = None) -> bool:
    """Remove ``profile``'s key and settings. Returns whether anything was saved."""
    profile = resolve_profile(profile)
    directory = config_dir()
    found = False

    config_path = directory / _CONFIG_FILE
    config = _read_json(config_path)
    settings = config.get("profiles", {}).pop(profile, None)
    if settings is not None:
        found = True
        _write_json(config_path, config, private=False)

    if settings is None or settings.get("key_store") == "keyring":
        keyring = _keyring()
        if keyring is not None:
            try:
                keyring.delete_password(
                    _KEYRING_SERVICE, _keyring_account(profile, config)
                )
                found = True
            except Exception:
                pass

    secrets_path = directory / _CREDENTIALS_FILE
    secrets = _read_json(secrets_path)
    if secrets.get("profiles", {}).pop(profile, None) is not None:
        found = True
        _write_json(secrets_path, secrets, private=True)
    return found
