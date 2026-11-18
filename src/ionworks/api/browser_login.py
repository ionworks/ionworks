"""``ionworks login``: sign in through the browser and save an API key.

An OAuth 2.0 authorization-code flow with PKCE (RFC 7636) for a native app
(RFC 8252). The browser is sent to the Ionworks web app, where the user signs
in if needed and picks an organization and project; the app redirects to a
one-shot server on ``127.0.0.1`` with a short-lived code, which this module
exchanges for an API key. The key never appears in a URL.

Where no local browser can reach that server (SSH, containers), the web app
shows the code instead and the user pastes it here.
"""

from __future__ import annotations

import base64
from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import html
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
import platform
import secrets
from string import Template
import sys
import time
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit
import webbrowser

import requests

from .credentials import (
    DEFAULT_API_URL,
    DEFAULT_PROFILE,
    StoredCredentials,
    delete_credentials,
    install_id,
    load_credentials,
    normalize_api_url,
    resolve_profile,
    save_credentials,
)
from .errors import IonworksError

__all__ = [
    "LoginError",
    "can_log_in_unprompted",
    "can_prompt",
    "login",
    "logout",
]

CLIENT_ID = "ionworks-cli"
PASTE_REDIRECT_URI = "urn:ietf:wg:oauth:2.0:oob"
_CALLBACK_PATH = "/callback"

#: How long to wait for the browser before giving up. Long enough for someone new
#: to sign up and confirm their email before approving.
DEFAULT_TIMEOUT_SECONDS = 900

#: Environment variables set by common CI systems. A login there would wait
#: for a human who is not coming.
_CI_ENV_VARS = ("CI", "GITHUB_ACTIONS", "GITLAB_CI", "BUILDKITE", "JENKINS_URL")


#: Text browsers ``webbrowser`` registers when no display is available.
_CONSOLE_BROWSERS = frozenset({"www-browser", "links", "elinks", "lynx", "w3m"})


class LoginError(Exception):
    """A login that did not complete, with a message meant for the user."""


@dataclass(frozen=True)
class _Pkce:
    verifier: str
    challenge: str

    @classmethod
    def generate(cls) -> _Pkce:
        # 64 random bytes → 86 URL-safe characters, inside RFC 7636's 43–128.
        verifier = secrets.token_urlsafe(64)
        digest = hashlib.sha256(verifier.encode()).digest()
        challenge = base64.urlsafe_b64encode(digest).decode().rstrip("=")
        return cls(verifier=verifier, challenge=challenge)


def can_prompt() -> bool:
    """Whether a person is here to complete a browser login.

    False in CI and wherever stdin is not a terminal, so scripts and services
    fail fast instead of waiting on a browser nobody will see. A Jupyter
    kernel counts as interactive: its stdin is not a TTY, but ``input()``
    reaches the notebook user.
    """
    if _in_ci():
        return False
    if "ipykernel" in sys.modules:
        return True
    try:
        return sys.stdin.isatty() and sys.stdout.isatty()
    except (AttributeError, ValueError):
        return False


def _in_ci() -> bool:
    return any(os.environ.get(var) for var in _CI_ENV_VARS)


def can_log_in_unprompted() -> bool:
    """Whether code that needs a credential may start a login by itself.

    The browser login needs no terminal: it opens a browser here and waits for its
    redirect on loopback. So a script run from an IDE, or with its output piped,
    still signs in. Only the pasted-code fallback, used when no local browser can
    open, needs someone at a terminal. Never in CI, where nobody would answer.
    """
    if _in_ci():
        return False
    return _browser_is_local() or can_prompt()


def _browser_is_local() -> bool:
    """Whether a browser opened here can reach this machine's loopback.

    Over SSH without a forwarded display, the browser (if one opens at all)
    runs on another machine, where 127.0.0.1 is not this one.
    """
    remote = os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY")
    forwarded_display = sys.platform.startswith("linux") and bool(
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    )
    if remote and not forwarded_display:
        return False
    try:
        browser = webbrowser.get()
    except webbrowser.Error:
        return False
    # On a headless box webbrowser falls back to a text browser, which cannot run
    # the sign-in page; treat that as no browser so the login asks for a code.
    name = os.path.basename(getattr(browser, "name", "") or "")
    return name not in _CONSOLE_BROWSERS


def _authorize_url(api_url: str, redirect_uri: str, pkce: _Pkce, state: str) -> str:
    query = urlencode(
        {
            "client_id": CLIENT_ID,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "code_challenge": pkce.challenge,
            "code_challenge_method": "S256",
            "state": state,
            "scope": "ionworks",
        }
    )
    return f"{api_url}/oauth/authorize?{query}"


def _error_message(response: requests.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:200] or f"HTTP {response.status_code}"
    return IonworksError(body if isinstance(body, dict) else str(body)).message


def _device_name(profile: str) -> str:
    """Name for this login's key, so other machines' and profiles' keys survive it.

    The server keeps one CLI key per (user, organization, name) and a new login
    replaces the old one under the same name, so two machines, or two profiles on
    one machine, must not share a name, or logging in to one logs the other out.
    Hostnames repeat across machines, hence the per-install id. The server keeps
    64 characters of the name, so the host and profile are trimmed to keep the id.
    """
    device = f"{(platform.node() or 'unknown')[:40]}-{install_id()}"
    if profile == DEFAULT_PROFILE:
        return device
    if len(profile) > 14:
        # Truncation alone would merge e.g. "production-us-east1" and "...east2".
        digest = hashlib.sha256(profile.encode()).hexdigest()[:5]
        profile = f"{profile[:8]}-{digest}"
    return f"{device}-{profile}"


def _exchange(
    api_url: str, *, code: str, redirect_uri: str, pkce: _Pkce, device_name: str
) -> dict[str, Any]:
    """Trade an authorization code for an API key."""
    try:
        response = requests.post(
            f"{api_url}/oauth/token",
            data={
                "grant_type": "authorization_code",
                "client_id": CLIENT_ID,
                "code": code,
                "redirect_uri": redirect_uri,
                "code_verifier": pkce.verifier,
                "device_name": device_name,
            },
            timeout=30,
        )
    except requests.RequestException as exc:
        raise LoginError(f"Could not reach {api_url}: {exc}") from exc
    if not response.ok:
        raise LoginError(f"Login was refused: {_error_message(response)}")
    try:
        token = response.json()
    except ValueError as exc:
        raise LoginError(
            f"{api_url} did not answer like an Ionworks server. Check the API URL."
        ) from exc
    if not isinstance(token, dict) or not token.get("access_token"):
        raise LoginError(
            f"{api_url} accepted the login but returned no API key. Run "
            "`ionworks login` again."
        )
    return token


#: Self-contained (served from the loopback port, so nothing remote), styled after the
#: web app's consent card in ``frontend/src/sections/oauth``.
_PAGE = Template("""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>$title · Ionworks CLI</title>
<style>
:root {
  --page: #EDEFEC; --default: #FAFBFA; --paper: #FFFFFF; --neutral: #F5F6F4;
  --text: #1A2622; --muted: #5E6B65; --line: rgb(142 153 148 / 0.16);
  --ok: #118D57; --bad: #B71D18;
}
@media (prefers-color-scheme: dark) {
  :root {
    --page: #20272E; --default: #141A21; --paper: #1C252E; --neutral: #28323D;
    --text: #FFFFFF; --muted: #8E9994; --ok: #77ED8B; --bad: #FFAC82;
  }
}
* { box-sizing: border-box; }
html { background: var(--default); }
body {
  margin: 0; min-height: 100vh; display: grid; place-items: center; padding: 24px 16px;
  background: linear-gradient(160deg, var(--page), var(--default));
  color: var(--text);
  font: 14px/1.57 "Inter Variable", Inter, -apple-system, system-ui, "Segoe UI",
    Roboto, sans-serif;
}
.frame {
  width: 100%; max-width: 420px; padding: 40px 24px; border-radius: 12px;
  background: var(--default);
}
main {
  padding: 32px; border-radius: 6px; background: var(--paper);
  border: 1px solid var(--line);
  box-shadow: 0 1px 2px 0 rgb(2 14 13 / 0.04), 0 4px 12px -4px rgb(2 14 13 / 0.06);
}
.mark { display: block; width: 37px; height: 32px; margin-bottom: 24px; }
.status { display: flex; align-items: center; gap: 10px; margin-bottom: 8px; }
.status svg { flex: none; width: 22px; height: 22px; color: var(--ok); }
.status.bad svg { color: var(--bad); }
h1 {
  margin: 0; font: 600 18px/1.5 "Space Grotesk", -apple-system, system-ui, sans-serif;
}
p { margin: 0; color: var(--muted); }
dl {
  margin: 24px 0 0; padding: 16px; border-radius: 6px; background: var(--neutral);
  display: grid; grid-template-columns: auto 1fr; gap: 8px 16px;
}
dt { color: var(--muted); }
dd { margin: 0; text-align: right; overflow-wrap: anywhere; }
footer {
  margin-top: 24px; padding-top: 16px; border-top: 1px dashed var(--line);
  font-size: 13px; color: var(--muted);
}
</style></head>
<body><div class="frame"><main>
$mark
<div class="status $tone">$icon<h1>$title</h1></div>
<p>$body</p>
$details
<footer>You can close this tab and return to your terminal.</footer>
</main></div></body></html>""")

#: The Ionworks "iw" mark, from ``frontend/public/assets/logo-full.svg``, with the
#: viewBox widened to the paths' bounds: the asset's own crops the dot and the tail.
_MARK = (
    '<svg class="mark" viewBox="-4440 440 1700 1490" fill="#FF87B7" '
    'aria-label="Ionworks" role="img"><path d="m -4130.2899,1692.849 c 402.2184,'
    "-440.8175 457.0453,-500.325 463.3116,-502.6457 3.3389,-1.323 32.0373,85.6894 "
    "63.6288,193.2529 31.6114,107.5296 61.0931,197.5356 65.547,199.9639 4.3767,2.318 "
    "184.3858,-173.5953 399.7942,-391.0063 l 391.8412,-395.19269 -45.2246,-117.51105 "
    "c -24.9021,-64.58727 -51.4908,-119.23543 -59.3179,-121.35554 -7.6956,-2.0862 "
    "-154.7726,147.53475 -326.8402,332.49382 -172.0906,184.95906 -314.4564,331.58916 "
    "-316.5691,325.95816 -2.0296,-5.6226 -32.5062,-105.3219 -67.6909,-221.62017 "
    "-35.1649,-116.26435 -66.7562,-210.34387 -70.1267,-209.01809 -7.9186,2.97098 "
    "-694.8875,1096.95026 -703.8431,1120.77956 -3.7967,10.181 88.6752,-86.2181 "
    '205.4897,-214.0988 z"/><path d="m -4181.6949,719.11328 c -9.6314,-0.4126 '
    "-16.4152,-13.582 -20.4352,-39.42092 -1.8426,-8.36456 -4.1876,-17.39159 "
    "-7.0351,-27.16402 -10.9714,-37.93023 -15.9126,-70.72582 -14.7402,-98.38672 "
    "0.6701,-22.94033 12.3951,-46.04629 35.1754,-69.23508 22.7802,-23.1888 47.6542,"
    "-34.28629 74.7057,-33.4581 13.4002,0.49587 28.224,7.53634 44.5555,21.20118 "
    "16.2476,13.49916 24.204,26.33582 23.7852,38.42713 -0.67,18.79946 -7.6213,50.84969 "
    "-20.7702,96.06783 -12.9813,45.30093 -32.1603,75.44637 -57.6205,90.43627 -25.4603,"
    "14.82427 -44.723,22.02933 -57.6206,21.53243 z m -124.6213,962.99722 c -1.5912,"
    "43.9759 1.5076,93.5833 9.3802,148.7395 1.5074,10.435 2.1775,19.0479 2.01,25.8389 "
    "-0.5025,10.3522 -8.6263,23.5201 -24.4553,39.421 -15.9126,15.9008 -32.4116,23.6028 "
    "-49.5805,23.1888 -45.1416,-1.5735 -65.9119,-53.6656 -62.3106,-156.3588 3.7689,"
    "-106.1715 27.3028,-273.462 70.6858,-501.8716 14.9076,-79.67 22.7802,-128.6978 "
    "23.4502,-147.0831 1.0888,-36.4396 7.4537,-67.2475 19.0951,-92.424 11.5577,"
    "-25.34187 27.1353,-37.76447 46.5655,-37.10187 23.6178,0.9108 42.0429,8.6129 "
    "55.2756,23.18867 13.1488,14.5758 19.4301,30.6423 18.7601,48.0339 -0.6708,17.0603 "
    "-4.69,39.5866 -12.0601,67.5787 -40.0329,151.3069 -65.3256,259.7145 -76.0457,"
    '325.3056 -10.7201,65.4255 -17.6715,143.2736 -20.7703,233.5443 z"/></svg>'
)

_ICON_OK = (
    '<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path '
    'd="M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20Zm-1.2 14.2-4-4 1.4-1.4 2.6 2.6 '
    '5.6-5.6 1.4 1.4-7 7Z"/></svg>'
)
_ICON_BAD = (
    '<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path '
    'd="M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20Zm3.5 12.1-1.4 1.4L12 13.4l-2.1 2.1'
    '-1.4-1.4 2.1-2.1-2.1-2.1 1.4-1.4 2.1 2.1 2.1-2.1 1.4 1.4-2.1 2.1 2.1 2.1Z"/></svg>'
)


class _CallbackServer(HTTPServer):
    """Receives the one redirect, exchanges its code, and reports the result.

    The exchange happens before the page is rendered, so the browser says
    whether login actually succeeded rather than only that a code arrived.
    """

    def __init__(self, state: str, exchange: Callable[[str], dict[str, Any]]):
        super().__init__(("127.0.0.1", 0), _CallbackHandler)
        self.expected_state = state
        self.exchange = exchange
        self.result: dict[str, Any] | None = None
        self.error: LoginError | None = None
        self.timeout = 0.5

    @property
    def redirect_uri(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}{_CALLBACK_PATH}"


class _CallbackHandler(BaseHTTPRequestHandler):
    server: _CallbackServer
    #: Socket timeout per connection, so one that opens and never sends cannot
    #: hold the single-threaded server until the login's deadline.
    timeout = 5

    def do_GET(self) -> None:  # noqa: N802 - name fixed by BaseHTTPRequestHandler
        parts = urlsplit(self.path)
        if parts.path != _CALLBACK_PATH:
            # Browsers also ask for /favicon.ico; that is not the redirect.
            self.send_error(404)
            return
        params = {k: v[0] for k, v in parse_qs(parts.query).items()}

        if not secrets.compare_digest(
            params.get("state", ""), self.server.expected_state
        ):
            # Not this login's redirect. Refuse it but keep waiting, so a stray
            # local request cannot cancel the login.
            self._page(
                "Login failed",
                "This browser request did not match the login your terminal started. "
                "Run ionworks login again.",
                ok=False,
            )
            return
        if "error" in params:
            self.server.error = LoginError(
                "Login was cancelled in the browser."
                if params["error"] == "access_denied"
                else f"Login failed: {params['error']}"
            )
            self._page("Login cancelled", "No API key was created.", ok=False)
            return

        try:
            self.server.result = self.server.exchange(params.get("code", ""))
        except LoginError as exc:
            self.server.error = exc
            self._page("Login failed", str(exc), ok=False)
            return
        result = self.server.result
        self._page(
            "You're signed in",
            "The Ionworks CLI on this computer can now use your account.",
            details={
                "Organization": result.get("organization_name")
                or result.get("organization_id"),
                "Project": result.get("project_name") or result.get("project_id"),
            },
        )

    def _page(
        self,
        title: str,
        body: str,
        *,
        ok: bool = True,
        details: dict[str, str | None] | None = None,
    ) -> None:
        rows = "".join(
            f"<dt>{html.escape(label)}</dt><dd>{html.escape(str(value))}</dd>"
            for label, value in (details or {}).items()
            if value
        )
        content = _PAGE.substitute(
            title=html.escape(title),
            body=html.escape(body),
            tone="" if ok else "bad",
            mark=_MARK,
            icon=_ICON_OK if ok else _ICON_BAD,
            details=f"<dl>{rows}</dl>" if rows else "",
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, *_args: Any) -> None:
        # Keep the terminal for the login's own messages.
        pass


def _loopback_login(
    api_url: str,
    *,
    pkce: _Pkce,
    state: str,
    open_browser: Callable[[str], bool],
    timeout: float,
    device_name: str,
    out: Callable[[str], None],
) -> dict[str, Any]:
    server: _CallbackServer | None = None

    def exchange(code: str) -> dict[str, Any]:
        assert server is not None
        return _exchange(
            api_url,
            code=code,
            redirect_uri=server.redirect_uri,
            pkce=pkce,
            device_name=device_name,
        )

    server = _CallbackServer(state, exchange)
    try:
        url = _authorize_url(api_url, server.redirect_uri, pkce, state)
        opened = open_browser(url)
        out(
            "Opening your browser to sign in to Ionworks."
            if opened
            else "Open this URL in a browser on this machine to sign in:"
        )
        out(f"  {url}" if not opened else f"If it did not open, visit:\n  {url}")
        out("Waiting for you to finish in the browser (Ctrl-C to cancel)…")

        deadline = time.monotonic() + timeout
        while server.result is None and server.error is None:
            if time.monotonic() > deadline:
                raise LoginError(
                    f"Timed out after {int(timeout)}s waiting for the browser. Run "
                    "`ionworks login --no-browser` to paste a code instead."
                )
            server.handle_request()
        if server.error is not None:
            raise server.error
        return server.result
    finally:
        server.server_close()


def _paste_login(
    api_url: str,
    *,
    pkce: _Pkce,
    state: str,
    read: Callable[[str], str],
    device_name: str,
    out: Callable[[str], None],
) -> dict[str, Any]:
    url = _authorize_url(api_url, PASTE_REDIRECT_URI, pkce, state)
    out("Open this URL in any browser, sign in, and approve the Ionworks CLI:")
    out(f"  {url}")
    try:
        code = read("Paste the code shown in the browser: ").strip()
    except EOFError:
        code = ""
    if not code:
        raise LoginError("No code entered; login cancelled.")
    return _exchange(
        api_url,
        code=code,
        redirect_uri=PASTE_REDIRECT_URI,
        pkce=pkce,
        device_name=device_name,
    )


def login(
    api_url: str | None = None,
    *,
    profile: str | None = None,
    no_browser: bool = False,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    open_browser: Callable[[str], bool] = webbrowser.open,
    read: Callable[[str], str] = input,
    out: Callable[[str], None] = print,
) -> StoredCredentials:
    """Sign in through the browser and save an API key for later runs.

    Parameters
    ----------
    api_url : str, optional
        Ionworks API to sign in to. Defaults to ``IONWORKS_API_URL``, then the
        hosted API.
    profile : str, optional
        Profile to save under; see :func:`ionworks.api.credentials.resolve_profile`.
    no_browser : bool, optional
        Print the URL and read a pasted code instead of listening on a loopback
        port. Chosen automatically when no local browser is available.
    timeout : float, optional
        Seconds to wait for the browser. Defaults to 900.
    open_browser, read, out : callable, optional
        Hooks for opening a URL, reading a line, and printing a line; tests
        replace them.

    Returns
    -------
    StoredCredentials
        The saved login.

    Raises
    ------
    LoginError
        If the user cancels, the login times out, or the server refuses it.
    """
    api_url = normalize_api_url(
        api_url or os.environ.get("IONWORKS_API_URL") or DEFAULT_API_URL
    )
    pkce = _Pkce.generate()
    state = secrets.token_urlsafe(32)
    device_name = _device_name(resolve_profile(profile))

    if no_browser or not _browser_is_local():
        token = _paste_login(
            api_url,
            pkce=pkce,
            state=state,
            read=read,
            device_name=device_name,
            out=out,
        )
    else:
        token = _loopback_login(
            api_url,
            pkce=pkce,
            state=state,
            open_browser=open_browser,
            timeout=timeout,
            device_name=device_name,
            out=out,
        )

    credentials = save_credentials(
        StoredCredentials(
            api_key=token["access_token"],
            api_url=api_url,
            organization_id=token.get("organization_id"),
            organization_name=token.get("organization_name"),
            project_id=token.get("project_id"),
            project_name=token.get("project_name"),
            key_prefix=token.get("key_prefix"),
            key_name=token.get("key_name"),
        ),
        profile,
    )
    where = "the system keychain" if credentials.key_store == "keyring" else "a file"
    out(
        f"Logged in to {credentials.organization_name or credentials.organization_id}"
        f", project {credentials.project_name or credentials.project_id}. "
        f"Key {credentials.key_prefix}… saved to {where} "
        f"(profile '{resolve_profile(profile)}')."
    )
    return credentials


def logout(profile: str | None = None, *, out: Callable[[str], None] = print) -> bool:
    """Revoke the saved key on the server and delete it locally.

    The local copy is deleted even if the server cannot be reached, so a lost
    connection never leaves a key behind that the user believes is gone; the
    message says when the server-side key may still be live.

    Parameters
    ----------
    profile : str, optional
        Profile to log out of.
    out : callable, optional
        Prints a line; tests replace it.

    Returns
    -------
    bool
        Whether a saved login was found.
    """
    credentials = load_credentials(profile)
    revoked = False
    if credentials is not None:
        try:
            response = requests.post(
                f"{credentials.api_url}/oauth/revoke",
                data={"token": credentials.api_key, "client_id": CLIENT_ID},
                timeout=30,
            )
            revoked = response.ok
        except requests.RequestException:
            pass
    found = delete_credentials(profile)

    name = resolve_profile(profile)
    if not found:
        out(f"Not logged in (profile '{name}').")
    elif credentials is None:
        out(
            f"Removed the saved login for profile '{name}', but its key could not "
            "be read, so it was not revoked and is still valid on the server."
        )
    elif not revoked:
        out(
            f"Removed the saved key for profile '{name}', but could not revoke it on "
            f"{credentials.api_url}. It is still valid on the server."
        )
    else:
        out(f"Logged out (profile '{name}'). The key has been revoked.")
    return found
