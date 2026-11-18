"""``ionworks login``, ``ionworks logout`` and ``ionworks whoami``."""

from __future__ import annotations

import argparse
from typing import Any

from .browser_login import login, logout
from .credentials import config_dir, resolve_profile
from .errors import IonworksError

__all__ = ["add_auth_commands"]


def _run_login(args: argparse.Namespace) -> int:
    login(
        args.api_url,
        profile=args.profile,
        no_browser=args.no_browser,
    )
    return 0


def _run_logout(args: argparse.Namespace) -> int:
    logout(args.profile)
    return 0


def _run_whoami(args: argparse.Namespace) -> int:
    from .client import Client

    try:
        client = Client(profile=args.profile)
    except ValueError:
        print(
            "Not logged in. Run `ionworks login`, or set IONWORKS_API_KEY and "
            "IONWORKS_PROJECT_ID."
        )
        return 1

    stored = client.stored_credentials
    key = client.api_key or ""
    rows: list[tuple[str, Any]] = [
        (
            "Credentials",
            f"profile '{resolve_profile(args.profile)}' ({config_dir()})"
            if stored
            else client.credential_source,
        ),
        ("API URL", client.api_url),
        (
            "Key",
            f"{(stored.key_prefix if stored else None) or key[:8]}…"
            if key
            else "token",
        ),
    ]

    me: dict[str, Any] = {}
    try:
        me = client.whoami()
    except IonworksError as exc:
        if exc.status_code == 401:
            print("The saved credentials were rejected. Run `ionworks login` again.")
            return 1
        rows.append(("Server", f"unreachable ({exc.message})"))

    org = me.get("authorized_organization") or {}
    if me.get("email"):
        rows.insert(0, ("User", me["email"]))
    org_name = org.get("name") or (stored.organization_name if stored else None)
    org_id = org.get("id") or (stored.organization_id if stored else None)
    if org_id:
        rows.append(("Organization", f"{org_name} ({org_id})" if org_name else org_id))
    project_name = (
        stored.project_name
        if stored and stored.project_id == client.project_id
        else None
    )
    if client.project_id:
        rows.append(
            (
                "Project",
                f"{project_name} ({client.project_id})"
                if project_name
                else client.project_id,
            )
        )
    else:
        rows.append(("Project", "not set"))

    width = max(len(label) for label, _ in rows)
    for label, value in rows:
        print(f"{label.ljust(width)}  {value}")
    return 0


def add_auth_commands(sub: Any) -> None:
    """Register the auth commands on the ``ionworks`` parser's subparsers."""

    def profile_flag(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--profile",
            help="Saved login to use (default: IONWORKS_PROFILE, then 'default').",
        )

    p = sub.add_parser(
        "login",
        help="Sign in through the browser and save an API key.",
        description=(
            "Open the Ionworks web app to sign in and choose an organization and "
            "project, then save an API key so later runs need no environment "
            "variables."
        ),
    )
    p.add_argument(
        "--api-url",
        help="Ionworks API to sign in to (default: IONWORKS_API_URL, then the "
        "hosted API).",
    )
    p.add_argument(
        "--no-browser",
        action="store_true",
        help="Print the URL and paste the code shown in the browser, e.g. over SSH.",
    )
    profile_flag(p)
    p.set_defaults(func=_run_login)

    p = sub.add_parser("logout", help="Revoke and delete the saved API key.")
    profile_flag(p)
    p.set_defaults(func=_run_logout)

    p = sub.add_parser(
        "whoami", help="Show the account, organization and project in use."
    )
    profile_flag(p)
    p.set_defaults(func=_run_whoami)
