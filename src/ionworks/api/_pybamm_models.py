"""Find or create the Ionworks model row a pybamm model maps to."""

from __future__ import annotations

from collections.abc import Callable
import hashlib
import json
import os
import tempfile
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pybamm


def model_name(config: dict[str, Any]) -> str:
    """Return the deterministic model name for a model config.

    Non-default options get a short hash suffix so every distinct option set maps to
    one stable name, and repeat solves find the same row. The ``(pybamm)`` suffix keeps
    the name off one a user picked themselves, such as a model of their own called
    ``"SPM"``.
    """
    options = config.get("options") or {}
    if not options:
        return f"{_model_type(config)} (pybamm)"
    digest = hashlib.sha256(
        json.dumps(options, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:8]
    return f"{_model_type(config)} [{digest}] (pybamm)"


def _model_type(config: dict[str, Any]) -> str:
    """The class name, qualified by its family outside lithium-ion and ECM.

    Other families repeat lithium-ion class names: ``pybamm.sodium_ion.BasicDFN`` is
    ``sodium_ion.BasicDFN``.
    """
    if config.get("module", "lithium_ion") in ("lithium_ion", "equivalent_circuit"):
        return config["type"]
    return f"{config['module']}.{config['type']}"


def _first_id(client: Any, name: str, project_id: str) -> str | None:
    existing = list(client.model.list(name_exact=name, project_id=project_id))
    return existing[0].id if existing else None


def resolve_model_id(client: Any, config: dict[str, Any], project_id: str) -> str:
    """Return the id of the model row for ``config``, creating it if missing.

    Models are scoped to a project. A model with default options maps to the
    project's copy of the system model (``"SPM (Full Cell)"``). Anything else maps
    to a project model named by :func:`model_name`, created on first use.

    Parameters
    ----------
    client : ionworks.api.Client
        API client.
    config : dict[str, Any]
        Output of ``_pybamm_translate.model_config``.
    project_id : str
        Project to find or create the model in; the one the simulation runs in.

    Returns
    -------
    str
        Model id to put in the parameterized model.

    Raises
    ------
    PermissionError
        If the model has to be created and the caller may not create models.
    """
    if not config.get("options"):
        system_id = _first_id(client, f"{_model_type(config)} (Full Cell)", project_id)
        if system_id:
            return system_id

    name = model_name(config)
    return _find_or_create(
        client,
        name,
        project_id,
        lambda: client.model.create(
            {"name": name, "config": config, "project_id": project_id}
        ),
    )


def resolve_custom_model_id(
    client: Any, model: pybamm.BaseModel, project_id: str
) -> str:
    """Return the id of a project model holding ``model`` itself, uploading it once.

    For a model the server cannot rebuild from a config: one that is not a built-in
    ``pybamm.lithium_ion`` model, or a built-in one edited after construction. The
    model is serialised with pybamm's ``Serialise`` and named after a hash of that
    document, so the same model maps to one row and repeat solves upload nothing.

    Parameters
    ----------
    client : ionworks.api.Client
        API client.
    model : pybamm.BaseModel
        The model passed to the simulation.
    project_id : str
        Project to find or upload the model in; the one the simulation runs in.

    Returns
    -------
    str
        Model id to put in the parameterized model.

    Raises
    ------
    PermissionError
        If the model has to be uploaded and the caller may not create models.
    """
    import pybamm
    from pybamm.expression_tree.operations.serialise import Serialise

    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "model.json")
        Serialise().save_custom_model(model, filename=path)
        with open(path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()[:8]
        name = f"{type(model).__name__} custom [{digest}] (pybamm)"
        chemistry = (
            "lithium_ion"
            if isinstance(model, pybamm.lithium_ion.BaseModel)
            else "generic"
        )
        return _find_or_create(
            client,
            name,
            project_id,
            lambda: client.model.upload_custom(
                path, name=name, chemistry=chemistry, project_id=project_id
            ),
        )


def _find_or_create(
    client: Any, name: str, project_id: str, create: Callable[[], Any]
) -> str:
    existing_id = _first_id(client, name, project_id)
    if existing_id:
        return existing_id

    from .errors import IonworksError

    try:
        return create().id
    except IonworksError as e:
        if getattr(e, "status_code", None) == 403:
            raise PermissionError(
                f"Model '{name}' does not exist in this project yet, and you "
                "do not have permission to create models. Ask a project "
                "admin to run this once, or use default model options."
            ) from e
        # Another solve may have created it between the list and the create.
        existing_id = _first_id(client, name, project_id)
        if existing_id:
            return existing_id
        raise
