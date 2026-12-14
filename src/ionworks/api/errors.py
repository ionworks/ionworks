"""
Custom exception classes for the Ionworks API client.

This module defines :class:`IonworksError`, which is raised when API requests
fail or return error responses.
"""

from typing import Any


class IonworksError(Exception):
    """Custom exception for Ionworks API errors.

    Attributes
    ----------
    message : str
        A string description of the error.
    data : dict[str, Any] | None
        Structured error data if available (e.g., from API error response).
    status_code : int | None
        HTTP status code if applicable.
    error_code : str | None
        Machine-readable error code. For an HTTP error it is the server's (e.g.,
        ``"NOT_FOUND"``). ``"JOB_FAILED"`` is assigned by the client, not the
        server: ``wait_for_completion`` raises it when the job it waits on fails or
        is canceled, and ``status_code`` is then None because every request
        succeeded.
    correlation_id : str | None
        The server's ``x-correlation-id`` for the failed request, if it sent one.
        Included in the error's text so it can be quoted to support.
    """

    def __init__(
        self,
        message: str | dict[str, Any],
        status_code: int | None = None,
    ) -> None:
        """Initialize the IonworksError.

        Parameters
        ----------
        message : str | dict[str, Any]
            Error message string or dict containing error details.
            Supports both the legacy ``{"detail": ...}`` format and the new
            standardized ``{"error_code": ..., "message": ..., "detail": ...}``
            format.
        status_code : int | None
            Optional HTTP status code.
        """
        self.status_code = status_code
        self.error_code: str | None = None
        self.correlation_id: str | None = None

        # Parse message into string, optional data dict, and error_code
        if isinstance(message, dict):
            self.error_code = message.get("error_code")
            self.message = message.get("message", str(message))
            self.data: dict[str, Any] | None = message
        else:
            self.message = message
            self.data = None

        super().__init__(self.message)

    def __str__(self) -> str:
        """Return string representation of the error.

        An error with an ``error_code`` but no HTTP status, such as
        ``"JOB_FAILED"``, names the ``error_code`` where an HTTP error names its
        status.
        """
        if self.status_code is None and self.error_code:
            text = f"error code: {self.error_code}, message: {self.message}"
        else:
            text = f"error code: {self.status_code}, message: {self.message}"
        if self.correlation_id:
            text += f" (correlation id: {self.correlation_id})"
        return text


class AuthenticationError(IonworksError):
    """Base class for any 401 — credentials missing, malformed, or stale.

    Catch this to handle every authentication failure at once; catch a subclass to
    react to a specific cause.
    """


class MissingCredentialsError(AuthenticationError):
    """No credentials were sent (``MISSING_CREDENTIALS``).

    Set ``IONWORKS_API_KEY``, or pass ``api_key=`` / ``token=`` to ``Client``.
    """


class NoCredentialsFoundError(MissingCredentialsError, ValueError):
    """``Client()`` found no token, API key or saved login to use.

    Raised before any request is sent. Run ``ionworks login``, or set
    ``IONWORKS_API_KEY``. Also a ``ValueError``, which ``Client`` raised before.
    """


class InvalidTokenError(AuthenticationError):
    """A bearer token could not be decoded or lacked a user id (``INVALID_TOKEN``).

    Only relevant when authenticating with ``IONWORKS_API_TOKEN`` / ``token=``
    rather than an API key.
    """


class ApiKeyError(AuthenticationError):
    """Base class for authentication failures caused by the API key itself.

    Catch this to handle any key problem; catch :class:`ApiKeyExpiredError` or
    :class:`InvalidApiKeyError` to react to a specific cause.
    """


class InvalidApiKeyError(ApiKeyError):
    """The API key does not match any key on the server (``INVALID_API_KEY``).

    Usually a typo, a key from a different environment, or a key that has since
    been regenerated — regenerating invalidates the previous key immediately.
    """


class ApiKeyExpiredError(ApiKeyError):
    """The API key was valid but has passed its expiry (``API_KEY_EXPIRED``).

    Keys are issued with a fixed lifetime (one year by default). Generate a new
    one in account settings. ``error_data`` carries ``expires_at`` so you can
    report when it lapsed.

    Examples
    --------
    >>> try:
    ...     client.project.list()
    ... except ApiKeyExpiredError as e:
    ...     print(f"Key expired at {e.expires_at}; regenerate it in account settings")
    """

    @property
    def expires_at(self) -> str | None:
        """When the key expired, as an ISO-8601 string, if the server reported it."""
        detail = (self.data or {}).get("detail") or {}
        expires_at = detail.get("expires_at")
        return str(expires_at) if expires_at is not None else None


def _job_failed_error(
    message: str,
    *,
    job_error_code: str | None,
    job_error: str | None,
    **detail: Any,
) -> IonworksError:
    """Build the error raised when waiting on a job that failed or was canceled.

    Its ``error_code`` is ``"JOB_FAILED"``; why the job failed is in
    ``data["detail"]``, as ``job_error_code`` (the job's machine-readable code,
    such as ``"CONFIGURATION_ERROR"``, or ``None`` when it has none: it was
    canceled, or failed before error codes were recorded) and ``job_error`` (its
    message).

    Parameters
    ----------
    message : str
        The error's message.
    job_error_code : str | None
        The failed job's error code, or ``None`` if it has none.
    job_error : str | None
        The failed job's error message, or ``None`` if it has none.
    **detail : Any
        Further detail, such as the job's status and id.

    Returns
    -------
    IonworksError
        The error to raise.
    """
    return IonworksError(
        {
            "error_code": "JOB_FAILED",
            "message": message,
            "detail": {
                **detail,
                "job_error_code": job_error_code,
                "job_error": job_error,
            },
        }
    )


class MeasurementProcessingError(IonworksError):
    """Raised when a measurement upload could not be processed by the server.

    Uploading a ``time_series`` measurement is a two-part operation: the
    request that creates the record returns as soon as the file is stored, and
    the steps are derived afterwards on the server. A file the server cannot
    read — a missing or unreadable Step column, say — is therefore rejected
    *after* the create call has already returned successfully.

    The upload methods wait for that second part and raise this rather than
    returning a measurement that looks created but holds no usable data.

    A batch wait is not fail-fast, so one of these can report several
    measurements at once — ``failures`` holds every one of them.

    Attributes
    ----------
    failures : dict[str, str]
        Reason keyed by the id of each measurement whose processing failed.
        The records exist and can be inspected or deleted; they simply have
        no steps.
    """

    def __init__(self, message: str, failures: dict[str, str] | None = None) -> None:
        """Initialize the error.

        Parameters
        ----------
        message : str
            Why processing failed. For a batch, a summary naming each failure.
        failures : dict[str, str], optional
            Reason keyed by failed measurement id.
        """
        super().__init__(message)
        self.failures = failures or {}

    @property
    def measurement_id(self) -> str | None:
        """The first — and, for a single upload, only — failed measurement id.

        None if no failure was recorded. Read ``failures`` when waiting on a
        batch, where this reports only one of several.
        """
        return next(iter(self.failures), None)

    def __str__(self) -> str:
        """Return string representation of the error."""
        if len(self.failures) == 1:
            return f"measurement {self.measurement_id}: {self.message}"
        return self.message


#: Unlisted codes fall back to :class:`IonworksError`, so a new server-side
#: error code never breaks an older client.
_ERROR_CODE_CLASSES: dict[str, type[IonworksError]] = {
    "INVALID_API_KEY": InvalidApiKeyError,
    "API_KEY_EXPIRED": ApiKeyExpiredError,
    "MISSING_CREDENTIALS": MissingCredentialsError,
    "INVALID_TOKEN": InvalidTokenError,
    "UNAUTHENTICATED": AuthenticationError,
}


def error_class_for(error_code: str | None) -> type[IonworksError]:
    """Return the exception class to raise for a server ``error_code``.

    Parameters
    ----------
    error_code : str | None
        The ``error_code`` field from the API error body, if present.

    Returns
    -------
    type[IonworksError]
        A specific subclass when the code is recognised, otherwise
        :class:`IonworksError`.
    """
    if error_code is None:
        return IonworksError
    return _ERROR_CODE_CLASSES.get(error_code, IonworksError)
