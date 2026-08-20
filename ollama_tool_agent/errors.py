"""Application exceptions with an explicit user-disclosure boundary."""


class UserFacingError(Exception):
    """An error whose message is intentionally safe to show to end users."""


class ExternalServiceError(RuntimeError):
    """An internal upstream failure whose details must only be logged."""

