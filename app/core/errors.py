"""Application-level errors shared across runtime and API layers."""


class InferenceQueueFullError(RuntimeError):
    """Raised when realtime inference has reached its admission limit."""
