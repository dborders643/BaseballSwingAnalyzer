"""Exception types shared across modules."""


class AnalysisError(RuntimeError):
    """A user-facing problem (bad input, unusable video, failed tracking).

    The CLI prints these as a one-line message instead of a traceback.
    """
