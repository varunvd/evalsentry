"""Exceptions with messages written for the person running the tool."""


class EvalsentryError(Exception):
    """Base class. The CLI prints these without a traceback."""


class ConfigError(EvalsentryError):
    """The config file or a test-case file is missing or invalid."""
