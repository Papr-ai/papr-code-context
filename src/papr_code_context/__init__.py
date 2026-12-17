"""File pointers for agents. Successful grep hooks never import the ML stack."""

from importlib import import_module

_EXPORTS = {
    "setup": "client",
    "integrations": "client",
    "configured": "client",
    "fetch_small": "models",
    "Local": "models",
    "Large": "models",
    "Index": "index",
    "Decisions": "decisions",
    "Graph": "graph",
    "rank": "rank",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module("." + _EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
