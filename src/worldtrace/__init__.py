"""WorldTrace: XAI and mechanistic diagnostics for world models and JEPAs."""

from . import action, geom, horizon, plot, probe, stats, store, trace
from .adapter import (
    CallableAdapter,
    Obs,
    RolloutResult,
    WindowedAdapter,
    WorldModelAdapter,
    wrap_adapter,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "action",
    "geom",
    "horizon",
    "probe",
    "plot",
    "stats",
    "store",
    "trace",
    "Obs",
    "RolloutResult",
    "WorldModelAdapter",
    "wrap_adapter",
    "WindowedAdapter",
    "CallableAdapter",
]
