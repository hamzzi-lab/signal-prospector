"""Signal detectors. Each module exposes a detector implementing SignalSource.

The registry (``prospector.signals.registry``) wires the active detectors and runs
them with the injected free search/scrape functions.
"""

from .base import KIND_STRENGTH, VALID_KINDS, Signal, SignalSource, persist_signals  # noqa: F401
