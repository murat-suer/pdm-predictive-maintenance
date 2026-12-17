"""Observable health index: what the ML side may know about machine condition.

The data generator knows each machine's true degradation level and life
phase. A real plant does not, so the ML and decision layers must never see
them. This module estimates condition only from what a condition-monitoring
engineer actually has:

- the live sensor readings,
- each sensor's commissioning baseline (nominal mean) and its OEM / standard
  alarm limit (warning threshold, e.g. ISO 10816 vibration zones),
- the machine's run/trip status from the PLC.

Per sensor, the health index is how far the recent (median-filtered) reading
has travelled from baseline toward its alarm limit, clipped to [0, 1]. The
machine index is the criticality-weighted mean of its sensors (weights from
the machine's FMEA criticality, ``degradation_weight``; equal weights if none
are given), the usual way a condition-monitoring health index is rolled up.
Sensors without a published limit do not contribute.

The estimated phase uses fixed zones on that index; it is an estimate and is
labelled as one everywhere it is shown.
"""
from __future__ import annotations

from collections import deque
from statistics import median

# Zones on the index (fraction of the way from baseline to the alarm limit).
HEALTHY_MAX = 0.25
DEGRADING_MAX = 0.90
MEDIAN_WINDOW = 5


def estimate_phase(health_index: float | None, tripped: bool) -> str:
    """Phase as the plant would infer it. A trip is observable; the rest is zoned."""
    if tripped:
        return "FAILED"
    if health_index is None or health_index < HEALTHY_MAX:
        return "HEALTHY"
    if health_index < DEGRADING_MAX:
        return "DEGRADING"
    return "ANOMALY"


class HealthIndexEstimator:
    """Per-machine running estimate of condition from observable data only."""

    def __init__(self, machine_config: dict | None):
        self._limits: dict[str, tuple[float, float]] = {}
        self._weights: dict[str, float] = {}
        for name, spec in ((machine_config or {}).get("sensors") or {}).items():
            mu = spec.get("nominal_mu")
            limit = spec.get("warning_threshold")
            if limit is None:
                limit = spec.get("critical_threshold")
            if mu is None or limit is None or limit == mu:
                continue
            self._limits[name] = (float(mu), float(limit))
            self._weights[name] = float(spec.get("degradation_weight") or 1.0)
        self._recent: dict[str, deque] = {n: deque(maxlen=MEDIAN_WINDOW) for n in self._limits}
        self._sensor_hi: dict[str, float] = {}

    @property
    def monitored_sensors(self) -> list[str]:
        return list(self._limits)

    def sensor_index(self, sensor_name: str, value: float) -> float | None:
        """Index of a single (already filtered) value, or None if no limit is known."""
        if sensor_name not in self._limits:
            return None
        mu, limit = self._limits[sensor_name]
        return max(0.0, min(1.0, (float(value) - mu) / (limit - mu)))

    def update(self, sensor_name: str, value) -> float | None:
        """Add one reading and return the machine-level index (None until any data)."""
        if sensor_name in self._recent and value is not None:
            try:
                v = float(value)
            except (TypeError, ValueError):
                return self.value
            buf = self._recent[sensor_name]
            buf.append(v)
            self._sensor_hi[sensor_name] = self.sensor_index(sensor_name, median(buf))
        return self.value

    @property
    def value(self) -> float | None:
        if not self._sensor_hi:
            return None
        total = sum(self._weights[n] for n in self._sensor_hi)
        return sum(self._weights[n] * hi for n, hi in self._sensor_hi.items()) / total

    def reset(self) -> None:
        for buf in self._recent.values():
            buf.clear()
        self._sensor_hi.clear()
