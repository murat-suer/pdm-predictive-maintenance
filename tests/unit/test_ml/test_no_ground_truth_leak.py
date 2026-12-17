"""Guards against the simulator's hidden ground truth reaching the ML side."""
from datetime import datetime, timedelta

import numpy as np

from src.data_generator.machines import MACHINE_CONFIGS
from src.ml.health_index import HealthIndexEstimator, estimate_phase
from src.ml.model_card import compute_rul_holdout_metrics
from src.ml.rul_predictor import failure_events


class TestHealthIndexEstimator:
    def test_nominal_readings_are_healthy(self):
        est = HealthIndexEstimator(MACHINE_CONFIGS["AC-201"])
        for name in est.monitored_sensors:
            mu = MACHINE_CONFIGS["AC-201"]["sensors"][name]["nominal_mu"]
            for _ in range(5):
                est.update(name, mu)
        assert est.value == 0.0
        assert estimate_phase(est.value, tripped=False) == "HEALTHY"

    def test_readings_at_alarm_limit_are_anomaly(self):
        cfg = MACHINE_CONFIGS["AC-201"]
        est = HealthIndexEstimator(cfg)
        for name in est.monitored_sensors:
            for _ in range(5):
                est.update(name, cfg["sensors"][name]["warning_threshold"])
        assert est.value == 1.0
        assert estimate_phase(est.value, tripped=False) == "ANOMALY"

    def test_decreasing_sensor_direction_is_handled(self):
        # oil_pressure falls toward its warning limit as the machine wears.
        cfg = MACHINE_CONFIGS["AC-201"]
        est = HealthIndexEstimator(cfg)
        spec = cfg["sensors"]["oil_pressure"]
        midway = (spec["nominal_mu"] + spec["warning_threshold"]) / 2
        assert abs(est.sensor_index("oil_pressure", midway) - 0.5) < 1e-9

    def test_single_spike_is_filtered(self):
        cfg = MACHINE_CONFIGS["AC-201"]
        est = HealthIndexEstimator(cfg)
        spec = cfg["sensors"]["vibration_rms"]
        for v in [spec["nominal_mu"]] * 4 + [spec["warning_threshold"] * 2]:
            est.update("vibration_rms", v)
        assert est.value == 0.0

    def test_trip_is_the_only_way_to_failed(self):
        assert estimate_phase(1.0, tripped=False) == "ANOMALY"
        assert estimate_phase(0.0, tripped=True) == "FAILED"


class TestPipelineDropsGroundTruth:
    def test_simulator_keys_are_stripped_before_use(self, monkeypatch):
        import json

        from src.ml import pipeline

        seen = {}

        def fake_dropout(payload, r, states):
            seen.update(payload)

        monkeypatch.setattr(pipeline, "_record_sensor_dropout", fake_dropout)
        payload = {
            "machine_id": "AC-201", "sensor_name": "vibration_rms", "value": 2.5,
            "present": False, "phase": "ANOMALY", "degradation_level": 0.9,
            "operational_seconds": 1234.0, "machine_status": "RUNNING",
        }
        pipeline.process_event(
            b"1-0", {b"payload": json.dumps(payload).encode(), b"timestamp": b""},
            {}, {}, None, {}, None, {}, pipeline.PipelineState(),
        )
        assert "degradation_level" not in seen
        assert "operational_seconds" not in seen
        # The streamed ground-truth phase is replaced by the estimate.
        assert seen["phase"] == "HEALTHY"

    def test_generator_stream_payload_has_no_ground_truth(self):
        import inspect

        from src.data_generator import runner

        src = inspect.getsource(runner.ReadingSink.__call__)
        payload_block = src[src.index("payload = {"): src.index("}", src.index("payload = {"))]
        assert '"degradation_level"' not in payload_block
        assert '"phase"' not in payload_block


class TestFailureEvents:
    def test_onsets_and_previous_event_end(self):
        t0 = datetime(2026, 1, 1)
        rows = [(t0 + timedelta(minutes=i), p) for i, p in enumerate(
            ["HEALTHY", "DEGRADING", "FAILED", "FAILED", "HEALTHY", "ANOMALY", "FAILED"]
        )]
        events = failure_events(rows)
        assert [e[0] for e in events] == [t0 + timedelta(minutes=2), t0 + timedelta(minutes=6)]
        assert events[0][1] is None
        assert events[1][1] == t0 + timedelta(minutes=3)


class TestLeaveLastEventOut:
    def test_single_event_is_not_measured(self):
        X = np.random.default_rng(0).normal(size=(100, 3))
        out = compute_rul_holdout_metrics(X, np.arange(100.0), groups=np.zeros(100, dtype=int))
        assert out["status"] == "insufficient_events"
        assert out["split_method"] == "leave_last_event_out"

    def test_held_out_event_is_the_latest_and_disjoint(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(120, 3))
        y = rng.uniform(0, 24, size=120)
        groups = np.repeat([0, 1, 2], 40)
        out = compute_rul_holdout_metrics(X, y, groups=groups)
        assert out["status"] == "measured"
        assert out["holdout_n_test"] == 40
        assert out["holdout_n_train"] == 80
        assert out["holdout_n_events_train"] == 2
