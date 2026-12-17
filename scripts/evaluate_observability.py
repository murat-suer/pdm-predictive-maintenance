"""Score the ML side's observable condition estimate against simulator ground truth.

The live ML and decision layers never see the simulator's true degradation or
phase (see ``src/ml/health_index.py``). This script answers the obvious next
question: how good is what they *can* see?

It runs the physics simulation in-process at high speed (no Redis, no DB),
feeds only observable fields (sensor value, PLC trip status) to
``HealthIndexEstimator``, keeps the hidden truth on the side, and reports:

- rank correlation between the observable health index and true degradation,
- confusion matrix of estimated vs true phase,
- per-failure warning lead time (how long before the trip the estimate left
  HEALTHY) and the share of failures with no warning at all,
- RUL error of the observable Weibull estimate against the true time to
  failure, next to the old ground-truth ("oracle") estimate the live path used
  to receive, so the size of the former leak is visible.

Usage:
    python scripts/evaluate_observability.py --seconds 300 --speed 5000 --out eval.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_generator.independent_scheduler import SimulationEngine  # noqa: E402
from src.data_generator.machines import ANOMALY_SCENARIOS, MACHINE_CONFIGS  # noqa: E402
from src.ml.health_index import HealthIndexEstimator, estimate_phase  # noqa: E402

PHASES = ["HEALTHY", "DEGRADING", "ANOMALY", "FAILED"]
RUL_HORIZON_H = 48.0  # score RUL only where it matters for scheduling


def weibull_rul(d: float | None, beta: float, eta_h: float) -> float | None:
    """Remaining life at degradation/health level d (failure declared at 0.95)."""
    if d is None:
        return None
    d = max(0.0, min(float(d), 0.9499))
    consumed = (np.log(1.0 - d) / np.log(0.05)) ** (1.0 / beta)
    return max(0.0, eta_h * (1.0 - consumed))


async def simulate(seconds: float, speed: float, seed: int) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    onsets: dict[str, list[float]] = defaultdict(list)
    estimators = {mid: HealthIndexEstimator(cfg) for mid, cfg in MACHINE_CONFIGS.items()}
    last_true_phase: dict[str, str] = {}
    loop = asyncio.get_running_loop()
    holder: dict = {}

    async def on_readings(readings):
        engine = holder["engine"]
        for r in readings:
            mid = r.machine_id
            truth = engine.states[mid]
            tripped = r.phase == "FAILED"
            hi = estimators[mid].update(r.sensor_name, r.value) if r.present else estimators[mid].value
            rows.append({
                "machine_id": mid,
                "t": r.simulated_time,
                "hi": hi,
                "phase_est": estimate_phase(hi, tripped),
                "d_true": truth.overall_degradation,
                "phase_true": r.phase,
            })
            if tripped and last_true_phase.get(mid) != "FAILED":
                onsets[mid].append(r.simulated_time)
                loop.call_later(0.2, engine.reset_machine, mid)
            last_true_phase[mid] = r.phase

    engine = SimulationEngine(
        machine_specs={mid: cfg["sensors"] for mid, cfg in MACHINE_CONFIGS.items()},
        speed_multiplier=speed,
        global_seed=seed,
        reading_callback=on_readings,
        anomaly_scenarios=ANOMALY_SCENARIOS,
    )
    holder["engine"] = engine
    task = asyncio.create_task(engine.run())
    await asyncio.sleep(seconds)
    await engine.stop()
    task.cancel()
    return rows, onsets


def score(rows: list[dict], onsets: dict[str, list[float]]) -> dict:
    out: dict = {"n_readings": len(rows)}

    live = [r for r in rows if r["phase_true"] != "FAILED" and r["hi"] is not None]
    rho, _ = stats.spearmanr([r["hi"] for r in live], [r["d_true"] for r in live])
    out["spearman_hi_vs_true_degradation"] = round(float(rho), 3)

    confusion = {t: dict.fromkeys(PHASES, 0) for t in PHASES}
    for r in rows:
        confusion[r["phase_true"]][r["phase_est"]] += 1
    out["phase_confusion_true_by_estimated"] = confusion

    by_machine = defaultdict(list)
    for r in rows:
        by_machine[r["machine_id"]].append(r)

    leads, unwarned = [], 0
    rul_obs, rul_oracle, rul_naive = [], [], []
    for mid, mrows in by_machine.items():
        mrows.sort(key=lambda r: r["t"])
        w = MACHINE_CONFIGS[mid]["weibull"]
        beta, eta_h = float(w["beta"]), float(w["eta"])
        prev_end = -np.inf
        for onset in onsets.get(mid, []):
            seg = [r for r in mrows if prev_end < r["t"] < onset and r["phase_true"] != "FAILED"]
            prev_end = onset
            warned = [r["t"] for r in seg if r["phase_est"] != "HEALTHY"]
            if warned:
                leads.append((onset - warned[0]) / 3600.0)
            else:
                unwarned += 1
            for r in seg:
                true_rul = (onset - r["t"]) / 3600.0
                if true_rul > RUL_HORIZON_H:
                    continue
                obs = weibull_rul(r["hi"], beta, eta_h)
                if obs is not None:
                    rul_obs.append(abs(obs - true_rul))
                rul_oracle.append(abs(weibull_rul(r["d_true"], beta, eta_h) - true_rul))
                rul_naive.append(abs(eta_h * 0.5 - true_rul))

    n_fail = sum(len(v) for v in onsets.values())
    out["failures"] = n_fail
    out["failures_with_warning"] = n_fail - unwarned
    out["warning_lead_time_hours"] = (
        {"median": round(float(np.median(leads)), 2), "p25": round(float(np.percentile(leads, 25)), 2),
         "p75": round(float(np.percentile(leads, 75)), 2)} if leads else None
    )
    out["rul_mae_hours_within_48h"] = {
        "observable_health_index": round(float(np.mean(rul_obs)), 2) if rul_obs else None,
        "former_oracle_input": round(float(np.mean(rul_oracle)), 2) if rul_oracle else None,
        "naive_half_eta_baseline": round(float(np.mean(rul_naive)), 2) if rul_naive else None,
        "n_scored": len(rul_oracle),
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seconds", type=float, default=300.0, help="wall-clock seconds to simulate")
    ap.add_argument("--speed", type=float, default=5000.0, help="simulation speed multiplier")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=None, help="write the report as JSON here")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    rows, onsets = asyncio.run(simulate(args.seconds, args.speed, args.seed))
    report = score(rows, onsets)
    report["config"] = {"seconds": args.seconds, "speed": args.speed, "seed": args.seed}
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
