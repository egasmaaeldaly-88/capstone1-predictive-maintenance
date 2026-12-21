import json
import sys
import numpy as np


def psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    bins = np.percentile(expected, np.linspace(0, 100, buckets + 1))
    bins[0], bins[-1] = -np.inf, np.inf
    exp_pct = np.clip(np.histogram(expected, bins=bins)[0] / max(len(expected), 1), 1e-6, 1)
    act_pct = np.clip(np.histogram(actual, bins=bins)[0] / max(len(actual), 1), 1e-6, 1)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def main() -> int:
    if len(sys.argv) != 3:
        print("Usage: python scripts/check_drift.py <reference.json> <current.json>")
        return 1
    with open(sys.argv[1], encoding="utf-8") as f:
        ref = json.load(f)
    with open(sys.argv[2], encoding="utf-8") as f:
        cur = json.load(f)
    report = {}
    for k, vals in ref.items():
        if k in cur:
            score = psi(np.asarray(vals, dtype=float), np.asarray(cur[k], dtype=float))
            status = "ok" if score < 0.1 else ("moderate_drift" if score < 0.25 else "high_drift")
            report[k] = {"psi": round(score, 4), "status": status}
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())