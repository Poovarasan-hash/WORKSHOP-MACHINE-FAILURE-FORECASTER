"""Generate a clearly labeled SYNTHETIC demonstration CSV for platform testing.

This dataset is ONLY for local demo, acceptance tests (AT-01, AT-02, AT-03),
and checkpoint walkthroughs. It is NOT real industrial factory data.
For real-world benchmarking, upload a public dataset such as AI4I 2020.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd


def generate_synthetic_demo_csv(output_path: Path | None = None, seed: int = 42) -> Path:
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    start_time = datetime(2026, 1, 1, 8, 0, 0)

    # 7 machines with failure history + maintenance resets, 1 brand-new machine (AT-02)
    machines = [
        ("M-101", 60, True, [24, 48]),
        ("M-102", 60, True, [18, 42]),
        ("M-103", 60, True, [30]),
        ("M-104", 60, True, [22, 50]),
        ("M-105", 60, True, [36]),
        ("M-106", 60, True, [28]),
        ("M-107", 60, True, [20, 44]),
        ("M-NEW-01", 18, False, []),  # No failure history for AT-02
    ]

    for mid, n_steps, has_failures, fault_steps in machines:
        op_hours = 100.0 if mid != "M-NEW-01" else 12.0
        wear = 0.0
        fault_set = set(fault_steps)
        maint_set = {fs + 2 for fs in fault_steps if fs + 2 < n_steps}
        # Add one preventive maintenance reset for M-101 early on
        if mid == "M-101":
            maint_set.add(12)

        for step in range(n_steps):
            ts = start_time + timedelta(hours=step * 12)
            op_hours += 12.0
            is_maint = int(step in maint_set)
            if is_maint:
                wear = 0.0  # Vibration resets after maintenance (AT-01)

            # Gradual wear ramp toward fault
            wear += float(rng.uniform(0.06, 0.14))
            if has_failures and any(0 <= fs - step <= 5 for fs in fault_steps):
                wear += 0.45

            temp = 62.0 + 18.0 * min(wear, 2.0) + float(rng.normal(0, 1.8))
            vib = 2.0 + 2.4 * min(wear, 2.2) + float(rng.normal(0, 0.22))
            load = 60.0 + 15.0 * np.sin(step / 5.0) + 8.0 * min(wear, 1.5) + float(rng.normal(0, 2.5))

            is_fault = int(step in fault_set)
            fault_date_val = ts.isoformat() if is_fault else ""
            # Right-censor the final observation for non-failing machines
            censor = int(step == n_steps - 1 and not is_fault)

            rows.append(
                {
                    "machine_id": mid,
                    "timestamp": ts.isoformat(),
                    "operating_hours": round(op_hours, 1),
                    "temperature": round(max(45.0, temp), 2),
                    "vibration": round(max(0.8, vib), 3),
                    "load": round(float(np.clip(load, 20.0, 100.0)), 2),
                    "maintenance_event": is_maint,
                    "fault_date": fault_date_val,
                    "censoring_flag": censor,
                }
            )

    out = output_path or (Path(__file__).resolve().parent / "workshop_demo_synthetic.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


if __name__ == "__main__":
    p = generate_synthetic_demo_csv()
    print(f"Generated synthetic demonstration CSV at: {p}")
