"""Self-authored tiny fixtures for offline deterministic testing."""

from __future__ import annotations

import csv
from pathlib import Path


def write_beijing_fixture_csv(path: Path) -> Path:
    """Create a tiny self-authored 2-station, 72-hour Beijing-schema CSV with NA gaps."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["No", "year", "month", "day", "hour", "PM2.5", "TEMP", "PRES", "DEWP", "RAIN", "WSPM", "station"]
    rows = []
    idx = 1
    for st_i, station in enumerate(["Aotizhongxin", "Changping"]):
        for h_abs in range(72):
            day = 1 + (h_abs // 24)
            hour = h_abs % 24
            # Inject deterministic NA gaps
            pm = "NA" if (h_abs in {10, 35} and st_i == 0) else f"{40.0 + 10.0 * st_i + 0.5 * h_abs:.1f}"
            temp = "NA" if (h_abs == 15 and st_i == 1) else f"{5.0 + (hour - 12) * 0.4:.1f}"
            rows.append(
                {
                    "No": idx,
                    "year": 2013,
                    "month": 3,
                    "day": day,
                    "hour": hour,
                    "PM2.5": pm,
                    "TEMP": temp,
                    "PRES": "1015.0",
                    "DEWP": "-2.0",
                    "RAIN": "0.0",
                    "WSPM": "2.1",
                    "station": station,
                }
            )
            idx += 1
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return path
