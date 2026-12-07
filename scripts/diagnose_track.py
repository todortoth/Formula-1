"""Why does the reconstructed track of one season look different from another's?

    python scripts/diagnose_track.py "Hungarian Grand Prix" 2025 2026            # compare the same race in two seasons
    python scripts/diagnose_track.py "Hungarian Grand Prix" 2024 2025 2026 --out hungary.png

For every season it rebuilds the session exactly as the GIFs do (``SessionAnalyser``), prints the numbers that decide the shape of
the track (reference lap, position sampling rate, unit/scale, closure of the lap, kinkiness of the resampled ring, DRS channel,
sector/circuit info, every warning the track model logged) and draws the raw position samples of the reference lap next to the
resampled 10 m ring, one panel per season.
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from f1strategy.session import SessionAnalyser
from f1strategy.utils import pos_arrays, td_seconds


class _Collect(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(f"{record.levelname}: {record.getMessage()}")


def reference_lap(an) -> dict:
    """Raw position samples of the lap the track was built from, plus the numbers that describe them."""
    ses, tr = an.session, an.track
    code, lap_no = tr.meta["reference_driver"], tr.meta["reference_lap"]
    number = next(n for n, c in an._driver_map.items() if c == code)
    row = ses.laps[(ses.laps["Driver"] == code) & (ses.laps["LapNumber"] == lap_no)].iloc[0]
    t, x, y, _ = pos_arrays(ses.pos_data[number])
    t0, t1 = (float(td_seconds(pd.Series([row[c]]))[0]) for c in ("LapStartTime", "Time"))
    m = (t > t0) & (t < t1)
    return {"t": t[m], "x": x[m], "y": y[m], "row": row, "t0": t0, "t1": t1}


def describe(an) -> dict:
    ses, tr = an.session, an.track
    ref = reference_lap(an)
    t, x, y = ref["t"], ref["x"], ref["y"]
    step = np.hypot(np.diff(x), np.diff(y))
    heading = np.arctan2(np.diff(tr.y, append=tr.y[0]), np.diff(tr.x, append=tr.x[0]))
    turn = np.degrees(np.abs((np.diff(heading, append=heading[0]) + np.pi) % (2 * np.pi) - np.pi))
    drs_vals: set = set()
    for car in list(ses.car_data.values())[:6]:
        if "DRS" in car:
            drs_vals |= {int(v) for v in np.unique(car["DRS"].to_numpy()) if np.isfinite(v)}
    info = getattr(ses, "_circuit_info", None)
    return {
        "event": str(ses.event["EventName"]) if hasattr(ses, "event") else "session",
        "reference lap": f"{tr.meta['reference_driver']} lap {tr.meta['reference_lap']} ({tr.meta['reference_lap_time_s']:.3f} s), "
        f"TrackStatus {ref['row'].get('TrackStatus')}, IsAccurate {ref['row'].get('IsAccurate')}",
        "position samples in that lap": f"{len(t)}  (median dt {np.median(np.diff(t)):.3f} s, median step {np.median(step):.1f} m, p95 step {np.percentile(step, 95):.1f} m)",
        "raw lap path length [m]": f"{step.sum():.0f}",
        "track length [m] / nodes": f"{tr.length_m:.0f} / {tr.n}",
        "x / y extent of the ring [m]": f"{np.ptp(tr.x):.0f} x {np.ptp(tr.y):.0f}",
        "lap closure gap first-last [m]": f"{np.hypot(x[-1] - x[0], y[-1] - y[0]):.1f}",
        "turn between neighbouring 10 m nodes [deg]": f"median {np.median(turn):.2f}, p99 {np.percentile(turn, 99):.1f}, share > 15 deg {np.mean(turn > 15):.1%}",
        "DRS channel values (first 6 cars)": sorted(drs_vals) or "none",
        "DRS zones found": int(tr.drs_zone.max()),
        "sector ends [m]": tuple(round(v) for v in tr.sector_end_s) if tr.sector_end_s else None,
        "corners / marshal sectors": f"{int((tr.corner_number > 0).sum())} / {len(np.unique(tr.marshal_sector[tr.marshal_sector >= 0]))}",
        "circuit info object": "present" if info is not None else "not loaded",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("event", help='event name as FastF1 knows it, e.g. "Hungarian Grand Prix"')
    ap.add_argument("years", nargs="+", type=int)
    ap.add_argument("--out", default="track_compare.png")
    a = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    handler = _Collect()
    logging.getLogger("f1strategy").addHandler(handler)
    logging.getLogger("f1strategy").setLevel(logging.INFO)
    fig, axes = plt.subplots(1, len(a.years), figsize=(5.2 * len(a.years), 5.2), squeeze=False)
    for ax, year in zip(axes[0], a.years, strict=True):
        handler.lines.clear()
        print(f"\n===== {a.event} {year} =====")
        an = SessionAnalyser(year, a.event, "R")
        d = describe(an)
        for k, v in d.items():
            print(f"{k:46s} {v}")
        for line in handler.lines:
            print("  log>", line)
        ref = reference_lap(an)
        ax.plot(an.track.x, an.track.y, "-", color="#d00000", lw=1.2, label="10 m ring")
        ax.plot(ref["x"], ref["y"], ".", color="#444", ms=3, label="raw samples")
        ax.plot(an.track.x[0], an.track.y[0], "s", color="black", ms=7, label="start/finish")
        ax.set_aspect("equal")
        ax.set_title(f"{year}: {len(ref['x'])} samples, {an.track.length_m:.0f} m", fontsize=10)
        ax.legend(fontsize=7, loc="best")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)
    print(f"\nfigure: {a.out}")


if __name__ == "__main__":
    main()
