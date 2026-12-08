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
    return {"t": t[m], "x": x[m], "y": y[m], "row": row, "t0": t0, "t1": t1, "number": number}


def driven_distance(an, ref: dict) -> float:
    """Distance the reference car really drove on that lap: integral of its speed over the lap (independent of the X/Y positions)."""
    car = an.session.car_data[ref["number"]]
    t = td_seconds(car["SessionTime"])
    v = car["Speed"].to_numpy(float) / 3.6
    m = (t >= ref["t0"]) & (t <= ref["t1"])
    if m.sum() < 4:
        return float("nan")
    integrate = getattr(np, "trapezoid", None) or np.trapz
    return float(integrate(v[m], t[m]))


def _lap_numbers(an, row) -> dict:
    """Driven distance (speed integral), position path and update interval of one lap of one car."""
    ses = an.session
    number = str(row["DriverNumber"])
    t0, t1 = (float(td_seconds(pd.Series([row[c]]))[0]) for c in ("LapStartTime", "Time"))
    t, x, y, _ = pos_arrays(ses.pos_data[number])
    m = (t > t0) & (t < t1)
    xy = np.column_stack([x[m], y[m]])
    moved = np.r_[True, np.hypot(*np.diff(xy, axis=0).T) >= 0.5]  # first sample of every new position fix
    fx, ft = xy[moved], t[m][moved]
    path = float(np.hypot(*np.diff(fx, axis=0).T).sum()) if len(fx) > 1 else float("nan")
    car = ses.car_data[number]
    ct, v = td_seconds(car["SessionTime"]), car["Speed"].to_numpy(float) / 3.6
    cm = (ct >= t0) & (ct <= t1)
    integrate = getattr(np, "trapezoid", None) or np.trapz
    return {
        "driver": row["Driver"],
        "lap": int(row["LapNumber"]),
        "lap_time": t1 - t0,
        "driven": float(integrate(v[cm], ct[cm])) if cm.sum() > 3 else float("nan"),
        "path": path,
        "fixes": fx,
        "fix_dt": float(np.median(np.diff(ft))) if len(ft) > 2 else float("nan"),
        "car_dt": float(np.median(np.diff(ct[cm]))) if cm.sum() > 3 else float("nan"),
    }


def clean_laps(an, n: int = 10, per_driver: int = 2) -> list:
    """The cleanest timed laps of the race (green flag, accurate, no pit in/out), fastest first, at most `per_driver` per car."""
    laps = an.session.laps.dropna(subset=["LapStartTime", "Time", "LapTime"])
    laps = laps[laps["PitInTime"].isna() & laps["PitOutTime"].isna() & (laps["LapNumber"] > 1)]
    if "IsAccurate" in laps:
        laps = laps[laps["IsAccurate"] == True]  # noqa: E712
    if "TrackStatus" in laps:
        laps = laps[laps["TrackStatus"].astype(str) == "1"]
    out, used = [], {}
    for _, row in laps.sort_values("LapTime").iterrows():
        k = str(row["DriverNumber"])
        if used.get(k, 0) < per_driver and k in an.session.pos_data and k in an.session.car_data:
            out.append(row)
            used[k] = used.get(k, 0) + 1
        if len(out) >= n:
            break
    return out


def many_laps(an) -> dict:
    """The same distance check over several laps and cars: is the shortfall systematic or a one-lap accident?"""
    rows = [_lap_numbers(an, r) for r in clean_laps(an)]
    ratio = np.array([r["path"] / r["driven"] for r in rows])
    driven = np.array([r["driven"] for r in rows])
    allfix = np.vstack([r["fixes"] for r in rows])
    distinct = len(np.unique(np.round(allfix).astype(int), axis=0))
    per_lap = np.mean([len(r["fixes"]) for r in rows])
    return {
        "rows": rows,
        "fixes": allfix,
        "lattice": f"{distinct} distinct locations (1 m grid) in {len(allfix)} fixes of {len(rows)} laps ({per_lap:.0f} fixes per lap; "
        f"a continuous feed gives about one new location per fix, a shared fixed set gives about {per_lap:.0f})",
        "ratio": f"median {np.nanmedian(ratio):.3f}, range {np.nanmin(ratio):.3f}-{np.nanmax(ratio):.3f}",
        "driven": f"median {np.nanmedian(driven):.0f} m, range {np.nanmin(driven):.0f}-{np.nanmax(driven):.0f} m",
        "fix_dt": f"median {np.nanmedian([r['fix_dt'] for r in rows]):.2f} s between two different position fixes",
        "car_dt": f"median {np.nanmedian([r['car_dt'] for r in rows]):.2f} s between car-data samples",
    }


def position_speed_lag(an, ref: dict, max_lag_s: float = 4.0) -> str:
    """Time offset between the position feed and the car-data feed: speed from consecutive position fixes against the Speed channel."""
    t, x, y = ref["t"], ref["x"], ref["y"]
    moved = np.r_[True, np.hypot(np.diff(x), np.diff(y)) >= 0.5]
    ft, fx, fy = t[moved], x[moved], y[moved]
    if len(ft) < 20:
        return "too few position fixes"
    mid, v_pos = 0.5 * (ft[1:] + ft[:-1]), np.hypot(np.diff(fx), np.diff(fy)) / np.diff(ft)
    car = an.session.car_data[ref["number"]]
    ct, v = td_seconds(car["SessionTime"]), car["Speed"].to_numpy(float) / 3.6
    best = (-2.0, 0.0)
    for lag in np.arange(-max_lag_s, max_lag_s + 1e-9, 0.25):
        c = np.corrcoef(v_pos, np.interp(mid + lag, ct, v))[0, 1]
        if np.isfinite(c) and c > best[0]:
            best = (c, lag)
    return f"{best[1]:+.2f} s (correlation {best[0]:.2f}; position time + offset = car-data time)"


def _kabsch(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation R and shift t with a @ R.T + t close to b (least squares, no scaling)."""
    ca, cb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    r = vt.T @ np.diag([1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    return r, cb - ca @ r.T


def _to_ring(pts: np.ndarray, ring: np.ndarray) -> np.ndarray:
    d = np.hypot(pts[:, None, 0] - ring[None, :, 0], pts[:, None, 1] - ring[None, :, 1])
    return d.min(axis=1)


def compare_frames(fixes: np.ndarray, ring: np.ndarray) -> dict:
    """Do these fixes lie on that ring as they are (same coordinate frame), or after the best rotation + shift (ICP)?"""
    plain = _to_ring(fixes, ring)
    best = None
    for deg in range(0, 360, 15):  # several starting angles: ICP only finds the nearest minimum
        th = np.radians(deg)
        r = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        t = ring.mean(0) - fixes.mean(0) @ r.T
        for _ in range(40):
            p = fixes @ r.T + t
            nn = ring[np.hypot(p[:, None, 0] - ring[None, :, 0], p[:, None, 1] - ring[None, :, 1]).argmin(axis=1)]
            r2, t2 = _kabsch(fixes, nn)
            if np.allclose(r2, r, atol=1e-6) and np.allclose(t2, t, atol=1e-3):
                break
            r, t = r2, t2
        res = _to_ring(fixes @ r.T + t, ring)
        if best is None or np.median(res) < np.median(best[0]):
            best = (res, r, t)
    res, r, t = best
    return {
        "as recorded: distance of the fixes to the ring": f"median {np.median(plain):.0f} m, p95 {np.percentile(plain, 95):.0f} m",
        "after best rotation + shift": f"median {np.median(res):.0f} m, p95 {np.percentile(res, 95):.0f} m",
        "rotation / shift": f"{np.degrees(np.arctan2(r[1, 0], r[0, 0])):+.1f} deg / ({t[0]:+.0f}, {t[1]:+.0f}) m",
    }


def describe(an) -> dict:
    ses, tr = an.session, an.track
    ref = reference_lap(an)
    t, x, y = ref["t"], ref["x"], ref["y"]
    step = np.hypot(np.diff(x), np.diff(y))
    heading = np.arctan2(np.diff(tr.y, append=tr.y[0]), np.diff(tr.x, append=tr.x[0]))
    turn = np.degrees(np.abs((np.diff(heading, append=heading[0]) + np.pi) % (2 * np.pi) - np.pi))
    driven = driven_distance(an, ref)
    many = many_laps(an)
    raw_len = float(step.sum())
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
        "raw lap path length [m]": f"{raw_len:.0f}",
        "distance driven, integral of speed [m]": f"{driven:.0f}",
        "raw path / driven distance": f"{raw_len / driven:.3f}   (healthy sessions: about 0.97-1.00)",
        "same check, 10 clean laps of several cars": many["ratio"],
        "driven distance over those laps": many["driven"],
        "position fixes / car data": f"{many['fix_dt']}; {many['car_dt']}",
        "distinct fix locations over those laps": many["lattice"],
        "position feed vs speed feed, time offset": position_speed_lag(an, ref),
        "track length [m] / nodes": f"{tr.length_m:.0f} / {tr.n}",
        "ring length / driven distance": f"{tr.length_m / driven:.3f}",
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
    analysers: list = []
    for ax, year in zip(axes[0], a.years, strict=True):
        handler.lines.clear()
        print(f"\n===== {a.event} {year} =====")
        an = SessionAnalyser(year, a.event, "R")
        analysers.append((year, an))
        d = describe(an)
        for k, v in d.items():
            print(f"{k:46s} {v}")
        print("  per lap:  driver lap  lap time  driven   position path  path/driven  fix interval")
        for r in many_laps(an)["rows"]:
            print(
                f"            {r['driver']:>6s} {r['lap']:3d} {r['lap_time']:8.3f} {r['driven']:8.0f} {r['path']:14.0f} {r['path'] / r['driven']:12.3f} {r['fix_dt']:11.2f} s"
            )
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
    for year, an in analysers[1:]:
        print(f"\n===== {year} position fixes against the {analysers[0][0]} ring =====")
        for k, v in compare_frames(
            many_laps(an)["fixes"], np.column_stack([analysers[0][1].track.x, analysers[0][1].track.y])
        ).items():
            print(f"{k:46s} {v}")
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)
    print(f"\nfigure: {a.out}")


if __name__ == "__main__":
    main()
