"""Agreement between the predicted and the real strategy of a car (pure Python, no torch: easy to test).

A *stop* is ``{"lap": int, "compound": str}``: the car pits at the end of that lap and leaves on that compound.
"""

from __future__ import annotations


def match_stops(predicted: list[dict], actual: list[dict], tol: int) -> list[tuple[int, int, int]]:
    """One-to-one pairing of predicted and real stops at most `tol` laps apart, closest pairs first.

    Returns (index in predicted, index in actual, |lap difference|)."""
    pairs = sorted(
        (abs(p["lap"] - a["lap"]), i, j)
        for i, p in enumerate(predicted)
        for j, a in enumerate(actual)
        if abs(p["lap"] - a["lap"]) <= tol
    )
    used_p: set[int] = set()
    used_a: set[int] = set()
    out = []
    for d, i, j in pairs:
        if i in used_p or j in used_a:
            continue
        used_p.add(i)
        used_a.add(j)
        out.append((i, j, d))
    return out


def lap_compounds(stops: list[dict], total_laps: int, start: str | None) -> list[str | None]:
    """Compound on every lap 1..total_laps: `start` until the first stop, then the compound the stop leaves on."""
    seq: list[str | None] = []
    cur, k = start, 0
    ordered = sorted(stops, key=lambda s: s["lap"])
    for lap in range(1, total_laps + 1):
        while k < len(ordered) and lap > ordered[k]["lap"]:  # a stop at the end of lap L changes the tyre from lap L+1
            cur = ordered[k]["compound"]
            k += 1
        seq.append(cur)
    return seq


def _ratio(a: float, b: float) -> float | None:
    return a / b if b else None


def overlap(predicted: list[dict], actual: list[dict], total_laps: int, start: str | None, tol: int = 3) -> dict:
    """Overlap of one car's predicted and real strategy.

    matched    one-to-one pairs of a predicted and a real stop at most `tol` laps apart
    recall     matched / real stops;  precision  matched / predicted stops
    overlap    2 * matched / (real + predicted): 1 = the same set of stops, 0 = no common stop
    tyre_ok    matched stops whose predicted compound equals the real one
    lap_overlap  share of the race laps on which the predicted and the real strategy have the same compound
               (needs the starting tyre; None if it is unknown)
    """
    pairs = match_stops(predicted, actual, tol)
    m, r, p = len(pairs), len(actual), len(predicted)
    tyre_ok = sum(1 for i, j, _ in pairs if predicted[i]["compound"] == actual[j]["compound"])
    lap_overlap = None
    if start and total_laps > 0:
        a, b = lap_compounds(predicted, total_laps, start), lap_compounds(actual, total_laps, start)
        lap_overlap = sum(x == y for x, y in zip(a, b, strict=True)) / total_laps
    return {
        "real": r,
        "predicted": p,
        "matched": m,
        "recall": _ratio(m, r),
        "precision": _ratio(m, p),
        "overlap": _ratio(2 * m, r + p),
        "tyre_ok": tyre_ok,
        "tyre_rate": _ratio(tyre_ok, m),
        "mae": _ratio(sum(d for _, _, d in pairs), m),
        "lap_overlap": lap_overlap,
    }


def pool(rows: list[dict]) -> dict:
    """The whole field: stops are pooled over all cars (so a car with many stops weighs more), the lap overlap is the mean over cars."""
    r, p, m = (sum(x[k] for x in rows) for k in ("real", "predicted", "matched"))
    tyre_ok = sum(x["tyre_ok"] for x in rows)
    errs = [x["mae"] * x["matched"] for x in rows if x["mae"] is not None]
    laps = [x["lap_overlap"] for x in rows if x["lap_overlap"] is not None]
    return {
        "real": r,
        "predicted": p,
        "matched": m,
        "recall": _ratio(m, r),
        "precision": _ratio(m, p),
        "overlap": _ratio(2 * m, r + p),
        "tyre_ok": tyre_ok,
        "tyre_rate": _ratio(tyre_ok, m),
        "mae": _ratio(sum(errs), m),
        "lap_overlap": _ratio(sum(laps), len(laps)),
        "cars": len(rows),
    }
