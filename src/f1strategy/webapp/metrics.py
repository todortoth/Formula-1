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


def stints(stops: list[dict], total_laps: int, start: str | None) -> list[dict]:
    """Stints of a strategy as inclusive lap ranges: `start` until the first stop, then the compound each stop leaves on.

    A stop at the end of lap L ends a stint at lap L; the next stint starts on lap L + 1."""
    out: list[dict] = []
    first, compound = 1, start
    for stop in sorted(stops, key=lambda x: x["lap"]):
        last = min(stop["lap"], total_laps)
        if last >= first:
            out.append({"compound": compound, "first": first, "last": last})
            first = last + 1
        compound = stop["compound"]
    if first <= total_laps:
        out.append({"compound": compound, "first": first, "last": total_laps})
    return out


def _inter(a: dict, b: dict) -> int:
    return max(0, min(a["last"], b["last"]) - max(a["first"], b["first"]) + 1)


def _len(x: dict) -> int:
    return x["last"] - x["first"] + 1


def stint_overlap(predicted: list[dict], actual: list[dict], total_laps: int, start: str | None) -> dict:
    """How much the stints of the predicted strategy overlap the stints of the real one.

    Real and predicted stints on the same compound are paired one-to-one, largest common lap range first. A pair scores
    2 * common laps / (laps of the real stint + laps of the predicted stint), so a stint that is shifted or too long or too short is
    penalised on both sides (real 11-18 vs predicted 13-20 on the same tyre: 2 * 6 / 16 = 75 %). A stint without a partner scores 0.
    The whole strategy pools all stints: 2 * common laps / (real stint laps + predicted stint laps), where both sums equal the
    race length, i.e. the share of the race spent in the same stint on both sides.
    """
    real, pred = stints(actual, total_laps, start), stints(predicted, total_laps, start)
    cand = sorted(
        (-_inter(r, p), i, j)
        for i, r in enumerate(real)
        for j, p in enumerate(pred)
        if r["compound"] == p["compound"] and _inter(r, p) > 0
    )
    pair: dict[int, int] = {}
    taken: set[int] = set()
    for _, i, j in cand:
        if i not in pair and j not in taken:
            pair[i] = j
            taken.add(j)
    detail, common = [], 0
    for i, r in enumerate(real):
        j = pair.get(i)
        p = pred[j] if j is not None else None
        n = _inter(r, p) if p else 0
        common += n
        detail.append(
            {
                "compound": r["compound"],
                "real": [r["first"], r["last"]],
                "predicted": [p["first"], p["last"]] if p else None,
                "common": n,
                "overlap": 2 * n / (_len(r) + _len(p)) if p else 0.0,
            }
        )
    detail += [
        {"compound": p["compound"], "real": None, "predicted": [p["first"], p["last"]], "common": 0, "overlap": 0.0}
        for j, p in enumerate(pred)
        if j not in taken
    ]
    laps = sum(_len(r) for r in real) + sum(_len(p) for p in pred)
    return {"stints": detail, "common_laps": common, "laps": laps, "overlap": _ratio(2 * common, laps)}


def _ratio(a: float, b: float) -> float | None:
    return a / b if b else None


def overlap(predicted: list[dict], actual: list[dict], total_laps: int, start: str | None, tol: int = 3) -> dict:
    """Overlap of one car's predicted and real strategy.

    matched    one-to-one pairs of a predicted and a real stop at most `tol` laps apart
    recall     matched / real stops;  precision  matched / predicted stops
    overlap    2 * matched / (real + predicted): 1 = the same set of stops, 0 = no common stop
    tyre_ok    matched stops whose predicted compound equals the real one
    stint_overlap  how much the stints overlap (see `stint_overlap`); `stints` lists every stint with its own score
    """
    pairs = match_stops(predicted, actual, tol)
    m, r, p = len(pairs), len(actual), len(predicted)
    tyre_ok = sum(1 for i, j, _ in pairs if predicted[i]["compound"] == actual[j]["compound"])
    st = (
        stint_overlap(predicted, actual, total_laps, start)
        if total_laps > 0
        else {"stints": [], "common_laps": 0, "laps": 0, "overlap": None}
    )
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
        "stint_overlap": st["overlap"],
        "stints": st["stints"],
        "stint_common": st["common_laps"],
        "stint_laps": st["laps"],
    }


def pool(rows: list[dict]) -> dict:
    """The whole field: stops and stint laps are pooled over all cars (so a car with many stops weighs more)."""
    r, p, m = (sum(x[k] for x in rows) for k in ("real", "predicted", "matched"))
    tyre_ok = sum(x["tyre_ok"] for x in rows)
    errs = [x["mae"] * x["matched"] for x in rows if x["mae"] is not None]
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
        "stint_overlap": _ratio(2 * sum(x["stint_common"] for x in rows), sum(x["stint_laps"] for x in rows)),
        "cars": len(rows),
    }
