"""Compute stop and stint overlap across all cached races (per race, per season, overall)."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from f1strategy.webapp import inference
from f1strategy.webapp.metrics import pool


def get_starting_compounds(race: str) -> dict[str, str]:
    """Read each driver's starting compound from FastF1 if cached (for accurate first-stint overlap)."""
    try:
        import fastf1

        from f1strategy.pretrain.data import RaceCache

        fastf1.Cache.enable_cache(str(Path.home() / "fastf1_cache"))
        meta = RaceCache(inference.CACHE / race).meta
        year, rnd = int(meta["year"]), int(meta["round"])
        sess = fastf1.get_session(year, rnd, "R")
        sess.load(laps=True, telemetry=False, weather=False, messages=False)
        first_laps = sess.laps.sort_values("LapNumber").groupby("Driver").first()
        return {
            str(drv): str(row["Compound"]).upper()
            for drv, row in first_laps.iterrows()
            if isinstance(row.get("Compound"), str) and row["Compound"]
        }
    except Exception:
        return {}


def fmt_pct(val: float | None) -> str:
    return f"{val * 100:5.1f}%" if val is not None else "   N/A"


def fmt_row(label: str, p: dict) -> str:
    mae = f"{p['mae']:.2f}" if p["mae"] is not None else "N/A"
    return (
        f"{label:<22} | cars={p['cars']:>4} | real={p['real']:>4} pred={p['predicted']:>4} match={p['matched']:>4} | "
        f"stop_ovlp={fmt_pct(p['overlap'])} (P={fmt_pct(p['precision'])}, R={fmt_pct(p['recall'])}) | "
        f"stint_ovlp={fmt_pct(p['stint_overlap'])} | tyre={fmt_pct(p['tyre_rate'])} | mae={mae}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--tol", type=int, default=3, help="Stop matching tolerance in laps")
    ap.add_argument("--years", default="2019-2026", help="e.g. '2026' or '2019-2026'")
    ap.add_argument("--no-starts", action="store_true", help="Skip FastF1 lookup for starting compounds")
    ap.add_argument("--json", type=Path, default=None, help="Path to write full JSON report")
    ap.add_argument("--csv", type=Path, default=None, help="Path to write combined CSV table")
    args = ap.parse_args()

    allowed_years: set[str] = set()
    for part in args.years.split(","):
        if "-" in part:
            a, b = map(int, part.split("-"))
            allowed_years.update(str(y) for y in range(a, b + 1))
        else:
            allowed_years.add(part.strip())

    races = sorted(
        p.parent.name
        for p in args.cache.glob("*/ft_labels.npz")
        if p.parent.name.split("_")[0] in allowed_years
    )
    if not races:
        raise SystemExit(f"No labelled races found in {args.cache} for years {args.years}")

    by_season: dict[str, list[dict]] = defaultdict(list)
    all_rows: list[dict] = []
    race_results: dict[str, dict] = {}

    print("=== PER RACE ===")
    for race in races:
        starts = None if args.no_starts else get_starting_compounds(race)
        res = inference.field(race, tol=args.tol, starts=starts)
        rows = [d["overlap"] for d in res["drivers"]]
        if not rows:
            continue

        season = race.split("_")[0]
        by_season[season].extend(rows)
        all_rows.extend(rows)
        race_results[race] = res["overlap_total"]
        print(fmt_row(race, res["overlap_total"]))

    season_results: dict[str, dict] = {}
    print("\n=== PER SEASON ===")
    for season in sorted(by_season):
        season_results[season] = pool(by_season[season])
        print(fmt_row(f"Season {season}", season_results[season]))

    overall_result = pool(all_rows)
    print("\n=== OVERALL ===")
    print(fmt_row(f"All ({args.years})", overall_result))

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "years": args.years,
            "tolerance": args.tol,
            "use_starts": not args.no_starts,
            "overall": overall_result,
            "per_season": season_results,
            "per_race": race_results,
        }
        args.json.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"\nSaved JSON report -> {args.json}")

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "level",
            "name",
            "cars",
            "real",
            "predicted",
            "matched",
            "overlap",
            "precision",
            "recall",
            "stint_overlap",
            "tyre_rate",
            "mae",
        ]
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for race, stats in race_results.items():
                writer.writerow({"level": "race", "name": race, **{k: stats[k] for k in fieldnames[2:]}})
            for season, stats in season_results.items():
                writer.writerow({"level": "season", "name": season, **{k: stats[k] for k in fieldnames[2:]}})
            writer.writerow({"level": "overall", "name": args.years, **{k: overall_result[k] for k in fieldnames[2:]}})
        print(f"Saved CSV table  -> {args.csv}")


if __name__ == "__main__":
    main()
