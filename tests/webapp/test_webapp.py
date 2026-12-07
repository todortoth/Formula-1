"""f1strategy.webapp: agreement of the predicted and the real strategy, and the replay-speed decimation (no torch needed)."""

from __future__ import annotations

import pytest

from f1strategy.webapp.gif import DEFAULT_SPEED, MAX_FRAMES, SPEEDS, decimation
from f1strategy.webapp.metrics import lap_compounds, match_stops, overlap, pool


def stop(lap, compound="HARD"):
    return {"lap": lap, "compound": compound}


class TestMatchStops:
    def test_pairs_are_one_to_one_closest_first(self):
        # both predicted stops are near the single real stop at 30, only the closer one may match it
        pairs = match_stops([stop(28), stop(31)], [stop(30)], tol=3)
        assert pairs == [(1, 0, 1)]

    def test_outside_the_tolerance_is_no_match(self):
        assert match_stops([stop(30)], [stop(34)], tol=3) == []
        assert match_stops([stop(30)], [stop(33)], tol=3) == [(0, 0, 3)]

    def test_empty(self):
        assert match_stops([], [stop(20)], tol=5) == []
        assert match_stops([stop(20)], [], tol=5) == []


class TestLapCompounds:
    def test_a_stop_changes_the_tyre_from_the_next_lap(self):
        seq = lap_compounds([stop(3, "HARD")], 5, "MEDIUM")
        assert seq == ["MEDIUM", "MEDIUM", "MEDIUM", "HARD", "HARD"]

    def test_no_stop(self):
        assert lap_compounds([], 3, "SOFT") == ["SOFT"] * 3


class TestOverlap:
    def test_perfect_agreement(self):
        a = [stop(20, "HARD"), stop(40, "MEDIUM")]
        o = overlap(a, a, 60, "SOFT", tol=0)
        assert (o["matched"], o["recall"], o["precision"], o["overlap"]) == (2, 1.0, 1.0, 1.0)
        assert o["tyre_rate"] == 1.0 and o["lap_overlap"] == 1.0 and o["mae"] == 0.0

    def test_worked_example(self):
        pred = [stop(30, "HARD"), stop(50, "SOFT")]
        act = [stop(31, "HARD"), stop(38, "MEDIUM"), stop(55, "SOFT")]
        o = overlap(pred, act, 60, "MEDIUM", tol=3)
        assert (o["real"], o["predicted"], o["matched"]) == (3, 2, 1)
        assert o["recall"] == pytest.approx(1 / 3)
        assert o["precision"] == pytest.approx(1 / 2)
        assert o["overlap"] == pytest.approx(2 / 5)
        assert o["tyre_ok"] == 1 and o["mae"] == 1.0
        assert o["lap_overlap"] == pytest.approx(42 / 60)  # laps 1-30, 32-38 and 56-60 agree

    def test_wrong_tyre_on_a_matched_stop(self):
        o = overlap([stop(20, "SOFT")], [stop(21, "HARD")], 50, "MEDIUM", tol=2)
        assert o["matched"] == 1 and o["tyre_ok"] == 0 and o["tyre_rate"] == 0.0

    def test_no_stops_at_all_is_undefined_not_perfect(self):
        o = overlap([], [], 50, "MEDIUM")
        assert o["overlap"] is None and o["recall"] is None and o["precision"] is None
        assert o["lap_overlap"] == 1.0  # both strategies are "stay on the starting tyre"

    def test_unknown_start_tyre_gives_no_lap_overlap(self):
        assert overlap([stop(20)], [stop(20)], 50, None)["lap_overlap"] is None

    def test_tolerance_widens_the_match(self):
        pred, act = [stop(30)], [stop(35)]
        assert overlap(pred, act, 60, "M", tol=3)["matched"] == 0
        assert overlap(pred, act, 60, "M", tol=5)["matched"] == 1


class TestPool:
    def test_stops_are_pooled_over_the_cars(self):
        a = overlap([stop(20)], [stop(20), stop(40)], 60, "M", tol=1)  # 1 matched, 2 real, 1 predicted
        b = overlap([stop(30), stop(50)], [stop(30)], 60, "M", tol=1)  # 1 matched, 1 real, 2 predicted
        p = pool([a, b])
        assert (p["real"], p["predicted"], p["matched"], p["cars"]) == (3, 3, 2, 2)
        assert p["recall"] == pytest.approx(2 / 3) and p["precision"] == pytest.approx(2 / 3)
        assert p["overlap"] == pytest.approx(2 * 2 / 6)

    def test_lap_overlap_is_the_mean_over_cars_that_have_it(self):
        with_start = overlap([], [], 10, "M")
        without = overlap([], [], 10, None)
        assert pool([with_start, without])["lap_overlap"] == 1.0
        assert pool([without])["lap_overlap"] is None


class TestReplaySpeed:
    def test_default_is_slower_than_the_old_cli_speed(self):
        assert DEFAULT_SPEED == "slow" and SPEEDS["slow"] < SPEEDS["normal"]

    def test_ten_laps_are_slower_at_the_default_speed(self):
        frames = 850  # about ten laps at 1 s sampling
        assert decimation(frames, "slow") == 2 and decimation(frames, "normal") == 3 and decimation(frames, "fast") == 6

    @pytest.mark.parametrize("speed", list(SPEEDS))
    @pytest.mark.parametrize("frames", [10, 850, 5000, 60000])
    def test_a_gif_never_exceeds_the_frame_cap(self, frames, speed):
        n = decimation(frames, speed)
        assert n >= 1
        assert -(-frames // n) <= MAX_FRAMES
