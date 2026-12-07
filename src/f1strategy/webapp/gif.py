"""Race replay GIF for the web app: the CLI's continuous mode (1 s sampling, 10 fps) with the chosen driver highlighted.

The replay speed is the race time shown per second of GIF: slow 20x (the default), normal 30x (what the CLI gives for 10 laps),
fast 60x. Long replays are sped up further so that a GIF never has more than MAX_FRAMES frames.
"""

from pathlib import Path

FPS = 10.0
MAX_FRAMES = 450
SPEEDS = {"slow": 20, "normal": 30, "fast": 60}  # race seconds per second of GIF
DEFAULT_SPEED = "slow"


def decimation(n_frames: int, speed: str = DEFAULT_SPEED) -> int:
    """Keep every n-th 1 s frame: n = speed / fps, raised if the GIF would exceed MAX_FRAMES frames."""
    return max(1, round(SPEEDS[speed] / FPS), -(-n_frames // MAX_FRAMES))


def focus_animator(seq, focus, **kw):
    """A RaceAnimator that draws driver `focus` bigger with a black outline and a larger label (animation.py stays untouched)."""
    from f1strategy.animation import RaceAnimator

    class FocusAnimator(RaceAnimator):
        def update(self, i):
            super().update(i)
            codes = list(self.seq.driver_codes)
            if focus in codes:
                k, n = codes.index(focus), len(codes)
                self._cars.set_sizes([230 if s == k else 62 for s in range(n)])
                self._cars.set_edgecolors(["black" if s == k else "white" for s in range(n)])
                self._cars.set_linewidths([2.2 if s == k else 0.8 for s in range(n)])
                self._labels[k].set_fontsize(11)
                self._labels[k].set_zorder(9)

    return FocusAnimator(seq, **kw)


def make_gif(analyser, first_lap, last_lap, focus, title, out, speed: str = DEFAULT_SPEED) -> Path:
    seq = analyser.build_sequence_for_laps(first_lap, last_lap, step_s=1.0)
    seq = seq.decimate(decimation(seq.n_frames, speed))
    return focus_animator(seq, focus, colors=analyser.driver_colors(), title=title).save_gif(str(out), every=1, fps=FPS)
