# Formula 1 Strategic Decisions

[![CI](https://github.com/todortoth/Formula-1/actions/workflows/ci.yml/badge.svg)](https://github.com/todortoth/Formula-1/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)
![Code style](https://img.shields.io/badge/code%20style-ruff-261230)

Models Formula 1 races as **graphs** and pre-trains a transformer on them. The project has three layers (plus a supervised fine-tuning stage) that build on
each other:

1. **Graph snapshots.** [FastF1](https://github.com/theOehrly/Fast-F1) race data becomes, for any moment of a race, a ring
   of track points every ~10 m - carrying geometry, sectors, DRS zones and the current flag state - plus one node per
   driver with position, speed, heading, tyres, pit state, pace and true time gaps.
2. **A corpus.** The graph is sampled continuously (up to 10 Hz) and streamed to Parquet datasets; a bulk script does this
   for every race from 2019 to 2025 (152 scheduled rounds).
3. **Self-supervised pre-training.** A graph-aware BERT-style encoder (~5 M parameters) is pre-trained on that corpus
   with four masked-reconstruction tasks (telemetry, ghost car, flags, strategy state). There are no labels yet: the
   output is an encoder checkpoint that later fine-tuning (undercut / overcut, pit window, ...) can start from. A second, **temporal** model
   (`f1strategy.seqbert`) runs attention over *time*: one token per graph of a sequence of 10 s, 1 lap or 10 laps, pre-trained with
   ghost-car, tyre-set, pit-return-window and zone-masking tasks. A fourth layer, **supervised fine-tuning** (`f1strategy.finetune`),
   puts a new head on that checkpoint and teaches it labelled pit-stop questions (will the car pit within 5 laps, in how many laps, onto which compound).

The long-term goal is to analyse races and find optimal strategic decisions; this repository is the data and
representation-learning foundation for that.

<p align="center">
  <img src="docs/images/spa-2025-lap44-sector2.png" alt="Race graph of the 2025 Belgian Grand Prix, lap 44, on the real track layout" width="430"><br>
  <em>A real snapshot (2025 Belgian GP, lap 44, the moment the leader crosses the sector 2 line). Grey dots are the
  10 m track nodes, green rings the DRS zones, blue dots cars with their heading, thin lines the proximity edges.</em>
</p>

<p align="center">
  <img src="docs/images/barcelona-laps40-50.gif" alt="Animation of laps 40-50 of a real race at Barcelona, with a virtual safety car period" width="640"><br>
  <em>A real race rendered from the Parquet dataset the model is trained on (Barcelona, laps 40-50, decimated for the
  GIF). Track colour = flag state (here a virtual safety car), dots = cars with team colours, right = running order with
  gaps, tyre compound and pit state.</em>
</p>

## Contents

- [The pipeline at a glance](#the-pipeline-at-a-glance)
- [Features](#features)
- [Installation](#installation)
- [Quick start](#quick-start)
- **Stage 1 - graphs and continuous data**
  - [How it works](#how-it-works)
  - [Continuous data and animation](#continuous-data-and-animation)
  - [The graph schema](#the-graph-schema)
  - [Using the graph with a model](#using-the-graph-with-a-model)
  - [Command line reference](#command-line-reference)
  - [Conventions](#conventions)
- **Stage 2 - the corpus**
  - [Building the corpus (bulk scraping)](#building-the-corpus-bulk-scraping)
- **Stage 3 - training cache**
  - [Training cache](#training-cache)
- **Stage 4 - temporal (sequence) pre-training**
  - [Temporal (sequence) pre-training](#temporal-sequence-pre-training)
  - [From snapshots to sequences](#from-snapshots-to-sequences)
  - [The three sequence scales](#the-three-sequence-scales)
  - [Windows and the validation split](#windows-and-the-validation-split)
  - [Step I: graph to vector](#step-i-graph-to-vector)
  - [The temporal BERT](#the-temporal-bert)
  - [The temporal pretext tasks](#the-temporal-pretext-tasks)
  - [Temporal leakage controls](#temporal-leakage-controls)
  - [Losses and metrics](#losses-and-metrics)
  - [Contrastive objective](#contrastive-objective)
  - [Training the temporal model](#training-the-temporal-model)
  - [Measured cost and the benchmark](#measured-cost-and-the-benchmark)
  - [Figures for reports](#figures-for-reports)
  - [Using a temporal checkpoint](#using-a-temporal-checkpoint)
  - [Results so far and status](#results-so-far-and-status)
- **Stage 5 - supervised fine-tuning**
  - [Supervised fine-tuning](#supervised-fine-tuning)
  - [Final results (2026 test season)](#final-results-2026-test-season)
  - [The tasks and how the labels are cut](#the-tasks-and-how-the-labels-are-cut)
  - [Leak control of the input](#leak-control-of-the-input-finetunescrubpy)
  - [Freeze modes](#freeze-modes-how-much-of-the-pre-trained-model-may-change)
  - [Baselines](#baselines)
  - [Seasons](#seasons)
  - [Running it](#running-it)
  - [Class balance, metrics and thresholds](#class-balance-metrics-and-thresholds)
  - [Development record](#development-record-validation-experiments-controls-and-intermediate-runs)
  - [Experiments and results](#experiments-and-results-validation-2025)
  - [Choosing the class weight](#choosing-the-class-weight-validation-2025-threshold-05)
  - [Longer training and head variants](#longer-training-and-head-variants-validation-2025-seed-0)
  - [Embedding or not, matched](#embedding-or-not-matched-validation-2025-10-lap-windows)
  - [Test season 2026](#test-season-2026-16-races)
  - [Test 2026 with fitted thresholds and class weights](#test-season-2026-with-validation-fitted-thresholds-and-class-weights-seed-0)
  - [Test 2026: the final configurations](#test-season-2026-the-final-configurations)
  - [Test 2026: mixed ensemble](#test-season-2026-mixed-ensemble-with-and-without-the-embedding)
  - [Status and limitations](#status-and-limitations)
- **Stage 6 - web app**
  - [Web app (test-season demo)](#web-app-test-season-demo)
- **Archive - the single-snapshot model (code removed)**
  - [Archived: the single-snapshot model](#archived-the-single-snapshot-model)
  - [Model](#model-snapshot-model)
  - [The snapshot pretext tasks](#the-snapshot-pretext-tasks)
  - [Leakage controls](#leakage-controls-what-makes-the-tasks-non-trivial)
  - [Training details](#training-details-snapshot-model)
  - [Results of the first run](#results-of-the-first-run-snapshot-model)
  - [Limitations of the snapshot model](#limitations-of-the-snapshot-model)
- [Limitations and caveats](#limitations-and-caveats)
- [Testing and continuous integration](#testing-and-continuous-integration)
- [Project structure](#project-structure)
- [Repository artefacts](#repository-artefacts)
- [Changelog and migration](#changelog-and-migration)
- [Related work](#related-work)
- [Acknowledgements and disclaimer](#acknowledgements-and-disclaimer)

## The pipeline at a glance

```mermaid
flowchart LR
    API[("F1 live timing<br/>via FastF1")] --> S1
    subgraph S1 ["1 - Session to frames"]
        direction TB
        SA["SessionAnalyser<br/>track, race control,<br/>telemetry, timing"] --> SB["SequenceBuilder<br/>10 Hz dense frames"]
    end
    S1 --> PQ[("parquet_datasets/<br/>YEAR_round_NN.ds<br/>per-race Parquet")]
    PQ --> C["3 - cache.py<br/>stride 5 (2 Hz), normalise,<br/>pool track to 128 tokens"]
    C --> NPY[("cache/YEAR_round_NN<br/>memory-mapped .npy")]
    NPY --> Q["4 - seqbert.train<br/>windows of T graphs,<br/>graph to vector, attention over time"]
    Q --> QK[("runs/seq_short<br/>ckpt.pt, log.jsonl")]
    SC["2 - scrape.sh<br/>all races 2019-2025"] -.->|"runs stage 1 per race"| S1
```

| Stage                        | Entry point | Reads | Writes | Measured size / cost |
|------------------------------|---|---|---|---|
| **1. Session to frames**     | `python main.py --continuous --hz 10 ...` (`SessionAnalyser`, `SequenceBuilder`, `ParquetSequenceWriter`) | a FastF1 session (laps, position and car data, track status, race control, weather) | `<out-dir>/sequence_lap<a>-<b>/` Parquet dataset: `manifest.json`, `track.parquet`, `drivers/`, `global/`, `edges/` | 2019 Australian GP: 51,276 frames (10 Hz, 5,128 s), 26 chunks, 104.5 MB on disk (zstd) |
| **2. Corpus**                | `scripts/scrape.sh` -> `scripts/scrape_data.sh <year>` | the 2019-2025 calendars | `parquet_datasets/<year>_round_<NN>.ds/sequence_lap1-<N>/` per race, logs in `scraping_logs/` | 7 parallel workers, one per season; 152 rounds scheduled, Belgium 2021 fails (see [corpus](#building-the-corpus-bulk-scraping)) |
| **3. Training cache**        | `python -m f1strategy.pretrain.cache` | the Parquet datasets | `cache/<year>_round_<NN>/` with `meta.json` and `.npy` memory maps | stride 5 -> ~10 k frames and ~118 MB per race (2019 Australian GP: 10,256 frames) |
| **4. Temporal pre-training** | `python -m f1strategy.seqbert.train` | the caches (windows of 10 s / 1 lap / 10 laps, one scale per run or `--scale mixed` for all three at once) | `runs/<n>/best.pt` (best weights; `best_<scale>.pt` per scale in a mixed run), `ckpt.pt` (latest, resumable), `log.jsonl`, `args.json` | `base` preset with the GNN encoder: 16.4 M parameters, ~0.085 s/step in the first scale tests; see [measured cost](#measured-cost-and-the-benchmark) |
| **5. Fine-tuning**           | `python -m f1strategy.finetune.labels`, `.train`, `.evaluate` | the Parquet datasets (labels), the caches, a pre-trained `best.pt` | `cache/<race>/ft_labels.npz`, `runs/ft_*/best.pt`, `log.jsonl`, test report (JSON) | frozen mode: features computed once, head trains in seconds; see [Supervised fine-tuning](#supervised-fine-tuning) |
| **6. Inspection**            | `tests/test_dataset.py`, `tests/visualize_training_loss.py`, `python -m f1strategy.seqbert.bench`, `python -m f1strategy.seqbert.visualize` | a dataset / `log.jsonl` / a cache | verification GIF, loss plot, per-step timing and memory, report figures | - |
| **7. Web app**               | `python -m f1strategy.webapp.app` | the caches and labels, the six runs `runs/long_{B,E}_s{0,1,2}` | `webapp_cache/predictions/`, `webapp_cache/gifs/` | the first request for a race scores its windows once; see [Web app](#web-app-test-season-demo) |

Each stage only depends on the files written by the previous one, so any stage can be re-run on its own. The **schema** is
the contract between the stages: the feature name lists (42 driver in the training schema, 23 global, 7 edge, 18 static track features, 6 flag
bits) are written into every dataset's `manifest.json`, and the cache builder refuses a dataset whose manifest differs
from the lists in `pretrain/schema.py`.

## Features

- **Track backbone every ~10 m.** A closed centre line rebuilt from a clean reference lap's position telemetry, with
  heading, curvature, gradient, official sectors, corner numbers, marshal sectors and inferred DRS zones per node.
- **Race control per track point.** Green / yellow / double yellow / safety car / VSC / VSC ending / red. Sector
  yellows are placed on exactly the marshal sector they were issued for; SC, VSC and red apply to the whole track.
- **Rich driver nodes.** Position (x, y, z), speed, velocity, heading and heading relative to the track, throttle,
  brake, gear, RPM, DRS, distance from the racing line, tyre compound / age / stint, pit stops, pit-lane state, recent
  pace, classified position.
- **True time gaps.** "How long ago was the car ahead where this car is now", not an approximation from lap ends.
  Lapped traffic is connected by physical proximity.
- **Global context.** Track status, DRS enabled/disabled, safety-car announcements, weather and race progress.
- **Causal snapshots.** The graph at time *t* does not depend on data after *t* (see
  [Snapshots and causality](#snapshots-and-causality)); this is enforced by a test.
- **Continuous data, up to 10 Hz.** The graph is sampled on a dense time grid (every second, or 10 times per second)
  into a compact `RaceSequence`: static track data stored once, bit-packed flags, fixed driver slots, dense edge matrices; training
  windows, exact frame reconstruction and a continuity check included.
- **Honest about the telemetry rate.** FastF1's position and car data arrive at ~4.5 Hz each (merged ~8-9 Hz); a 10 Hz
  grid interpolates between real samples, and every driver row carries `pos_age_s` / `car_age_s` (the age of the newest
  real sample) so a model can tell real from interpolated values.
- **Parquet export with Polars.** Races are streamed to a chunked Parquet dataset (bounded memory, ~54 000 frames at 10 Hz),
  with masked values stored as real nulls; query it lazily with Polars or read any frame range back into a `RaceSequence`.
- **A full-season corpus.** One command per season scrapes every race of 2019-2025 at 10 Hz into Parquet, resumable and
  logged per season.
- **Temporal graph BERT.** A second model (`f1strategy.seqbert`) turns every graph of a sequence into one vector (GNN, flatten or
  sector pooling) and runs a bidirectional `nn.TransformerEncoder` over *time*, on windows of 10 s, 1 lap or 10 laps (one scale per run, or all three at once in one model). Pre-trained
  with ghost-car, tyre-set, pit-return-window and zone masking plus an optional contrastive objective; benchmark script and
  report figures included.
- **Supervised fine-tuning.** `f1strategy.finetune` replaces the pre-training heads by a new head per car slot and learns three labelled
  pit-stop questions (pit within H laps, laps to the stop, compound received) from labels cut out of the Parquet data, with the stop's
  fingerprints scrubbed from the input, four freeze modes (`frozen`, `partial`, `full`, `scratch`), a per-slot and a shared per-car head, and `prior` / `rule` / gradient-boosting baselines; trained on
  2019-2024, validated on 2025, tested on 2026.
- **Web app.** `python -m f1strategy.webapp.app` runs the final ensemble BE on a labelled race for a chosen driver and shows the race GIF, the predicted strategy next to the actual one and the pit probability curve (see [Web app](#web-app-test-season-demo)).
- **Animated GIF** of the same arrays (flag-coloured track, cars with trails, leaderboard, flag banner), next to the
  original point-by-point graphs and PNGs, which are unchanged.
- **Model-ready export.** Fixed, named feature schema (one-hot, sin/cos, zero-filled with masks), optional
  normalisation, track pooling to fit a 512-token limit, token-type / position ids.
- **Degrades gracefully** when FastF1 lacks circuit info, sector times, DRS data, weather or race-control messages.

## Installation

Requires Python 3.10 or newer. PyTorch (>= 2.7.1) is a declared dependency because the pre-training package imports it.

```bash
git clone https://github.com/todortoth/Formula-1.git
cd Formula-1
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .                   # runtime: fastf1, numpy, pandas, scipy, networkx, matplotlib, pillow, polars, torch
pip install -e ".[dev]"            # plus pytest, coverage, hypothesis, ruff, build, pyyaml
```

- **GPU.** Pre-training is practical only on a CUDA GPU; the first run used the CUDA 11.8 build of PyTorch 2.7.1. If the
  default wheel does not match your driver, install the matching build from [pytorch.org](https://pytorch.org) *before*
  `pip install -e .`. Everything before stage 4 runs without a GPU.
- **`requirements.txt`** is a `pip freeze` of the author's environment (FastF1 3.8.3, polars 2.0.0, numpy 2.2.6,
  torch 2.7.1+cu118, ...), kept as a record of the versions the datasets and the first run were produced with. It is not
  meant for a fresh install: it contains a machine-specific editable line (`-e file:///home/todortoth/F1/F1`) and CUDA
  11 / 13 wheels. Use `pip install -e .` instead.
- **FastF1 cache.** FastF1 downloads data from F1's live-timing servers on first use and caches it (default
  `~/fastf1_cache`, override with `--cache-dir` or the `F1_CACHE_DIR` environment variable). A full race with telemetry is
  a large download, and the bulk scrape of 7 seasons downloads a lot of it.

## Quick start

### Command line

```bash
python main.py                                     # 2025 Belgian GP, race, lap 44 (the original example)
f1-graph --year 2024 --event Monza --lap 30        # same as: python -m f1strategy ...
f1-graph --lap 10 --sectors "Sector 2" --no-tables
python main.py --continuous --from-lap 44 --to-lap 46    # + Parquet dataset and a GIF of laps 44-46 (1 frame/s)
python main.py --continuous --hz 10 --from-lap 1 --to-lap 99 --no-snapshots --no-gif   # a whole race at 10 Hz (99 = to the last lap)
```

For each requested sector it prints the lap tables, builds the graph at the moment the **leader** crosses that sector
line, saves a plot (`graphs/graph_sector2.png`) and the model arrays (`graphs/graph_lap44_sector2.npz`).
With `--continuous` it additionally writes a Parquet dataset `graphs/sequence_lap44-46/` (or an `.npz` with
`--format npz`) and `graphs/sequence_lap44-46.gif` (see [Continuous data and animation](#continuous-data-and-animation)). All options are listed in the
[command line reference](#command-line-reference).

### Python

```python
from f1strategy import GraphExporter, SessionAnalyser, suggest_pool_factor

analyser = SessionAnalyser(2025, "Belgian Grand Prix", "R")    # downloads / loads from cache
print(analyser.track)                                          # e.g. TrackModel(695 nodes, length=6947 m, ...)

# 1) a snapshot when the leader of lap 44 crosses the sector 2 line
G = analyser.build_session_graph(target_lap=44, sector_name="Sector 2")

# ... or at any session time (seconds since the start of the data stream)
G = analyser.build_graph_at_time(3600.0)

G.nodes["T0042"]["flag_label"]       # 'CLEAR' | 'YELLOW' | 'DOUBLE YELLOW' | 'SC' | 'VSC' | 'VSC ENDING' | 'RED'
G.nodes["VER"]["speed_kmh"]          # driver nodes are keyed by their 3 letter code
G.graph["global"]["is_sc"]           # graph-level context

# 2) model-ready arrays
arrays = GraphExporter(normalise=True).export(G)
arrays = arrays.pool_track(suggest_pool_factor(len(arrays.track_x), len(arrays.driver_codes)))
arrays.track_x.shape, arrays.driver_x.shape, arrays.global_x.shape
```

For many snapshots in a row use the [continuous API](#continuous-data-and-animation):

```python
from f1strategy import make_gif

seq = analyser.build_sequence_for_laps(44, 46, hz=10)         # leader's laps 44-46 at 10 Hz, in memory
print(seq.continuity_report().summary())
seq.save("spa_44-46.npz")
make_gif(seq, "spa_44-46.gif", colors=analyser.driver_colors(), every=5, fps=10)

# a whole race does not fit in memory at 10 Hz: stream it to Parquet instead
ds = analyser.write_sequence_parquet_for_laps("spa.ds", 1, 44, hz=10)
```

The first snapshot of a session is slower: every driver's progress curve over the whole race is computed once and
cached.

### End to end: from a race to a checkpoint

```bash
# 1-2) the corpus: one Parquet dataset per race (long: hours per season, large FastF1 downloads)
chmod +x scripts/scrape.sh scripts/scrape_data.sh
scripts/scrape.sh                                  # edit the venv path inside first, see "Building the corpus"

# 3) Parquet -> memory-mappable caches (2 Hz, normalised, track pooled to 128 tokens)
python -m f1strategy.pretrain.cache --src parquet_datasets --dst cache --stride 5

# 4) pre-train on sequences of graphs: ONE model on all three scales (short = 10 s, medium = 1 lap, long = 10 laps) at once
python -m f1strategy.seqbert.bench --cache cache --batch-sizes 2 4 8           # what does this machine carry?
python -m f1strategy.seqbert.train --cache cache --out runs/mixed_gnn --scale mixed --graph-encoder gnn --preset base \
    --batch-sizes short=128,medium=32,long=16 --scale-probs short=0.55,medium=0.35,long=0.10 --time-embed \
    --steps 30000 --lr 2e-4 --warmup 2000 --weight-decay 0.05 --dropout 0.15 \
    --eval-every 1000 --eval-windows 128 --amp
```

A single race is enough to try the whole chain: `python main.py --year 2025 --event 5 --continuous --hz 10 --from-lap 1
--to-lap 99 --no-snapshots --no-gif --out-dir parquet_datasets/2025_round_05.ds`, then run steps 3 and 4 (with fewer than 5
races the validation split falls back to interleaved time blocks, see [Windows and the validation split](#windows-and-the-validation-split)).

## How it works

```mermaid
flowchart LR
    FF["FastF1 session<br/>laps - position data - car data<br/>track status - race control - weather"]
    FF --> TM["TrackModel<br/>10 m ring"]
    FF --> RC["RaceControlTimeline<br/>flags, SC, VSC, DRS on/off"]
    FF --> TS["TelemetryStore<br/>interpolation, progress, gaps"]
    FF --> DT["DriverTiming<br/>tyres, pits, pace"]
    TM --> TS
    TM --> B
    RC --> B
    TS --> B
    DT --> B
    B["RaceGraphBuilder<br/>networkx DiGraph"] --> X["GraphExporter<br/>GraphArrays (numpy)"]
    X --> M(["model input"])
```

`SessionAnalyser` is the facade: it loads the session, builds the four components and exposes
`build_session_graph` / `build_graph_at_time`.

### Track model

FastF1 has no track outline, so it is rebuilt from the position telemetry of the fastest *clean* lap (timed, accurate,
no pit in/out lap, not lap 1, preferably green flag only). The lap is closed and resampled by arc length into
`round(length / 10 m)` nodes, so the real spacing is `length / n`, i.e. 10 m +- ~0.5 %. Node 0 sits on the
start/finish line. Heading and curvature come from a lightly smoothed (~12 m) copy of the line; node positions stay raw.

| Layer | Source |
|---|---|
| Official sectors S1 / S2 / S3 | The reference lap's `Sector1SessionTime` / `Sector2SessionTime` projected onto the line (equal thirds as a fallback, with a warning). |
| Corner numbers | `session.get_circuit_info().corners` projected onto the line. |
| Marshal sectors | `session.get_circuit_info().marshal_sectors`; each marker is taken as the *start* of its sector, and the nodes before the first marker wrap to the last sector. |
| DRS zones | Inferred from where any car had the DRS channel open (10, 12, 14) across the whole session: busy nodes are merged into zones of at least 100 m. |
| DRS detection points | Not available from the API - see [Limitations](#limitations-and-caveats). |

If circuit info cannot be fetched, corners and marshal sectors stay unknown (`-1`) and sector-specific yellows cannot be
placed on the track, but the global flag state is still reported.

### Race control and flags

Two feeds are combined by `RaceControlTimeline`:

| Feed | Provides |
|---|---|
| `session.track_status` | Global state: `1` clear, `2` yellow (sectors unknown), `4` safety car, `5` red, `6` VSC, `7` VSC ending. |
| `session.race_control_messages` | Per-marshal-sector yellow / double yellow / clear, "TRACK CLEAR", DRS enabled / disabled, "SAFETY CAR IN THIS LAP". |

Replay rules: status `1` clears every sector flag; a sector message sets or clears that sector; `TRACK CLEAR` clears all;
at the same instant, status events are applied before messages. The state at any time is a bisect lookup.
Per track node the builder derives `flag_yellow` / `flag_double_yellow` from the node's marshal sector and
`flag_sc` / `flag_vsc` / `flag_vsc_ending` / `flag_red` from the global status, plus a single `flag_label` for plotting
(priority: RED > SC > VSC ENDING > VSC > DOUBLE YELLOW > YELLOW > CLEAR).

<p align="center">
  <img src="docs/images/synthetic-sector-flags.png" alt="Sector-specific yellow flags on a synthetic test circuit" width="520"><br>
  <em>Synthetic test circuit (not a real track): a double yellow in marshal sector 3 and a yellow in sector 8 colour only
  their own stretch of track.</em>
</p>

> Note: an earlier version of `SectorNode` treated status `"7"` as the red flag. In FastF1 `"5"` is red and `"7"` is
> VSC ending; this is fixed and covered by a regression test.

### Driver state

`TelemetryStore` makes the telemetry random-access. Position (~220 ms) and car data (~240 ms) are on different clocks,
so both are interpolated (linearly for continuous channels, nearest sample for gear / brake / DRS). Each car is then
projected onto the track, which gives its exact distance along the lap and offset from the racing line.

*Progress* is the unwrapped cumulative distance, anchored so that it is 0 at the start/finish line at lights-out
(grid slots are slightly negative, formation laps do not matter). From the progress curves the true time gap follows:
the time at which the car ahead was at the progress where the car behind is now.

`DriverTiming` adds tyre compound / age / stint, pit-lane entries and pit-lane state, the mean of the last three
representative laps (no in/out laps, none with SC / VSC / red), and the classified position.

### Snapshots and causality

`build_graph_at_time(t)` returns the graph of the whole race at session time `t`. `build_session_graph(lap, sector)`
chooses `t` as the moment the **leader** of that lap crosses the sector line (or the lap start without a sector).

Continuous sequences inherit this, since every frame is such a snapshot. A snapshot only uses information available at `t`: lap times of laps that have not finished are not used, pit stops are
a count of entries so far, DRS is "disabled" until a message enables it. `tests/integration/test_causality.py` builds each
graph twice - from the full session and from one with everything after `t + 2 s` deleted - and requires identical
results. Exceptions, stated honestly:

- Interpolation and velocity use the neighbouring samples, i.e. at most ~0.3 s beyond `t`.
- The track layout and the DRS zones are static properties derived from the whole session.
- `finished_or_retired` depends on the final lap timestamp of a driver; it is never true before that time + 5 s.

## Continuous data and animation

The graph is a function of session time, so *continuous* data is that function sampled densely. The sector
snapshots (`build_session_graph`) are one coarse way of choosing `t`; they are kept as they were, and every frame of a
continuous sequence goes through exactly the same code (`build` + `export`), so the two can never disagree.

<p align="center">
  <img src="docs/images/synthetic-race.gif" alt="Animation of a synthetic race: yellow flags, then a safety car" width="640"><br>
  <em>The animation, rendered from a <strong>synthetic</strong> test circuit with six cars (the
  <a href="#the-pipeline-at-a-glance">top of this page</a> shows a real race): a yellow and a double yellow in two marshal sectors, DRS switching on, then the
  safety car with a retired car marked OUT.</em>
</p>

### Sampling

```python
seq = analyser.build_sequence_for_laps(44, 46, step_s=1.0)                  # by lap window (leader's laps)
seq = analyser.build_sequence(start_s=3600.0, end_s=3720.0, step_s=0.5)     # or by session time
```

| Step | Use |
|---|---|
| `hz=10` (0.1 s) | the finest useful resolution: a bit more than twice the real rate of each stream, see [below](#10-hz-and-the-real-telemetry-rate) |
| above ~10 Hz | adds frames, no information |
| 0.5 - 1 s | a good range for most sequence models |
| 2 - 5 s | quick experiments, small datasets |

Give either `step_s` or `hz` (never both).

Cost, measured on the synthetic circuit with 714 track nodes and a 20-car grid: about 7-8 ms per frame on the dense path
(about 20 ms through the full graph), i.e. roughly 7 minutes for a 90 minute race at 10 Hz; real data will differ, and
the first frame also computes every driver's progress curve once. `analyser.iter_graphs(times)`
yields the full networkx graphs lazily if you want the point-by-point objects instead. Under the hood
`analyser.sequence_builder` (a `SequenceBuilder`) evaluates the graph on the grid made by `time_grid(start, end, step)`;
both can be used directly.

### 10 Hz and the real telemetry rate

FastF1 delivers two *asynchronous* streams: position (X/Y/Z) about every 220 ms and car data (speed, throttle, brake,
gear, RPM, DRS) about every 240 ms, i.e. roughly 4.5 Hz and 4.2 Hz. Both intervals are documented by FastF1 ("usually" 220 ms and 240 ms). Merging the two clocks, as FastF1's merged
telemetry does, therefore gives roughly 8-9 samples per second (the sum of the two rates, ~8.7 Hz). The first lines of continuous mode print the rates **measured** on the session you load
(`analyser.telemetry_rates()`).

A 10 Hz grid therefore uses every real sample, but a frame usually falls *between* two samples, so its values are
interpolated (linearly for continuous channels, nearest sample for gear / brake / DRS). Nothing is hidden: every driver
row carries `pos_age_s` and `car_age_s`, the time since the newest real sample behind the value (0 exactly at a sample,
at most about one sampling interval while data flows; on a 10 Hz grid the mean is about half an interval). A model can
use them to learn how much to trust a value. Sampling faster than ~10 Hz only adds interpolated frames.

### What is stored

A `RaceSequence` is a set of arrays. Stacking full per-frame arrays would be wasteful (at one frame per second the
track tokens alone would be 469 MB for a 90 minute race, and nearly all of it never changes), so:

- **static track features** are stored once; everything except `flag_yellow`, `flag_double_yellow`, `flag_sc`, `flag_vsc`, `flag_vsc_ending`, `flag_red`, `n_drivers` is static;
- the six flags `flag_yellow`, `flag_double_yellow`, `flag_sc`, `flag_vsc`, `flag_vsc_ending`, `flag_red` are **bit-packed** into one `uint8` per node and frame; `n_drivers` is derived;
- **drivers sit in fixed slots** (alphabetical by code), so a car keeps its row across time; the live race position is
  the `position` feature;
- **proximity edges are dense** `[T, D, D]` matrices (`edge_exists` + `edge_attr`), the natural shape for an attention bias;
- values are stored **raw** (physical units); normalisation and pooling are applied when a frame is read.

Estimated in-memory size for a full race (the compressed `.npz` is smaller):

| Array | Shape / dtype | Size |
|---|---|---|
| `track_flags` | `[T, N]` uint8 | 3.8 MB |
| `driver_x` + `driver_mask` | `[T, D, 45]` float32 + bool | 24.3 MB |
| `edge_attr` + `edge_attr_mask` + `edge_exists` | `[T, D, D, 7]` float32 + bool, `[T, D, D]` bool | 77.8 MB |
| `global_x` + `global_mask` | `[T, 23]` | 0.6 MB |
| `driver_to_track`, `driver_present`, `times` | `[T, D]`, `[T]` | 0.6 MB |
| **Total** | T = 5400, D = 20, N = 695 | **107 MB** |

### Parquet datasets (Polars)

At 10 Hz a race is ~54 000 frames; as dense arrays that is about 1.1 GB for 20 cars, more than a pipeline
should hold at once. `write_sequence_parquet` therefore **streams** the race into a dataset directory chunk by chunk, so
memory stays bounded however long the race is: peak memory is about proportional to `chunk_frames` (measured on the
synthetic race at roughly 0.1 MB per frame for a 20 car grid, i.e. ~200 MB at the default of 2000 frames), while
throughput is about 7-8 ms per frame either way. The format is Parquet written and read with
[Polars](https://pola.rs):

```python
ds = analyser.write_sequence_parquet_for_laps("spa.ds", 1, 44, hz=10, chunk_frames=2000, overwrite=True)
ds = analyser.write_sequence_parquet("spa.ds", start_s=3600, end_s=3720, hz=10)    # or by session time
print(ds)      # ParquetSequence(... frames, ... chunks, ... MB on disk)
```

| File | One row per | Content |
|---|---|---|
| `manifest.json` | - | schema, driver slots, chunk index; **written last**, a dataset without it refuses to open |
| `track.parquet` | track node | the static track features |
| `drivers/part-*.parquet` | frame and driver present | `frame`, `t`, `driver`, `slot`, `track_node` and all 45 driver features (about 1,080,000 rows for a 90 minute race at 10 Hz) |
| `global/part-*.parquet` | frame | `frame`, `t`, the global features, and the flagged marshal sectors as lists (`yellow_sectors`, `double_yellow_sectors`) |
| `edges/part-*.parquet` | proximity edge | `frame`, `t`, `src`, `dst` (+ slots), the edge features |

Missing values are real Parquet **nulls** (the exporter's mask), never zeros that look like data. Parts are time ordered
with statistics, so a query on `frame` or `t` skips the rest. Flags are stored compactly: a node is flagged when its
marshal sector is in the frame's list, and SC / VSC / VSC ending / red are the global features `is_sc` / `is_vsc` /
`is_vsc_ending` / `is_red`.

```python
import polars as pl
from f1strategy import ParquetSequence

ds = ParquetSequence.open("spa.ds")
drivers = ds.scan_drivers()                                           # LazyFrame: nothing is read yet
top = drivers.group_by("driver").agg(pl.col("speed_kmh").max()).sort("speed_kmh").collect()
under_sc = drivers.join(ds.scan_global().select("frame", "is_sc"), on="frame").filter(pl.col("is_sc") == 1)
smooth = drivers.sort("slot", "frame").with_columns(pl.col("speed_kmh").rolling_mean(10).over("driver"))

seq = ds.read_sequence(start_frame=0, stop_frame=3000, every=1)       # a dense RaceSequence for a range ...
lo, hi = ds.frame_range(start_s=3600, end_s=3720)                     # ... found by session time
for chunk in ds.iter_chunks(2000):                                    # bounded-memory pass over the whole race
    ...
print(ds.continuity_report().summary())                               # the continuity check, evaluated by Polars
```

A sequence that is already in memory can be written with `seq.to_parquet(path)` (which calls `write_dataset`), and
`ParquetSequenceWriter` can be driven chunk by chunk yourself (`with ParquetSequenceWriter(path) as w: w.append(chunk)`).

`read_sequence` returns exactly the `RaceSequence` that was written (every array is equal, a test checks it), so
`frame()`, `windows()` and the animation work on a dataset read back in pieces.

### Reading it back

```python
from f1strategy import RaceSequence

seq = RaceSequence.load("spa_44-46.npz")
frame = seq.frame(120, normalise=True, pool=2)         # GraphArrays: exactly what the exporter produces for that time

for window in seq.windows(length=30, stride=10):       # sliding windows for a sequence model
    frames = list(window.frames(normalise=True, pool=2))
    track = np.stack([f.track_x for f in frames])      # [30, N_pooled, F_track]
    drivers = np.stack([f.driver_x for f in frames])   # [30, D, F_driver]
```

`frame(i)` is identical to `GraphExporter().export(analyser.build_graph_at_time(t_i))` - a test checks every array.
`seq.slice(a, b)` returns views, not copies. The file format is versioned, and the flag bit layout is stored in the file
and checked on load.

### What "continuous" means here

- **Smooth quantities** (positions, speeds, gaps, progress) are interpolated, so they change smoothly from frame to frame.
- **Wrap-around is encoded safely.** `track_s_m` and `lap_fraction` jump from the end of the lap to 0 at the
  start/finish line; `lap_fraction_sin` / `lap_fraction_cos` do not, and `progress_m` grows monotonically. Headings are
  sin/cos pairs for the same reason.
- **Discrete quantities change in steps** by nature: flags, race positions, pit state, proximity edges (they appear when
  a gap crosses 5 s or 50 m), the DRS window. Values that are undefined at a moment (e.g. a gap to a car a lap away) are
  masked, and the mask toggles accordingly.
- **A sequence can check itself.** `seq.continuity_report()` returns a `ContinuityReport` that flags a car that moves further between two frames than its
  speed allows (a teleport: bad data or a wrong time step) and race progress running backwards, and counts start/finish
  crossings. On the synthetic race the largest observed step is 1.01 times what the car's speed implies.

### Animation

```python
from f1strategy import RaceAnimator

anim = RaceAnimator(seq, colors=analyser.driver_colors(), title="2025 Belgian GP")
anim.save_gif("race.gif", every=2, fps=10)       # looping GIF
anim.save_png(120, "frame.png")                  # a single frame
rgb = anim.render(120)                           # [H, W, 3] uint8, e.g. to feed ffmpeg / imageio for an MP4
```

It is drawn from the sequence arrays, i.e. from the numbers a model is trained on. Static elements are drawn once; per
frame only colours, positions and texts change. All frames of a GIF share **one palette**, so flag colours do not
flicker. Cars use team colours when `session.results` has them (a fixed palette otherwise): `analyser.driver_colors()`
is `team_colors(session, codes)`.

| Parameter | Meaning |
|---|---|
| `every` | use every n-th frame; playback speed is `every x step_s x fps` times real time |
| `fps` | GIF frame rate (GIF delays have 10 ms resolution; browsers clamp very fast GIFs) |
| `max_frames` | guard (default 800): a GIF holds all frames in memory while it is written, so a longer one raises with a suggested `every` |
| `palette_colors` | size of the shared palette, 2-256 |

The command line picks `every` automatically so the GIF has at most 300 frames; with a Parquet dataset it draws the
GIF from a *decimated read* (`read_sequence(every=n)`), so a long 10 Hz race is never loaded in full.

### The point-by-point logic is unchanged

```python
G = analyser.build_session_graph(44, "Sector 2")                    # a sector snapshot, as before
for G in analyser.iter_graphs(times):                               # ...or a graph per frame
    plot_race_graph(G, f"frame_{G.graph['time_s']:.0f}.png")        # the original PNG plot
```

`python main.py` without `--continuous` behaves exactly as before.

## The graph schema

The graph is a `networkx.DiGraph`. Every relation is stored in both directions so message passing works.

**Nodes**

| Type | Id | Count |
|---|---|---|
| `track` | `"T0000"` ... | one per ~10 m of circuit (ring) |
| `driver` | 3 letter code, e.g. `"VER"` | one per car |

**Edges**

| `edge_type` | Between | Attributes |
|---|---|---|
| `track_next` / `track_prev` | consecutive track nodes (ring) | `length_m` |
| `on_node` / `occupied_by` | driver <-> its nearest track node | `offset_m` (along the track from the node), `lateral_m` |
| `proximity` | driver <-> driver | see the edge table below; created when the time gap is at most 5 s **or** the cars are within 50 m on the track (catches lapped traffic) |

**Graph attributes** (`G.graph`): `time_s`, `global` (dict, below), `track` (the `TrackModel`), `driver_codes`,
`driver_nodes` (`DriverNode` objects, ordered by race position), `race_control` (a `RaceControlState`: status, sector flags, DRS), `event`.

The tables below are the **exported feature schema** (`GraphExporter`); the same names exist as node / edge attributes
on the graph, except the derived ones (one-hots, sin/cos). They are checked against the code by a test.

### Track node features

<!-- BEGIN:track-features -->
| Feature | Meaning |
|---|---|
| `s_m` | Distance from the start/finish line along the lap, in metres. |
| `x_m` | World x of the node (frame of the FastF1 position feed), metres. |
| `y_m` | World y of the node, metres. |
| `z_m` | Elevation of the node, metres. |
| `heading_sin` | Direction of the track tangent, `sin(atan2(dy, dx))`. |
| `heading_cos` | Direction of the track tangent, `cos(atan2(dy, dx))`. |
| `curvature` | Signed curvature in 1/m, positive = left turn (from a ~12 m smoothed centre line). |
| `gradient` | Slope `dz/ds` (metre per metre). |
| `sector_1` | One-hot official timing sector 1 (boundaries come from the reference lap's sector times). |
| `sector_2` | One-hot official timing sector 2. |
| `sector_3` | One-hot official timing sector 3. |
| `is_corner` | 1 on the node closest to a numbered corner marker. |
| `corner_number` | Corner number of that marker (0 = none). |
| `marshal_sector` | Marshal sector the node lies in (-1 = unknown) - the unit in which sector yellow flags are issued. |
| `in_drs_zone` | Node is inside an inferred DRS activation zone. |
| `is_drs_start` | First node of a DRS zone (the activation line). |
| `is_drs_end` | Last node of a DRS zone. |
| `is_drs_detection` | Nearest node to a DRS detection point (only when you supply them, see Limitations). |
| `flag_yellow` | Yellow flag in this node's marshal sector. |
| `flag_double_yellow` | Double yellow in this node's marshal sector. |
| `flag_sc` | Safety car deployed (applies to every node). |
| `flag_vsc` | Virtual safety car deployed (every node). |
| `flag_vsc_ending` | VSC ending (every node). |
| `flag_red` | Red flag (every node). |
| `n_drivers` | Number of cars whose nearest track node is this one. |
<!-- END:track-features -->

### Driver node features

<!-- BEGIN:driver-features -->
| Feature | Meaning |
|---|---|
| `x_m` | Car position at the snapshot time (interpolated), metres. |
| `y_m` | Car position y, metres. |
| `z_m` | Car elevation, metres. |
| `speed_kmh` | Speed from the car data channel, interpolated. |
| `vx_mps` | Velocity x from the position feed (central difference over +-0.3 s), m/s. |
| `vy_mps` | Velocity y, m/s. |
| `heading_sin` | Direction of travel `sin(atan2(vy, vx))`; below 2 m/s the track tangent is used instead. |
| `heading_cos` | Direction of travel, cosine. |
| `heading_rel_track_sin` | Heading relative to the track tangent, sine (about 0 when aligned; large when spinning or in the pit lane). |
| `heading_rel_track_cos` | Heading relative to the track tangent, cosine. |
| `throttle` | Throttle in percent. |
| `brake` | Brake on (0/1). |
| `gear` | Gear. |
| `rpm` | Engine revs. |
| `drs_open` | DRS flap open (raw DRS channel 10, 12 or 14). |
| `drs_eligible` | Raw DRS channel equals 8 ("detected / eligible"; semantics are not officially documented). |
| `track_s_m` | Distance from the start/finish line of the car's projection onto the centre line, metres. |
| `lap_fraction` | `track_s_m` divided by the track length (jumps from 1 to 0 at the start/finish line). |
| `lap_fraction_sin` | `sin(2 pi lap_fraction)`: the wrap-safe encoding of the lap position, continuous across the line. |
| `lap_fraction_cos` | `cos(2 pi lap_fraction)`. |
| `lateral_offset_m` | Signed distance from the reference line, metres (+ = left). |
| `progress_m` | Cumulative race distance (laps x length + position); 0 at the line at lights-out, grid slots are slightly negative. |
| `lap_number` | Lap the car is on, from the timing table. |
| `position` | Live race position, ranked by `progress_m`. |
| `official_position` | Classified position at the end of the car's last completed lap (NaN before the first). |
| `gap_to_leader_s` | True time gap to the leader: how long ago was the leader where this car is now. |
| `gap_ahead_s` | Same, to the car directly ahead (NaN for the leader). |
| `gap_behind_s` | Same, of the car directly behind to this car (NaN for the last car). |
| `tyre_age` | Laps on the current set (FastF1 `TyreLife`). |
| `fresh_tyre` | Current set was new when fitted. |
| `stint` | Stint number. |
| `pit_stops` | Pit lane entries so far (a pure count of entries up to the snapshot time). |
| `in_pit` | Car is in the pit lane right now (between pit entry and the next lap's pit exit). |
| `on_track` | Position feed status is not `OffTrack`. |
| `pos_age_s` | Seconds since the newest *real* position sample behind this row (0 exactly at a sample, up to ~0.22 s; NaN before the first sample, grows if the stream stops). |
| `car_age_s` | Same for the car-data stream (speed, throttle, ...; ~0.24 s interval). |
| `pace_last3_s` | Mean of the last three completed representative laps (no in/out laps, none with SC/VSC/red), seconds. |
| `last_lap_time_s` | Time of the last completed lap, seconds. |
| `finished_or_retired` | More than 5 s have passed since the car's final lap timestamp. |
| `compound_soft` | One-hot: current tyre compound is SOFT. |
| `compound_medium` | One-hot: current tyre compound is MEDIUM. |
| `compound_hard` | One-hot: current tyre compound is HARD. |
| `compound_intermediate` | One-hot: current tyre compound is INTERMEDIATE. |
| `compound_wet` | One-hot: current tyre compound is WET. |
| `compound_unknown` | One-hot: compound unknown / not in the list above. |
<!-- END:driver-features -->

### Global features

<!-- BEGIN:global-features -->
| Feature | Meaning |
|---|---|
| `time_s` | Snapshot time in session seconds. |
| `leader_lap` | Lap of the race leader. |
| `laps_remaining` | Scheduled laps minus leader lap (NaN if unknown). |
| `race_fraction` | Leader lap divided by scheduled laps. |
| `is_green` | No flag anywhere: track status clear and no sector flags. |
| `is_yellow` | Yellow somewhere: track status yellow or any sector flagged. |
| `is_sc` | Safety car deployed. |
| `is_vsc` | Virtual safety car deployed. |
| `is_vsc_ending` | VSC ending. |
| `is_red` | Red flag. |
| `sc_in_this_lap` | Race control announced "SAFETY CAR IN THIS LAP" (reset at all-clear). |
| `yellow_unlocalised` | Track status says yellow but no marshal sector is known (messages missing). |
| `n_yellow_sectors` | Number of marshal sectors currently under yellow / double yellow. |
| `drs_enabled` | Race control has enabled DRS. Disabled until the first enabling message; unknown (masked) if there is no message feed at all. |
| `air_temp` | Air temperature, deg C. |
| `track_temp` | Track temperature, deg C. |
| `humidity` | Relative humidity, percent. |
| `pressure` | Air pressure, mbar. |
| `rainfall` | Rain (0/1). |
| `wind_speed` | Wind speed, m/s. |
| `wind_direction_sin` | Wind direction, sine. |
| `wind_direction_cos` | Wind direction, cosine. |
| `n_drivers` | Number of cars in the snapshot. |
<!-- END:global-features -->

### Proximity edge features

<!-- BEGIN:edge-features -->
| Feature | Meaning |
|---|---|
| `gap_s` | Time gap seen from the source car; **positive = the target is ahead**. NaN when undefined (e.g. a lap apart, never reached that point). |
| `progress_gap_m` | Difference in cumulative race distance, target minus source, metres. |
| `circular_gap_m` | Shortest signed distance along the track ignoring laps, in (-L/2, L/2]; this is what connects lapped traffic. |
| `lap_diff` | Whole laps the target is ahead of the source (negative = behind). |
| `rel_speed_kmh` | Target speed minus source speed. |
| `order_neighbor` | The two cars are consecutive in the running order. |
| `drs_window` | Source is the follower, within 1.0 s of the target and on the same lap (approximates the DRS rule with the true gap). |
<!-- END:edge-features -->

## Using the graph with a model

`GraphExporter.export(G)` returns a `GraphArrays` with, per snapshot:

| Array | Shape | Content |
|---|---|---|
| `track_x`, `track_mask` | `[N, F_track]` | track node features; mask `True` = value present |
| `driver_x`, `driver_mask` | `[D, F_driver]` | driver features, ordered by race position |
| `global_x`, `global_mask` | `[1, F_global]` | global features |
| `track_edge_index` | `[2, 2N]` | the ring, both directions |
| `driver_to_track` | `[D]` | track node (token) of every driver |
| `driver_edge_index`, `driver_edge_attr` | `[2, E]`, `[E, F_edge]` | proximity edges |

Categorical values are one-hot (compound, sector), angles are sin/cos, missing values are `0` with a mask (never NaN).
`GraphExporter(normalise=True)` rescales with rough physical constants (x / y by the track's bounding box, progress by
the race distance); for real training, compute statistics on your training set instead. `GraphArrays.validate()`
checks internal consistency and runs automatically after export and pooling. `to_dict()` is ready for
`np.savez_compressed`, `to_torch()` returns tensors if PyTorch is installed.

### BERT token budget

A BERT encoder has 512 positions. One token per driver plus a global token plus one per track node does not fit: at
10 m, Spa has 695 track nodes. `pool_track(factor)` merges neighbouring nodes (flags, DRS and corner markers use *max*
so no event is lost, continuous features use the mean, `n_drivers` is summed) and
`suggest_pool_factor(n_track, n_drivers, max_tokens=512)` picks the smallest factor that fits (2 for Spa with 20
drivers). `token_layout()` returns `token_type_ids` (0 global, 1 driver, 2 track) and per-type `position_ids`.

The three token types have different feature widths, so the model needs one linear projection per type plus a
token-type embedding, then feeds `inputs_embeds` to the encoder. A sketch (not part of the package and not run in this
repository's tests - adapt it freely)

## Command line reference

`python main.py`, `python -m f1strategy` and `f1-graph` are equivalent.

<!-- BEGIN:cli-options -->
| Option | Default | Meaning |
|---|---|---|
| `--year` | 2025 | Season. |
| `--event` | `Belgian Grand Prix` | Event name (fuzzy-matched by FastF1) or, if all digits, the round number. |
| `--session` | `R` | Session identifier: `R`, `Q`, `S`, `SQ`, `FP1`... |
| `--lap` | 44 | Lap whose sector crossings define the sector snapshots (taken when the **leader** crosses the sector line). |
| `--sectors` | all three | Any of `"Sector 1"` `"Sector 2"` `"Sector 3"`. |
| `--out-dir` | `graphs` | Where PNGs and `.npz` files go; in continuous mode also the dataset and GIF (`sequence_lap<from>-<to>`). |
| `--spacing` | 10 | Track node spacing in metres. |
| `--max-tokens` | 512 | Token budget used to choose the track pooling factor. |
| `--drs-detection-offset` | none | Estimate DRS detection points as *zone start minus this many metres*. |
| `--cache-dir` | `$F1_CACHE_DIR` or `~/fastf1_cache` | FastF1 cache directory. |
| `--continuous` | off | **Continuous mode**: also sample the race graph densely over a lap window, save it and render a GIF. |
| `--from-lap` | `--lap` | First lap of the continuous window (starts when the leader starts it). |
| `--to-lap` | `--from-lap` | Last lap of the window (ends when the leader completes it); above the session's last lap it is clamped, so `99` means the whole race. |
| `--step` | 1.0 | Seconds between two frames (or give `--hz`). |
| `--hz` | none | Frames per second of *data*, e.g. `10`; an alternative to `--step` (not the GIF rate: that is `--fps`). |
| `--format` | `parquet` | Dataset format: `parquet` (a directory, streamed in chunks), `npz` (one file, in memory) or `both`. |
| `--chunk-frames` | 2000 | Frames per Parquet part / in-memory chunk; this is what bounds the memory use. |
| `--gif-every` | auto | Use every n-th frame in the GIF; automatic means at most 300 frames. |
| `--fps` | 10 | Playback frames per second of the GIF. |
| `--no-gif` | off | Continuous mode: write only the dataset, no GIF. |
| `--no-snapshots` | off | Skip the sector snapshots (tables, plots, npz); needs `--continuous`. |
| `--no-tables` | off | Skip the console tables (sector snapshots). |
| `--no-plots` | off | Skip the PNG plots. |
| `--no-export` | off | Skip the `.npz` export. |
| `--verbose` | off | Debug logging (`-v`). |
<!-- END:cli-options -->

## Conventions

- **Units.** Metres, km/h (speed) and m/s (velocity), radians, seconds. FastF1 positions are in 1/10 m and are converted
  on the way in.
- **Session time.** Seconds since the start of the data stream (FastF1 `SessionTime`), *not* since the race start.
- **Angles** are `atan2(dy, dx)` in the position feed's frame; `curvature > 0` is a left turn.
- **Ids.** Track nodes `T0000`..., drivers by their 3 letter code.

## Building the corpus (bulk scraping)

```bash
chmod +x scripts/scrape.sh scripts/scrape_data.sh
scripts/scrape.sh                  # one background worker per season, 2019-2025
scripts/scrape_data.sh 2023        # or a single season in the foreground
```

**What the scripts do.**

- `scripts/scrape.sh` creates `scraping_logs/` and starts seven `nohup` workers (one per season 2019-2025), each running
  `scripts/scrape_data.sh <year>` and logging to `scraping_logs/output_<year>.log`. Each worker first activates a Python
  virtual environment: the path is hard-coded in the script (`/home/todortoth/F1/bin/activate`), **edit it to your own
  environment** before running.
- `scripts/scrape_data.sh <year>` loops over rounds 1 to 25 and runs, for every round, the stage-1 command in whole-race
  mode: `python main.py --year <y> --event <round> --session R --continuous --from-lap 1 --to-lap 99 --hz 10 --format parquet
  --out-dir parquet_datasets/<y>_round_<NN>.ds --no-gif --no-snapshots --no-tables --no-plots --no-export`. `--to-lap 99` is
  clamped to the last lap of the session, so every race is exported from the start of lap 1 to the chequered flag.
- The script is **resumable**: a round whose `.ds` directory exists is skipped. A round that exits with an error has its
  partial directory deleted, and the loop for that season then stops (calendars have fewer than 25 rounds, so the first
  "Invalid round" error is also what ends a season normally).
- Round numbers are zero-padded (`2019_round_01.ds`); inside each one the dataset sits in `sequence_lap1-<last lap>/`
  (e.g. `parquet_datasets/2019_round_01.ds/sequence_lap1-58/`).

**What comes out.** 152 rounds were scheduled over 2019-2025 (21 + 17 + 22 + 22 + 22 + 24 + 24). Each race is a Parquet dataset
in the [layout above](#parquet-datasets-polars): about 100 MB on disk per race (the 2019 Australian GP: 67.0 MB `drivers`,
36.9 MB `edges`, 0.5 MB `global`), ~50 000 frames at 10 Hz. The pre-training run found **150** usable race caches.

**Known failures and noise in the logs.**

- **Belgian GP 2021 (round 12)** fails with `ValueError: No usable lap to derive the track outline from.`: the race
  produced no clean timed lap to rebuild the track from, so there is nothing to export.
- FastF1 prints `Position data is incomplete!` for various drivers (e.g. numbers 241-243, which are not race cars) and
  `Lap timing integrity check failed` warnings; they are warnings of the source data, not errors of this pipeline.
  Debug lines such as `Failed to parse timedelta string '1 L'` (lapped cars' gap strings) in the 2023 log are likewise
  harmless: the round still completed.

**Monitoring.**

```bash
ps -ef | grep -E "scrape.sh|scrape_data.sh" | grep -v grep
tail -f scraping_logs/output_2023.log
```

**Verifying a dataset.** `tests/test_dataset.py` (a helper script, not a pytest test) opens a finished dataset, runs the
continuity report (teleports, backwards progress), then renders a diagnostic GIF from a decimated read (about 350 frames):

```bash
python tests/test_dataset.py parquet_datasets/2019_round_01.ds/sequence_lap1-58 --out-gif graphs/test.gif --fps 12
```

A dataset without `manifest.json` is incomplete (the manifest is written last) and the script says so.

## Training cache

`python -m f1strategy.pretrain.cache` turns the Parquet datasets into compact, **memory-mappable** NumPy files, one
directory per race, so that a training step never touches Parquet or Polars:

```bash
python -m f1strategy.pretrain.cache --src parquet_datasets --dst cache --stride 5        # --tokens 128, --overwrite
```

| Step | What happens |
|---|---|
| Discover | every directory below `--src` with a `manifest.json` and a `track.parquet` (the `sequence_lap*` level is found recursively); cache name = `<year>_round_<NN>` |
| Check | `check_manifest` requires `format == f1strategy-parquet`, `format_version == 1` and identical feature-name lists (track, driver, global, edge, flag bits) to the ones in `pretrain/schema.py`; at most 22 drivers, marshal sector ids <= 40 |
| Decimate | keep every `--stride`-th frame (default 5: 10 Hz -> 2 Hz). At 10 Hz neighbouring frames are near duplicates (and the real telemetry arrives at ~4.5 Hz), so stride 1 mostly multiplies disk and epoch time |
| Normalise | per race, with fixed physical scales rather than fitted statistics: x / y by the circuit bounding box, distances by lap length and race distance, pace centred on the race's median representative pace, gap features through `asinh`; values clipped to +-10; NaN stays NaN (= missing) |
| Pool the track | the ~10 m ring (e.g. 530 nodes in Melbourne) is pooled to **128 tokens**: *mean* for geometry, *max* for markers (corner, DRS), majority vote for the marshal sector. A token is thus a fixed fraction of the lap and all circuits share one position vocabulary |
| Pad | driver slots to 22, marshal sectors to 40 |
| Write | `np.lib.format.open_memmap` files, filled part by part, so building a cache is also bounded in memory |

Files per race (T frames after decimation, D = 22, M = 128):

| File | Shape / dtype | Content |
|---|---|---|
| `meta.json` | - | race constants, stride, driver codes, normalisation constants, `t_start` / `t_stop`, source path |
| `drv.npy` | `[T, D, 42]` float32 | normalised driver features (NaN = missing) |
| `drv_tok.npy` | `[T, D]` int16 | track token under each car (-1 unknown) |
| `present.npy` | `[T, D]` bool | the car exists in this frame |
| `glb.npy` | `[T, 23]` float32 | normalised global features |
| `ysec.npy`, `dsec.npy` | `[T, 40]` bool | yellow / double yellow per marshal sector (index = sector id - 1) |
| `edge.npy` | `[T, D, D, 7]` float16 | normalised proximity-edge features (NaN = missing / no edge) |
| `eexists.npy` | `[T, D, D]` bool | the edge exists |
| `t.npy` | `[T]` float64 | session time of the frame |
| `track.npy`, `track_marshal.npy` | `[128, 18]` float32, `[128]` int16 | pooled static track features and each token's marshal sector |

The 2019 Australian GP becomes 10,256 frames (0.5 s apart) and ~118 MB (`edge.npy` 69 MB and `drv.npy` 41 MB dominate); a cache
of all 150 races is therefore in the order of 15-20 GB. A cache that already has a `meta.json` is skipped unless
`--overwrite` is given, and a race that fails is reported as `SKIPPED (...)` without stopping the bulk build.

> **Excluded columns.** The training schema (`pretrain/schema.py`) lists **42** driver features: `official_position`, `pos_age_s`
> and `car_age_s` are commented out because they are treated as data leaks for the pretext tasks, and the dataset manifests were edited accordingly. `check_manifest` is strict, so a manifest that still lists
> those three columns is rejected. Stage 1 and its tables above still describe the full exporter output (45 driver features);
> everything from the training cache on (both pre-training models) works with the 42 features.

## Temporal (sequence) pre-training

`src/f1strategy/seqbert/` is the second pre-training model. The first one ([archived below](#archived-the-single-snapshot-model)) encoded
**one snapshot**: its tokens are the nodes of one graph, so attention runs over *space* and the model never sees how a race
moves. The temporal model turns each snapshot into **one vector** and runs a standard BERT encoder over a *sequence of such
vectors*, so attention runs over **time**. It reuses the schema, the caches and `RaceCache` of the first model unchanged; the
code of the first model has been removed from the repository (its results are kept in the archive).

<p align="center">
  <img src="docs/images/fig1_architecture.png" alt="Pipeline of the temporal model: sequence of graphs, graph to vector, temporal BERT encoder, heads" width="900"><br>
  <em>The temporal pipeline (generated by <code>seqbert.visualize</code>). 0: a window of T graphs. I: every graph is turned into
  one vector (GNN, flatten or sector). II: <code>[CLS]</code> + T vectors go through a bidirectional <code>nn.TransformerEncoder</code>
  with learned time positions; in task Z a block of vectors is replaced by a dummy vector first. III: a 1-layer linear head
  reconstructs the flattened frame at every time step, and <code>[CLS]</code> feeds the contrastive loss.</em>
</p>

```mermaid
flowchart LR
    NPY[("cache/YEAR_round_NN")] --> W["WindowIndex<br/>T graphs, step from lap time"]
    W --> M["SeqMasker<br/>B ghost - T tyres - P pit window - Z zone"]
    M --> G["graph encoder (per frame)<br/>flatten / sector / gnn"]
    G --> V["T vectors + CLS<br/>Z: block -> dummy vector"]
    V --> TF["nn.TransformerEncoder<br/>attention over time"]
    TF --> H1["1-layer head<br/>flattened frame, MSE / cosine"]
    TF --> H2["CLS -> projection<br/>contrastive loss"]
```

### From snapshots to sequences

| | Snapshot model (`pretrain`) | Temporal model (`seqbert`) |
|---|---|---|
| Token | a graph element: `[GLOBAL]`, a driver slot, a track token (151 per snapshot) | one whole graph (one time step), plus `[CLS]` |
| Attention over | the graph (ring distance and proximity edges as bias) | time (learned absolute time positions) |
| Graph handling | inside the transformer | in a separate *graph encoder* that returns one vector per frame |
| Input | one frame | T consecutive frames (10 s, 1 lap or 10 laps) |
| Tasks | A telemetry cells, B ghost car, C flags, D strategy cells | B ghost car, T tyre set, P pit-return window, Z zone, K contrastive |
| Head | task-specific MLPs | one linear layer on the flattened frame (+ a projection head for K) |
| Permutation-equivariant over cars | yes | no: the vector keeps every car in its slot (needed by the linear head) |

The encoder is the PyTorch `nn.TransformerEncoder` (BERT-style: bidirectional, GELU, learned absolute positions, a `[CLS]`
summary token); `transformers` is not required.

### The three sequence scales

A window is defined in physical time so that the same code serves every circuit (`seqbert/config.py`). The number of tokens
is fixed per scale, so batches stack; the time between two tokens is derived from the race's median representative lap
time (`pace_ref_s` in `meta.json`) and rounded to a whole number of cache frames (the cache is 2 Hz, 0.5 s per frame).

| Scale | Window | Tokens | Cache frames per token | Time per token | Example (Melbourne 2019, lap ~90 s) |
|---|---|---|---|---|---|
| `short` | 10 s | 20 | 1 | 0.5 s | 20 frames = 10 s |
| `medium` | 1 lap | 96 | `round(lap / 96 / 0.5 s)` = 2 | ~1 s | 191 frames = 95.5 s |
| `long` | 10 laps | 192 | `round(10 lap / 192 / 0.5 s)` = 9 | ~4.5 s | 1,720 frames = 860 s |

<p align="center">
  <img src="docs/images/fig4_scales.png" alt="The three window scales on the same race" width="760"><br>
  <em>The three scales on the 2019 Australian GP: the blue band is one window, the blue ticks are its tokens (mean field speed
  in grey).</em>
</p>

Because the rounding is to whole frames the realised window is slightly different from the nominal one (95.5 s instead of 90 s
for one lap here). The token counts are a trade-off between temporal resolution and memory: the graph encoder processes
`batch x tokens` frames per step and the transformer adds a `T x T` attention per sample, so the long scale is the one to
size carefully (see [measured cost](#measured-cost-and-the-benchmark)). Override a scale with `--n-tokens`, `--span-s` or
`--span-laps` (a single value for a single-scale run, `short=20,long=96` per scale in a mixed run). A run trains one scale
(`--scale short`) or all of them at once (`--scale mixed`, see [Training the temporal model](#training-the-temporal-model)):
the model has a learned *scale embedding* and an optional elapsed-time embedding for that.

### Windows and the validation split

* **`WindowIndex`** lists every window `(race, first frame, frame step)` of a scale. Windows start every quarter of their span
  (`hop_frac = 0.25`, i.e. 75 % overlap) and a window is kept only if at least 90 % of the frames in its span are usable
  (finite time, at least two cars). Unusable frames inside a kept window are not dropped: they are padding keys in the
  transformer's attention mask.
* **Sampling:** windows that contain a flagged frame (yellow, SC, VSC, red) get weight 3 in the `WeightedRandomSampler`.
* **No leakage between train and validation.** Windows overlap heavily, so a random split would put near-identical windows on
  both sides. With >= 5 races whole races are held out (`--val-frac`, seeded). With fewer races each race is cut into blocks of
  `max(--block-s, 2 x window span)`; every k-th block (k = round(1 / `--val-frac`), reduced when the race has fewer blocks) is
  validation. A window is validation only if it lies completely inside a validation block, and training only if it touches no
  validation block at all; windows straddling a boundary are dropped, so the embargo is the whole window.
* Tensors of a window (all `[T, ...]`): `drv` (22 x 42), `tok`, `present`, `glb`, `ysec`, `dsec`, `edge` (22 x 22 x 7),
  `eexists`, plus the race's pooled `track` (128 x 18) and `track_marshal` once, and `ok` (usable frame) and `t`.

### Step I: graph to vector

Three interchangeable encoders implement the "Graph to vector" box (`--graph-encoder`); each maps one masked frame to a vector
of size `hidden`. Hidden values enter as `[value * visible, visible]`, never as a silent zero, and absent cars are all-zero.

<p align="center">
  <img src="docs/images/fig2_graph_to_vector.png" alt="One race graph and the three ways to turn it into a vector" width="900"><br>
  <em>One real frame (2019 Australian GP): (a) the graph, (b) sector pooling, (c) the GNN's nodes and edges, (d) the flattened
  driver matrix.</em>
</p>

| Encoder | What it does | Parameters (`small`, whole model) | Notes |
|---|---|---|---|
| `flatten` | concatenates the visible numbers of the frame and projects them linearly: drivers (22 x (2 x 42 + 2)), proximity edges (22 x 22 x (2 x 7 + 1)), global (2 x 23), the 128 x 6 flag bits; the circuit (128 x 18 static features) is projected once per sample and added to every frame; LayerNorm | 8.33 M | cheapest, keeps every slot and value exactly; the baseline |
| `sector` | cuts the lap ring into 16 equal arcs; per arc: mean static track features, flag bits (max), car count, the visible-weighted mean of the features of the cars in the arc and the visible fraction; a shared MLP per arc + arc embedding, arcs concatenated and projected; a global branch adds the global features and which car slots are masked | 5.76 M | most abstract: a car is only seen through its arc; strong on "where is the traffic", weak on a single car's exact values |
| `gnn` | a graph-attention network (2 pre-LN layers, 4 heads) on `[global] + 22 cars + 32 coarse track nodes`; edges = ring neighbours, car <-> the track node it is on, car <-> car proximity edges (their features become an attention bias per head), global <-> all; absent cars are never attended to; read-out = global node, the 22 car nodes in slot order, mean of the track nodes, then a linear projection | 6.27 M | most expressive, ~3x the time of `flatten` per step on CPU |

All three read cars **slot by slot** (a car keeps its place in the vector). That is deliberate: the head is a single linear
layer that has to reconstruct "slot 7's features" from the contextualised vector, so the vector must know which slot is which
and which slots are masked. The price is that, unlike the snapshot model, the temporal model is not permutation-equivariant
over cars. Slots are alphabetical by driver code within a race, so there is no identity across races.

### The temporal BERT

```
frames (T graphs) -> graph encoder -> T vectors [B, T, H]
   task Z: the masked block of vectors is replaced by the dummy vector (-0.1 / +0.1 alternating over the H dims, or zeros)
[CLS] + vectors -> + learned time position (T + 1) + learned scale embedding -> LayerNorm -> dropout
   -> nn.TransformerEncoder (pre-LN, GELU, batch_first, key-padding mask for unusable frames) -> final LayerNorm
   -> tokens [B, T, H]  (index 0 = [CLS])
1-layer head:  Linear(H -> 1155) = drivers 22 x 42 | global 23 | track 2 x 40 marshal-sector flags + 128 cars-per-token
projection head (contrastive):  [CLS] -> Linear -> GELU -> Linear(64)
```

| Preset | hidden | layers | heads | FFN | GNN width | Whole model, `flatten` encoder |
|---|---|---|---|---|---|---|
| `tiny` | 128 | 2 | 4 | 512 | 64 | 2.2 M (smoke tests / CPU) |
| `small` | 256 | 6 | 8 | 1024 | 128 | 8.3 M |
| `base` | 384 | 8 | 8 | 1536 | 128 | not measured |

The dummy vector is added *before* the time positions, so a masked step still knows where in the window it sits. The Z-masked
steps' vectors do not depend on anything in the masked frames (the graph encoder's output is thrown away), which is tested.
The graph encoder still runs on the masked frames (their output is discarded); skipping them is an easy saving that has not
been done.

**One model for several scales.** The same weights read windows of 20, 96 and 192 tokens: attention works on any length (unusable
frames are padding keys), the learned time positions cover up to 256 tokens, and a learned *scale embedding* tells the model which
of the three it is looking at. A token means 0.5 s, about 1 s or about 4.5 s depending on the scale, and token index `i` therefore
means a different time; the optional `--time-embed` (config `time_embed`) adds a sin / cos embedding of the *elapsed seconds* since the
first token of the window (12 log-spaced periods from 2 s to 4000 s), so the same wall-clock distance looks the same at every scale.
It adds one linear layer and is off by default, so older checkpoints still load.

### The temporal pretext tasks

Tasks A (telemetry cells) and C (flags) of the snapshot model are not used here. Every sample of a batch gets exactly one task
(`--task-probs`, default 25 % each), so each loss and its leak control stay clean.

<p align="center">
  <img src="docs/images/fig5_task_masks.png" alt="Which cells each temporal pretext task hides" width="760"><br>
  <em>What each task hides in one real 20-frame window (rows = car slots, columns = time steps; red = hidden, green = the
  visible reference car of task P). In task P the hidden set moves with the traffic.</em>
</p>

| | Task | What is hidden | Reconstructed |
|---|---|---|---|
| **B** | Ghost car | **all 42 features of one car in every frame** of the window (cars present in > 50 % of the usable frames; one per sample); the car's ring position stays visible in `relational` mode (`--ghost-edge-mode`) | its whole feature vector at every time step |
| **T** | Tyre set | for one car, in every frame: the compound one-hot (6) and `tyre_age`, `fresh_tyre`, `stint`, `pit_stops`, i.e. "which tyres are on it and how long ago were they fitted" | the same cells (compound by arg-max accuracy, tyre age in laps) |
| **P** | Pit-return window | for a random reference car X, frame by frame: every car whose true time gap to the leader is **18-24 s larger than X's** (`--pit-window`), i.e. the traffic X would rejoin into after a pit stop (about the pit-lane time loss). X stays visible; the hidden set changes with the cars | all features of the hidden cars: gap to the leader, position, speed, **compound and tyre age** (is the traffic on fresh or worn tyres?) |
| **Z** | Zone | whole **graph vectors** of one contiguous block, by default the middle 35 % of the window (`--zone-frac`, `--zone-position middle|random`), replaced by the dummy vector (`--mask-fill alt|zero`) after the graph encoder | the flattened frame (drivers, global, marshal-sector flags, cars per token) at every masked step, through the 1-layer head |
| **K** | Contrastive (optional) | nothing; light random vector dropout (15 %) on both views | `[CLS]` embeddings of two windows of the same circuit and race phase must match, other circuits must not (see [below](#contrastive-objective)) |

How the tasks relate to the strategic questions the model is meant to serve: T forces the model to infer tyre state from pace,
pit activity and the field around it; P forces it to model *where the field is spread out in time* behind a car, which is
exactly the question "if I pit now, where do I come out, and on whose tyres?"; Z forces it to interpolate and extrapolate
the evolution of the whole field across a gap; B forces it to place a missing car from the others' reactions over time.

The task-P reference car is drawn among the cars that have at least one car in the window in some frame of the window (weighted
by how many frames that is). If no car qualifies (a very spread-out field or a short window), the sample has no target and
contributes nothing to the loss.

### Temporal leakage controls

The leak maps of the snapshot model carry over (`pretrain/schema.py`), applied per frame and over the whole window; `seqbert`
adds the rules for a hidden car across time. Everything is enforced in `seqbert/masking.py` and covered by `tests/pretrain/`.

* **Whole-car masks (B, P):** all features of the car are hidden. On every proximity edge touching a hidden car the edge
  features that restate its speed (`rel_speed_kmh`) and its gaps / position (`gap_s`, `order_neighbor`, `drs_window`) are hidden.
  `--ghost-edge-mode` (task B, default `relational`) and `--pit-edge-mode` (task P, default `topology`, the harder choice) can
  hide all edge values (`topology`) or edge existence as well (`none`); in `topology` / `none` the car's ring position is hidden too.
* **Task P hides one more thing:** `gap_ahead_s` and `gap_behind_s` of **all** cars in every frame that has a hidden car, because
  the gap of a visible neighbour to a hidden car *is* the hidden car's gap.
* **Task T** hides exactly the compound one-hot and `tyre_age`, `fresh_tyre`, `stint`, `pit_stops`: `stint` and `pit_stops` would
  otherwise reveal when the set was fitted.
* **Task Z** hides complete frames *after* the encoder; a test overwrites the masked frames of the raw input with noise and
  requires bit-identical output. A second test does the same for a ghost car (in `topology` mode).
* **Never masked:** track flags and the global status (task C is gone), so they are available context everywhere.
* **Known soft leak, left in on purpose:** the other cars' `position` values reveal *which rank* is missing in tasks B and P, and
  the visible gaps bracket a hidden car's gap. That is genuine context rather than a copy; hide `position` of all cars in those
  frames too if you want the harder variant.
* **Excluded columns:** `official_position`, `pos_age_s` and `car_age_s` are not in the training schema (see the note under
  [Training cache](#training-cache)), so none of the tasks can use them.
* **No partial speed masks any more** (task A is gone), so the old rule "hide `vx`/`vy` with speed" only matters through the
  whole-car masks.

### Losses and metrics

* **Targets and cells:** the head's output is the flattened frame; each task owns a different set of cells (B: the ghost's
  features in every frame; T: the tyre cells; P: the hidden cars' cells; Z: every valid cell of the masked frames). The loss of
  a task is the mean over its own cells; the total is the mean over the tasks present in the batch (there are no per-task
  weights; use `--task-probs` to change how often each occurs).
* **`--loss-kind`:** `mse` (default; also used for the binary and compound cells, which is the Brier score for those),
  `huber` (delta 1) or `cosine` (1 - cosine similarity of the predicted and true masked cells per time step);
  `--cos-weight` adds the cosine term to `mse` / `huber`.
* **Validation:** `--eval-windows` validation windows (evenly spaced) are evaluated every `--eval-every` steps with *every*
  task forced in turn and the same masks each time (a generator seeded per task). Errors are reported in physical units:

| Task | Metrics in the log (`eval` entry) | Baselines in the same entry |
|---|---|---|
| B | `B/position_mae`, `B/speed_kmh_mae`, `B/gap_to_leader_s_mae`, `B/tyre_age_mae`, `B/compound_acc`, `B/mse` | `*_mean` (predict the batch mean), `B/compound_majority_acc` |
| T | `T/tyre_age_mae`, `T/stint_mae`, `T/pit_stops_mae`, `T/compound_acc`, `T/mse` | `*_mean`, `T/compound_majority_acc` |
| P | `P/gap_to_leader_s_mae` (seconds), `P/position_mae`, `P/speed_kmh_mae`, `P/tyre_age_mae`, `P/compound_acc`, `P/mse` | `*_mean`, `P/compound_majority_acc` |
| Z | `Z/speed_kmh_mae`, `Z/throttle_mae`, `Z/rpm_mae`, `Z/position_mae`, `Z/tyre_age_mae`, `Z/compound_acc`, `Z/mse` | `*_mean` and **`Z/*_interp`: linear interpolation across the masked block** |

The interpolation baseline is the one to watch: it needs no learning and is hard to beat for smooth quantities, so a zone
model that does not beat it has not learned dynamics yet. The contrastive steps log `top1`, the in-batch retrieval accuracy of
the partner window.

### Contrastive objective

An optional extra objective (`--p-contrast`, share of contrastive steps, 0 = off) that teaches `[CLS]` what kind of track and
which moment of a race a window is from: Monaco (slow) and Monza (fast) must be apart, the start of the same circuit in
different years must be close.

* **Groups.** `circuit_ids` recognises the same circuit in different years from the pooled curvature profile (correlation
  >= 0.9 and lap length within 3 %; layouts that changed are a new circuit). A window's *phase* is the race fraction at its
  centre in `--phase-bins` bins (default 10, i.e. 10 % of the race; the start of a race is bin 0). A (circuit, phase) pair is
  one group.
* **Pairs.** `PairBatchSampler` draws `--pairs` groups per batch, preferring different circuits, and two windows per group
  (from different races, i.e. years, when the group has them). The two windows are the positive pair; all other windows in the
  batch are negatives.
* **Loss.** NT-Xent over the 2P `[CLS]` projections (MLP to 64 dims) at `--temperature` 0.1, weighted by `--contrast-weight`.
  Both views get 15 % random vector dropout. In a mixed run the pairs of a contrastive step are drawn within the scale of that step.
* **Caveats.** It is only meaningful with several races and years; on a single race it degenerates to "nearby windows of the
  same race". A phase bin of 10 % is coarse for the short scale (many different moments share a bin), so for `short` use more
  bins; for `medium` and `long` a bin is a good "stage of the race".

### Training the temporal model

```bash
# 1) the cache (stride 5 = 2 Hz) is shared with every other consumer of the training schema
python -m f1strategy.pretrain.cache --src parquet_datasets --dst cache --stride 5

# 2) what can this machine carry? (time per step, parameters; peak GPU memory on CUDA)
python -m f1strategy.seqbert.bench --cache cache --scales short medium long --encoders gnn --probe --preset base

# 3) all three scales at once: ONE run, one model; every step draws one scale and uses that scale's batch size
python -m f1strategy.seqbert.train --cache cache --out runs/mixed_gnn --scale mixed --graph-encoder gnn --preset base \
    --batch-sizes short=128,medium=32,long=16 --scale-probs short=0.55,medium=0.35,long=0.10 --time-embed \
    --steps 30000 --lr 2e-4 --warmup 2000 --weight-decay 0.05 --dropout 0.15 \
    --eval-every 1000 --eval-windows 128 --workers 12 --amp

# 3b) the alternative to compare against: a curriculum, one scale per run, each stage from the best weights of the previous one
python -m f1strategy.seqbert.train --cache cache --out runs/short_gnn --scale short --graph-encoder gnn --preset base \
    --batch-size 64 --steps 30000 --lr 2e-4 --warmup 2000 --weight-decay 0.05 --dropout 0.15 \
    --eval-every 1000 --eval-windows 128 --workers 8 --amp
python -m f1strategy.seqbert.train --cache cache --out runs/medium_gnn --scale medium --graph-encoder gnn --preset base \
    --batch-size 32 --steps 12000 --lr 1e-4 --warmup 500 --weight-decay 0.05 --dropout 0.15 \
    --eval-every 500 --eval-windows 128 --workers 8 --amp --init-from runs/short_gnn/best.pt
python -m f1strategy.seqbert.train --cache cache --out runs/long_gnn --scale long --graph-encoder gnn --preset base \
    --batch-size 16 --steps 3000 --lr 5e-5 --warmup 200 --weight-decay 0.05 --dropout 0.15 \
    --eval-every 250 --eval-windows 128 --workers 8 --amp --init-from runs/medium_gnn/best.pt

# 4) continue an interrupted run (weights, optimiser, step and learning-rate schedule)
python -m f1strategy.seqbert.train ...same arguments... --resume runs/mixed_gnn/ckpt.pt

# 5) figures and plots, tests
python -m f1strategy.seqbert.visualize --cache cache --out figures
python tests/visualize_training_loss.py --log runs/short_gnn/log.jsonl
python -m pytest tests/pretrain
```

| Option | Default | Meaning |
|---|---|---|
| `--cache`, `--out` | required | cache directory and run directory |
| `--scale` | `short` | `short` / `medium` / `long` (10 s / 1 lap / 10 laps), or `mixed` = several scales at once in one model |
| `--scales` | `short,medium,long` | the scales of a `--scale mixed` run |
| `--scale-probs` | `short=0.5,medium=0.35,long=0.15` | mixed: share of the steps per scale (normalised; every scale must be listed). `long` has only ~3,000 windows, so it gets the smallest share |
| `--batch-sizes` | `short=128,medium=32,long=16` | mixed: batch size per scale (about 3,000 frames per step each; `--batch-size` sets the same size for every scale). A single-scale run uses `--batch-size` |
| `--n-tokens`, `--span-s`, `--span-laps` | scale default | override the number of tokens or the window length: one value, or `short=20,long=96` per scale |
| `--time-embed` | off | add an embedding of the elapsed seconds (recommended for mixed runs, see [the temporal BERT](#the-temporal-bert)) |
| `--graph-encoder` | `flatten` | `flatten` / `sector` / `gnn`, see [Step I](#step-i-graph-to-vector) (`gnn` was clearly best, see [results](#results-so-far-and-status)) |
| `--preset` | `small` | `tiny` / `small` / `base`, see [the temporal BERT](#the-temporal-bert) |
| `--steps`, `--batch-size` | 2000, 32 / 16 / 8 | optimiser steps; samples per step (default by scale: short / medium / long) |
| `--lr`, `--warmup`, `--weight-decay`, `--grad-clip` | 3e-4, 100, 0.01, 1.0 | AdamW (betas 0.9 / 0.98), linear warm-up, cosine decay to 0. **5e-4 was too high** (see [results](#results-so-far-and-status)) |
| `--dropout` | 0.1 | dropout of the temporal encoder |
| `--resume`, `--init-from` | none | `--resume ckpt.pt` continues a run exactly; `--init-from best.pt` starts from the weights only (new optimiser, step 0), used for the next scale |
| `--amp`, `--device`, `--workers`, `--seed` | off, auto, 2, 0 | bf16 autocast, device, DataLoader workers, RNG seed (the same seed gives the same validation races) |
| `--task-probs` | `B=0.25,T=0.25,P=0.25,Z=0.25` | share of samples per task (normalised) |
| `--zone-frac`, `--zone-position`, `--mask-fill` | 0.35, `middle`, `alt` | task Z: masked share, where, dummy vector (`alt` = -0.1/+0.1, `zero`) |
| `--pit-window` | `18,24` | task P: seconds behind the reference car |
| `--ghost-edge-mode`, `--pit-edge-mode` | `relational`, `topology` | edge visibility around hidden cars, see [leakage controls](#temporal-leakage-controls) |
| `--loss-kind`, `--cos-weight` | `mse`, 0 | `mse` / `huber` / `cosine`; weight of an extra cosine term |
| `--loss-norm` | `none` | `feature`: divide every column's error by the variance of its targets, so slowly varying quantities (position, tyre age, compound) count as much as noisy telemetry. Untested at scale; a one-race check showed no clear effect |
| `--p-contrast`, `--pairs`, `--phase-bins`, `--temperature`, `--contrast-weight` | 0, 8, 10, 0.1, 1.0 | contrastive steps, see [above](#contrastive-objective) |
| `--val-frac`, `--block-s` | 0.1, 180 | validation share; block length (seconds) of the few-races split |
| `--eval-every`, `--eval-windows` | 250, 64 | evaluation interval; validation windows per task |
| `--select-tasks` | `BTPZ` | `best.pt` = lowest mean validation MSE (normalised units) over these tasks |

Files in `--out`: `args.json` (all arguments, model config, validation races), `log.jsonl` (one line per step with the per-task
losses, `grad_norm`, `top1` for contrastive steps and an `eval` entry plus `val_loss` / `best_val` / `is_best` at evaluation
steps; appended to, never overwritten), `best.pt` (the weights at the best validation loss: use this one for the next stage and
for fine-tuning) and `ckpt.pt` (the latest evaluation point with the optimiser state, for `--resume`). A step whose gradient is
not finite is skipped and reported. The console prints the baselines next to the metrics (`*_mean`, `*_interp`,
`*_majority_acc`). Keep the process alive and raise the file limit for long runs
(`nohup bash -c "ulimit -n 65536 && python -m f1strategy.seqbert.train ..." > run.log 2>&1 &`).

**Mixed runs (`--scale mixed`).** A batch needs a single sequence length, so every step draws *one* scale with probability
`--scale-probs`, takes a batch of that scale's size from its own data stream and passes that scale's id to the model; all three
share every weight. The validation split uses the same held-out races for all scales. At every evaluation each scale is
evaluated on its own (`log.jsonl` keys and console lines are prefixed `short/`, `medium/`, `long/`, e.g. `medium/Z/mse`),
`val_loss` is the **mean over the scales** of the per-scale validation loss (`val_loss_by_scale` has the parts) and selects
`best.pt`; in addition `best_short.pt`, `best_medium.pt` and `best_long.pt` keep the best point of each scale, because the mean can
hide a scale's optimum. The step log carries the `scale` of every step and the workers (`--workers`) are shared between the
scales. Checkpoints store `scale: "mixed"` and the token count per scale in `scales`.

**If a run goes bad.** Watch `gnorm` in the log. A sudden rise of the training loss that never recovers is an optimiser
instability (see [results](#results-so-far-and-status)): stop, then restart from `best.pt` with `--init-from` and a lower
`--lr`; `ckpt.pt` is the latest point, which may already be after the spike.

**Which length to train on.** The three scales differ in what they teach and in how much data they have (149 races): short
310,185 training windows, medium 34,549, long 3,054. *Short* teaches the graph encoder and the dynamics (most data, the zone
baseline is meaningful), *medium* (one lap) is the strategy scale, *long* only adds stint-level context and has too few windows to
carry a model alone. The supervisor's design is to train **all three at once** (`--scale mixed`): one checkpoint that reads every
horizon, with the abundant short windows regularising the rare long ones. The main run is therefore the mixed one, with
`--time-embed` and a small share for `long` (about 10 %, 3,000 windows are seen many times over). Whether mixing beats the
curriculum (short, then medium, then long, with `--init-from`) is **not known yet**: compare the per-scale `best_<scale>.pt` of the mixed
run with the single-scale checkpoints at the same scale, and read the interpolation / mean / majority baselines in the same log.

### Measured cost and the benchmark

`seqbert.bench` times one full training step (masking, forward, backward, optimiser) for every combination of scale, encoder
and batch size on one fixed batch, so data loading is **not** included; `--probe` doubles the batch size until it no longer
fits (CUDA out-of-memory) or a step takes more than 30 s. On CUDA it reports torch's peak allocated memory; on CPU only the
process high-water mark, which is not comparable between rows. Measured on the author's GPU, `base` preset (16.39 M
parameters), GNN encoder, fp32:

| Scale | Tokens | Batch | Frames per step | s per step | Peak memory (MB) |
|---|---|---|---|---|---|
| short | 20 | 64 / 128 / 256 | 1,280 / 2,560 / 5,120 | 0.06 / 0.09 / 0.15 | 1,834 / 3,387 / 6,498 |
| medium | 96 | 16 / 32 / 64 / 128 | 1,536 / 3,072 / 6,144 / 12,288 | 0.06 / 0.10 / 0.18 / 0.43 | 2,132 / 3,981 / 7,680 / 15,059 |
| long | 192 | 8 / 16 / 32 / 64 | 1,536 / 3,072 / 6,144 / 12,288 | 0.06 / 0.10 / 0.18 / 0.35 | 2,132 / 3,976 / 7,667 / 15,051 |

Largest batch that fit: 256 (short), 128 (medium), 64 (long). Memory grows linearly with `batch x tokens` (about 1.2 MB per
frame for the GNN), so the same number of frames costs the same at every scale. The other encoders are cheaper (`small`
preset, fp32, `long`, batch 8: 0.4 GB `sector`, 0.5 GB `flatten`, 1.8 GB `gnn`), but in time all three are within a factor of two
on a GPU: the step is launch-bound at small batch sizes (0.03-0.07 s regardless of batch). **In real runs the step takes about
0.085 s at every scale, i.e. data loading is the bottleneck**, not the GPU: use `--workers 8` or more. Attention over time is
`T x T` per sample and layer, so at 192 tokens it is small; a 1,800-token "10 laps at 0.5 s" window would cost ~90x more.

### Figures for reports

`python -m f1strategy.seqbert.visualize --cache cache --out figures` renders five figures from the real cache (the ones in this
README are from the 2019 Australian GP): `fig1_architecture.png` (the pipeline), `fig2_graph_to_vector.png` (a graph and its
three vectorisations), `fig3_sequence.png` (a 10 s sequence of eight frames with a ghost car and its hidden speed trace),
`fig4_scales.png` (the three window scales on one race) and `fig5_task_masks.png` (what each task hides).

<p align="center">
  <img src="docs/images/fig3_sequence.png" alt="A sequence of eight graphs with a ghost car" width="900"><br>
  <em>A 10 s sequence (task B): the red car is a ghost in every frame; below, its hidden speed against the other cars.</em>
</p>

### Using a temporal checkpoint

There is no `load_encoder` helper for the temporal model yet. A checkpoint (`best.pt` or `ckpt.pt`) is rebuilt like this, with *everything visible*
(`SeqMasker.plain` with no token dropout), which is the input a fine-tuning head would see:

```python
import torch
from f1strategy.seqbert import data as D
from f1strategy.seqbert.config import SCALES
from f1strategy.seqbert.masking import SeqMasker
from f1strategy.seqbert.model import SeqBertConfig, SeqF1Bert

ck = torch.load("runs/short_gnn/best.pt", map_location="cpu")
model = SeqF1Bert(SeqBertConfig(**ck["cfg"])).eval()
model.load_state_dict(ck["model"])

name = ck["scale"] if ck["scale"] != "mixed" else "medium"       # a mixed checkpoint reads every scale: pick yours
scale = SCALES[name]
ix = D.WindowIndex(D.open_races("cache"), scale)
raw = torch.utils.data.default_collate([D.WindowDataset(ix)[0]])       # one window
mb = SeqMasker().plain(raw, token_dropout=0.0)                         # nothing masked
h = model.encode(mb, scale.scale_id)                                   # [B, 1 + T, hidden]; h[:, 0] is [CLS]
```

If the checkpoint was trained with `--n-tokens`, `--span-s` or `--span-laps`, build the same scale (`dataclasses.replace`) before
making the windows. A mixed checkpoint (`ck["scale"] == "mixed"`, token counts in `ck["scales"]`) works at each of its scales; use
the one you fine-tune on (and `best_<scale>.pt` for that scale). `h[:, 0]` summarises the sequence; `h[:, 1:]` are the time-contextualised graph vectors.

### Results so far and status

**What has been run.** The code is covered by the offline tests in `tests/pretrain` (cache, race-cache readers, windows, task
masks and leakage, encoders, contrastive objective, benchmark, training CLI with resume / init-from / non-finite gradient /
every option) and has been trained on the real corpus: 149 races (2019-2025), whole-race hold-out of 15 races. Four experiments
exist; the numbers below are validation numbers on held-out races, compared with the baselines in the same log.

**1. First run (`sector` encoder, `long` scale, 2,000 steps at batch 4): no learning.** It saw 8,000 windows (about 0.5 % of
what the snapshot model saw) and every task was at baseline level (e.g. tyre-compound accuracy 0.32 against 0.67 for always
guessing the majority class). It proved that the pipeline runs end to end at the 10-lap scale, nothing more.

**2. Encoder comparison (`small` preset, `short` scale, 20,000 steps at batch 64, learning rate 5e-4).** At each run's best
checkpoint (the validation loss is the mean MSE of the four tasks in normalised units):

| | flatten | sector | **gnn** | baseline |
|---|---|---|---|---|
| best step | 7,000 | 10,000 | 7,000 | |
| validation loss | 0.169 | 0.142 | **0.105** | |
| B ghost car: position MAE (places) | 4.6 | 4.3 | **2.9** | 5.1 (mean) |
| B ghost car: speed MAE (km/h) | 67 | 55 | **42** | 84 (mean) |
| T tyre set: compound accuracy | 0.59 | 0.64 | **0.67** | 0.41 (majority class) |
| T tyre set: tyre-age MAE (laps) | 6.8 | 6.3 | **6.0** | 9.3 (mean) |
| P pit-return window: gap MAE (s) | 20.6 | 24.2 | **16.6** | 24.3 (mean) |
| P pit-return window: position MAE (places) | 3.1 | 2.9 | **2.4** | 3.2 (mean) |
| Z zone: speed MAE (km/h) | 65 | 66 | 59 | **15.9 (interpolation)** |

* **The GNN encoder is clearly the best** on every task and costs only ~18 % more time (1,405 s against 1,186 s for 20,000 steps).
* **B, T and P beat their baselines with the GNN. Zone masking (Z) is not learned by any encoder**: it is far behind linear
  interpolation (and on the slow quantities, position and tyre age, it stays at the mean-baseline level although interpolation
  is almost exact).
* **All three runs became unstable after about 8,000-11,000 steps** (the training loss jumped to about twice its value and never
  recovered, in each run at a different step). This is an optimiser instability, not over-fitting (the *training* loss rose
  too); the learning rate of 5e-4 was too high. The best checkpoints were saved before the jump, and everything after it was wasted.
  Hence the recommended 2e-4 (with warm-up 2000), the gradient-norm logging and the skipping of non-finite steps.
* A train / validation gap (GNN: training loss 0.056, validation 0.105 at the best step) shows some over-fitting to the training
  races; hence the larger weight decay and dropout in the recommended recipe.

**3. Scale tests (`base` preset, GNN, 1,000 steps each, final evaluation).**

| | short (20 tokens) | medium (96) | long (192) | long, started from medium (5,000 steps) |
|---|---|---|---|---|
| training / validation windows | 310,185 / 34,127 | 34,549 / 3,582 | 3,054 / 328 | same as long |
| validation loss | 0.149 | 0.1435 | 0.151 | **0.1285** (falling slowly, no spike) |
| Z interpolation baseline: speed MAE (km/h) | 16.1 | 63.1 | 66.7 | 66.7 |
| Z interpolation baseline: position MAE (places) | 0.01 | 0.04 | 0.29 | 0.29 |
| Z model: position MAE (places) | 4.69 | 4.72 | 4.81 | 4.68 |
| T compound accuracy (majority class) | 0.52 (0.47) | 0.55 (0.52) | 0.55 (0.62) | 0.64 (0.62) |
| P gap MAE (s) | 21.2 | 22.7 | 16.1 | 16.7 |

* **No scale is clearly easier to learn from this evidence:** after 1,000 steps the validation losses are within 0.008 of each
  other (and the validation windows differ), and every run is still falling steeply. Short runs are 100x richer in data.
* **The zone task changes meaning with the scale.** The masked block is 3.5 s at `short`, about 35 s at `medium` and about 5 minutes
  at `long`, so linear interpolation stops being a meaningful baseline for speed above `short` (16 against 63-67 km/h) and Z
  turns into forecasting. Only the slow quantities (position, tyre age, compound) can still be copied across the block, and
  the model does not do that at any scale (position MAE 4.7 against 0.01-0.29): the open problem of the zone task.
* **Curriculum works and is stable:** starting `long` from the best `medium` weights improved steadily for 5,000 steps (validation
  loss 0.1525 to 0.1285) without any spike.
* The first log version printed no `*_mean` baselines; this is fixed, so the comparison with the mean baseline at the long scale
  is still outstanding (read it from the new logs).

**4. Mixed-scale training is implemented and tested, but has not been run on the corpus yet.** A smoke run on
one race trains all three scales together and writes the per-scale validation losses and best checkpoints. There are no
results to report; the open questions are whether one model on three scales beats the curriculum, how large the share of `long`
may be before it over-fits, and whether `--time-embed` helps.

**Open points and limitations**

* **The zone task (Z) is not learned**, in particular the slow per-car quantities. The 1-layer linear head has to read 22 cars x 42
  features out of one `hidden`-dimensional vector per frame. Options: a larger `hidden`, `--loss-norm feature` (untested at
  scale), a smaller `--zone-frac` as a curriculum, or a wider head. Until then Z should be read as a supporting task.
* **A full-length run with the recommended recipe is still outstanding**; so are the base-versus-small comparison and the contrastive
  objective at scale (`--p-contrast`, only checked on one race).
* **Not permutation-equivariant, no identity:** the vector is slot-ordered (alphabetical code) and no driver or team identity is an input.
* **The pit-return window is a masking task, not a pit-stop model.** It teaches the traffic behind a car; it does not model the
  pit stop itself, the lane time loss of a given circuit (18-24 s is a parameter) or what happens in the window afterwards.
* **The gap-to-leader error in seconds** of task B is dominated by lapped cars (hundreds of seconds); judge B by position and speed.
* **Temporal resolution:** the cache is 2 Hz; `medium` and `long` step 2 and 9 frames, so transients shorter than a token are
  invisible there. Time between tokens differs slightly per race; only the scale embedding tells the model which scale it is
  looking at, there is no elapsed-time embedding.
* **Contrastive learning** needs several races and years to mean anything; the circuit matching uses the curvature profile and is
  untested on real cross-year data.
* **Training script gaps:** no per-task loss weights, no multi-GPU; the graph encoder runs on frames that
  task Z then discards; `best.pt` has no optimiser state (continue from `ckpt.pt` with `--resume`, or start a new stage from `best.pt`).
* **Mixed scales share one head:** the zone task means different things per scale (3.5 s, ~35 s, ~5 min masked), the three scales
  have very different amounts of data, and one scale per step makes the gradient noisier than a single-scale run; the per-scale
  validation and `best_<scale>.pt` exist to see whether one scale pays for the others.
* **Position leak** (which rank is missing) is accepted, see [the leakage controls](#temporal-leakage-controls).

## Supervised fine-tuning

`src/f1strategy/finetune/` turns the pre-trained temporal BERT into a **pit-stop predictor**. Pre-training had no labels (it
reconstructs hidden parts of the race); here the sequences come with a **ground truth** that is read from what happens *after*
the end of the window, so this is ordinary supervised learning on top of the learned representation.

<p align="center">
  <img src="docs/images/fig6_finetune.png" alt="Fine-tuning: pre-trained backbone, new head, labels cut from the future of the window" width="900"><br>
  <em>Top: the backbone (graph encoder + temporal transformer) is the one from pre-training, its heads (reconstruction, contrastive)
  are deleted and one new head per car slot is added. Bottom: how a label is cut from a race (generated by
  <code>scripts/draw_finetune_figure.py</code>).</em>
</p>

```mermaid
flowchart LR
    PQ[("parquet_datasets<br/>pit_stops, stint, lap_number")] --> LB["finetune.labels<br/>ft_labels.npz per race"]
    NPY[("cache/YEAR_round_NN")] --> W["finetune.dataset<br/>windows end on a 10 s grid,<br/>1 lap or 10 laps"]
    LB --> W
    W --> SC["scrub<br/>no in_pit, no lap time"]
    SC --> BB["backbone from best.pt<br/>graph encoder + transformer"]
    BB --> P["pooling<br/>CLS + last token"]
    P --> H["NEW head per car slot"]
    H --> L["masked losses<br/>pit5 - laps - compound - no more"]
    LB --> L
    LB --> BL["baselines<br/>prior - rule - gbdt"]
    H --> EV["evaluate on 2026"]
    BL --> EV
```

### Final results (2026 test season)

> **This section holds the results to quote.** Everything under "Development record" further down is the working record (validation experiments, controls, intermediate test runs); where a later number supersedes an earlier one it is marked there.
> All numbers: the 16 races of the 2026 season that neither the pre-training nor any tuning has seen; every model is trained on 2019-2024 and its configuration was fixed on the 2025 season; decision thresholds are fitted on 2025;
> the baselines are fitted on 2019-2024. `gbdt` (gradient boosting on the same car state) is only a reference and never part of a model.

**The final systems** (all: frozen pre-trained backbone `runs/mixed_gnn/best.pt`, shared per-car head, weight `sqrt` on the pit logits, 3000 steps; the member runs differ in the seed only)

| system | windows | head | members |
|---|---|---|---|
| **A** | 1 lap | no embedding (`--ctx-dim 0 --no-slot-branch`) | 3 seeds, mean prediction |
| **B** | 10 laps | no embedding, horizons 5,1,3,10 | 3 seeds, mean prediction |
| **E** | 10 laps | the embedding as 16-dimensional context (`--ctx-dim 16 --no-slot-branch --head-dropout 0.3 --weight-decay 0.05`), horizons 5,1,3,10 | 3 seeds, mean prediction |
| **BE** | 10 laps | B and E together | the six runs, mean prediction |
| **AE** | 1 lap | A and three E-type 1-lap runs | six runs; validation only, not yet run on 2026 |

**Table 1: 10-lap windows** (1,297 windows, 23,406 (window, car) pairs; positives: 13.4 % pit within 5 laps, 58.5 % no further stop)

| | B | E | **BE** | `gbdt` | `rule` | `prior` |
|---|---|---|---|---|---|---|
| pit within 5 laps: AUC | 0.791 | 0.786 | **0.800** | 0.782 | 0.674 | 0.500 |
| pit5: average precision | 0.414 | 0.402 | **0.455** | 0.375 | 0.202 | 0.134 |
| pit5: F1 (everything-is-a-stop: 0.236) | 0.419 | 0.446 | **0.452** | 0.410 | 0.298 | 0.236 |
| pit5: precision / recall at that threshold | 0.450 / 0.392 | 0.406 / 0.495 | 0.457 / 0.447 | 0.308 / 0.612 | 0.213 / 0.496 | 0.134 / 1.00 |
| pit5: best-threshold F1 | 0.449 | 0.448 | **0.462** | 0.419 | 0.318 | 0.236 |
| no further stop: AUC | 0.859 | 0.852 | **0.861** | 0.854 | 0.824 | 0.500 |
| no further stop: F1 (always yes: 0.738) | **0.833** | 0.802 | 0.821 | 0.809 | 0.774 | 0.738 |
| next compound: accuracy (most frequent class: 0.387) | 0.561 | 0.589 | **0.611** | 0.582 | 0.524 | 0.387 |
| next compound: macro-F1 | 0.572 | 0.593 | **0.618** | 0.572 | 0.427 | 0.186 |
| laps to the next stop: mean error (laps) | **5.16** | 5.56 | 5.19 | 5.18 | 6.21 | 6.02 |
| laps to the next stop: share within +-2 laps | 0.311 | 0.277 | 0.297 | **0.323** | 0.251 | 0.226 |

**Table 2: 1-lap windows** (3,024 windows, 54,681 pairs; positives: 12.4 % pit within 5 laps, 51.5 % no further stop)

| | A | `gbdt` | `rule` | `prior` |
|---|---|---|---|---|
| pit within 5 laps: AUC | 0.767 | **0.775** | 0.687 | 0.500 |
| pit5: average precision | **0.368** | 0.328 | 0.197 | 0.124 |
| pit5: F1 (everything-is-a-stop: 0.221) | **0.397** | 0.393 | 0.286 | 0.221 |
| pit5: precision / recall at that threshold | 0.367 / 0.432 | 0.307 / 0.545 | 0.211 / 0.443 | 0.124 / 1.00 |
| no further stop: AUC | **0.887** | 0.882 | 0.842 | 0.500 |
| no further stop: F1 (always yes: 0.680) | **0.822** | 0.797 | 0.771 | 0.680 |
| next compound: accuracy (most frequent class: 0.450) | **0.598** | 0.585 | 0.582 | 0.450 |
| laps to the next stop: mean error (laps) | 5.95 | **5.83** | 6.45 | 6.73 |
| laps to the next stop: share within +-2 laps | 0.286 | **0.298** | 0.233 | 0.213 |

#### Finding 1: the pre-trained embedding carries information that the car's own state does not

Models that get the embedding as context make different errors from the tabular models, so their mean beats the tabular-only ensemble. Same-size controls on the validation season (24 races of 2025):

| validation 2025 | tabular only, 6 runs | tabular + embedding, 3 + 3 runs |
|---|---|---|
| 10-lap windows: pit5 AUC / AP / best-threshold F1 | 0.801 / 0.460 / 0.484 | **0.813 / 0.483 / 0.500** |
| 10-lap windows: laps error / compound accuracy / no-more AUC | 5.54 / 0.555 / 0.908 | **5.50 / 0.584 / 0.918** |
| 1-lap windows: pit5 AUC / AP / best-threshold F1 | 0.784 / 0.426 / 0.460 | **0.799 / 0.454 / 0.488** |
| 1-lap windows: laps error / compound accuracy / no-more AUC | 6.18 / 0.579 / 0.925 | **5.93 / 0.589 / 0.934** |

Race by race on the 2026 test season (10-lap windows; mean difference over the 16 races, 95 % bootstrap interval in brackets, "real" = the interval excludes 0):

| | E - B | BE - B | BE - (B + `gbdt`) |
|---|---|---|---|
| pit5 average precision | +0.039 [-0.005, +0.082] | **+0.045 [+0.020, +0.074]** | **+0.019 [+0.003, +0.037]** |
| pit5 AUC | +0.020 [-0.000, +0.041] | **+0.022 [+0.009, +0.035]** | +0.010 [-0.001, +0.023] |
| pit5 best-threshold F1 | **+0.042 [+0.004, +0.081]** | **+0.042 [+0.013, +0.075]** | +0.007 [-0.014, +0.028] |
| pit within 1 / 3 / 10 laps: average precision | +0.023 / +0.036 / +0.031 | **+0.029 / +0.040 / +0.046** (all real) | +0.009 / +0.016 / +0.010 |
| next compound: accuracy | +0.078 [-0.024, +0.192] | **+0.083 [+0.018, +0.160]** | (compound of B only: not a comparison) |

* The effect is **moderate but consistent**: on the validation season it appears on both window lengths and on every task; on the test season the mixture is better than the tabular ensemble on every pit horizon, in the AUC and in the compound.
* It is **not specific to long windows**: the validation gain of the 1-lap mixture is as large as that of the 10-lap one (AP +0.028 and +0.023). The test-season run of the 1-lap mixture (AE) has not been made.
* The embedding **alone** is directionally better than the tabular head (E - B), but only the best-threshold F1 is real; the gain is mainly a gain of the *combination*.
* **Part of the gain is model diversity**: in the last column a plain `gbdt` partner replaces the embedding models, and the embedding's own extra over it is +0.019 average precision (the other pit metrics not real). The ensemble gain over the tabular models is therefore roughly half diversity, half embedding.
* Whether the information in the embedding comes from the time axis of the window or from the field and track context seen by the graph encoder was not isolated.

#### Finding 2: the pipeline is useful, not perfect

* **No further stop** is predicted well: AUC 0.85-0.89 and F1 0.80-0.83 against 0.68-0.74 for "always yes".
* **The next compound** is right in 56-61 % of the stops (most frequent class: 39-45 %); the embedding models are better at it (E, BE: 0.59-0.61 against 0.56 for B on 10 laps), mainly by finding soft-tyre stops (recall of SOFT 0.60 for an E run, 0.41 for a B run; `scripts/confusion_matrix.py`).
* **A stop within the next 5 laps** is found with a precision and a recall of about 0.45 on 10-lap windows (0.37 / 0.43 on 1 lap): roughly every second alarm is real and every second stop is caught, against a precision of 0.13 for guessing.
* **The laps to the next stop are the weak point**: a mean error of 5-6 laps and only about 30 % of the estimates within +-2 laps.
* **With a longer prediction horizon the hits become more reliable in absolute terms**, because stops become more frequent; the ability to separate the cars does not change:

| BE, 10-lap windows, 2026 | pit within 1 lap | within 3 laps | within 5 laps | within 10 laps |
|---|---|---|---|---|
| positive share | 3.1 % | 8.5 % | 13.4 % | 23.8 % |
| AUC | 0.818 | 0.797 | 0.800 | 0.818 |
| average precision (factor over the positive share) | 0.282 (9.1x) | 0.361 (4.2x) | 0.455 (3.4x) | 0.636 (2.7x) |
| F1 (everything-is-a-stop) | 0.276 (0.060) | 0.368 (0.156) | 0.452 (0.236) | 0.593 (0.384) |
| precision / recall | 0.218 / 0.376 | 0.373 / 0.364 | 0.457 / 0.447 | 0.569 / 0.620 |

  Within 10 laps about 57 % of the alarms are real and about 62 % of the stops are caught; the AUC is the same at every horizon, and the factor over chance is largest for the shortest horizon.

#### Finding 3: the final systems clearly beat the trivial and the rule-based baselines and are level with a tuned gradient-boosting model

Race by race on the 2026 season (BE, 10-lap windows; mean over the 16 races, 95 % interval):

| BE minus | `rule` | `prior` |
|---|---|---|
| pit5 average precision | **+0.243 [+0.152, +0.331]**, 13/16 | **+0.351 [+0.266, +0.436]**, 16/16 |
| pit5 AUC / best-threshold F1 | **+0.109 / +0.140** | **+0.323 / +0.277** |
| pit within 1 / 3 / 10 laps: average precision | **+0.222 / +0.222 / +0.291** | **+0.259 / +0.306 / +0.406** |
| laps to the next stop: error (laps) | **-0.96 [-1.84, -0.03]** | **-1.01 [-1.50, -0.48]** |
| next compound: accuracy | **+0.137 [+0.007, +0.277]** | **+0.263 [+0.092, +0.441]** |
| no further stop: AUC / F1 | +0.011 / +0.042 (not real) | **+0.400 / +0.103** |

Against `gbdt` the single systems (A, B) are equal within the noise of 16 races, with small leads in some metrics and small losses in others (Tables 1 and 2). The mixture BE is ahead of it in the pit5 average precision
race by race (**+0.051 [+0.017, +0.092], 11/16 races**), the one difference to `gbdt` that is real. In the high-precision corner the 1-lap system A catches 27 % of the stops at a precision of at least 0.5, `gbdt` 8 % (matched samples, validation-fitted ranking). `gbdt` is better in the laps error.

#### Finding 4: a longer window helps, but much less than the raw numbers suggest

The 10-lap and 1-lap numbers are scored on different samples: a 10-lap window ends only after about lap 10, so its samples come from the later, more stable part of the race. Scoring the 1-lap system A only where 10-lap windows exist
(46,507 pairs, `evaluate --match-from`) gives the like-for-like comparison:

| 2026 test | A, 1 lap, matched | `gbdt` 1 lap, matched | B, 10 laps | `gbdt` 10 laps | B - A | `gbdt` change | head minus `gbdt` change |
|---|---|---|---|---|---|---|---|
| pit5 AUC | 0.784 | 0.788 | 0.791 | 0.782 | +0.007 | -0.006 | **+0.013** |
| pit5 average precision | 0.395 | 0.356 | 0.414 | 0.375 | +0.019 | +0.019 | 0 |
| pit5 best-threshold F1 | 0.422 | 0.418 | 0.449 | 0.419 | +0.027 | +0.001 | **+0.026** |
| laps: mean error | 5.27 | 5.08 | 5.16 | 5.18 | -0.11 | +0.10 | **-0.21** |
| compound accuracy | 0.562 | 0.567 | 0.561 | 0.582 | -0.001 | +0.015 | -0.016 |
| no further stop: AUC | 0.860 | 0.858 | 0.859 | 0.854 | -0.001 | -0.004 | +0.003 |

Over all samples the 10-lap system seems far better (AUC +0.024, average precision +0.046, laps error -0.78); on the same part of the race the gain shrinks to AUC +0.007, AP +0.019, best-threshold F1 +0.027 and laps error -0.11, and `gbdt`, which sees only the last frame of the window, gains as much in the AP.
What remains for the longer window is a small gain in ranking (AUC +0.013, best-threshold F1 +0.026 and laps error -0.21 relative to the change of `gbdt`), none in the compound and the no-more-stop tasks. The comparison is one seed set per scale and has no race-by-race interval.

#### Where the pipeline is weak

* **Laps to the next stop**: 5-6 laps of error; `gbdt` is as good or better. **Soft-tyre stops** are found in 30-42 % of the cases by the tabular heads (precision 0.78-0.81), the soft/medium confusion is the main compound error; the 19 intermediate stops of 2026 (1-lap windows) were not found by the run inspected.
  `scripts/confusion_matrix.py report.json --methods ens_BE,gbdt --png compound_cm.png` draws the compound confusion matrices from any `evaluate` report.
* **Different seasons differ**: the share of cars without a further stop rose from 41-48 % (2025) to 52-59 % (2026) and soft tyres from 20-23 % to 30-36 % of the stops; the no-further-stop AUC fell by about 0.10 for the rule of thumb and by about 0.04 for the learned heads and for `gbdt`.

#### How to reproduce the final numbers

```bash
# 1) the member runs (frozen backbone; seeds 0-2)
C="--cache cache --init runs/mixed_gnn/best.pt --mode frozen --head car --pit-pos-weight sqrt --steps 3000 --amp"
for s in 0 1 2; do
  python -m f1strategy.finetune.train $C --scale medium --seed $s --ctx-dim 0 --no-slot-branch --eval-every 100 --out runs/final_tab_wsqrt_s$s                                  # A
  python -m f1strategy.finetune.train $C --scale long --seed $s --ctx-dim 0 --no-slot-branch --horizons 5,1,3,10 --eval-every 100 --out runs/long_B_s$s                      # B
  python -m f1strategy.finetune.train $C --scale long --seed $s --ctx-dim 16 --no-slot-branch --head-dropout 0.3 --weight-decay 0.05 --horizons 5,1,3,10 --eval-every 50 --out runs/long_E_s$s   # E
  python -m f1strategy.finetune.train $C --scale medium --seed $s --ctx-dim 16 --no-slot-branch --head-dropout 0.3 --weight-decay 0.05 --eval-every 50 --out runs/med_E_s$s            # 1-lap E (for AE)
done
# 2) the test season: tables, thresholds fitted on 2025, race-by-race comparisons (1 lap: add --match-from runs/long_B_s0/best.pt for the matched samples)
OMP_NUM_THREADS=4 python -m f1strategy.finetune.evaluate --cache cache --years 2026 --val-years 2025 --train-years 2019-2024 \
  --run runs/long_B_s0/best.pt,runs/long_B_s1/best.pt,runs/long_B_s2/best.pt,runs/long_E_s0/best.pt,runs/long_E_s1/best.pt,runs/long_E_s2/best.pt \
  --groups "B=0,1,2;E=3,4,5;BE=0,1,2,3,4,5;Bgbdt=0,1,2,gbdt,gbdt,gbdt" --report runs/eval/test2026_groups_long.json
python scripts/compare_by_race.py runs/eval/test2026_groups_long.json ens_BE ens_B        # also: ens_E ens_B, ens_BE ens_Bgbdt, ens_BE gbdt, ens_BE rule, ens_BE prior
python scripts/confusion_matrix.py runs/eval/test2026_groups_long.json --methods ens_B,ens_E,ens_BE,gbdt --png compound_cm.png
```

**Caveats of the final results.** Sixteen races are few: no single configuration (A, B) differs from `gbdt` beyond the race-to-race noise, and of about a dozen metrics per comparison only the pre-fixed primary one (pit5 average precision) is read as a result.
The 2026 season was looked at several times (the first tests with other configurations, the controls); the hypotheses behind the final systems come from the validation season and the controls were run on it first. The pooled average precision also ranks cars across races and
overstates the models compared with the per-race values. The 10-lap system A-to-B comparison of Finding 4 has no interval. Details, controls and the superseded intermediate runs: see the development record below.

### The tasks and how the labels are cut

A sample is one window of T graphs (`medium` = 1 lap, 96 tokens; `long` = 10 laps, 192 tokens) and, for **every car slot**, the
answers to three questions about the **next tyre-change stop that begins after the last frame of the window**:

| Task | Target | Output | Loss | Metrics |
|---|---|---|---|---|
| `pit` | does the car pit within the next H laps (default H = 5; several horizons allowed)? | one logit per horizon | masked BCE | ROC-AUC, average precision, F1 / precision / recall (threshold 0.5), best-threshold F1 (upper bound), Brier, positive rate |
| `laps` | after how many laps is the stop? | `log1p(laps)` | Huber on the log scale | MAE, median AE, share within +-1 / +-2 laps |
| `cmp` | which compound does the car receive (soft, medium, hard, intermediate, wet)? | 5 logits | masked cross-entropy | accuracy, macro-F1, per-class precision / recall / F1, confusion matrix, majority accuracy |
| `nomore` | does the car make no further stop at all? | one logit | masked BCE (weight 0.5) | ROC-AUC, F1 / precision / recall, positive rate |

* **Laps are counted the way a strategist counts them.** A car that has completed `c = lap_number - 1` laps and stops at the end
  of lap `L` has `L - c` laps to go: a sequence ending at the end of lap 10 with the stop in lap 22 has label **12**; the same car
  seen from the end of lap 17 has label **5**; the stop is "within 5 laps" iff the label is <= 5. The label is the car's *own* lap counter
  (lapped cars count their own laps).
* **A tyre-change stop** is a pit-lane entry (`pit_stops` increases) that is followed by a new stint (`stint` increases) before the next
  entry. Drive-through and stop-go penalties therefore do not count, and the compound label is the compound of the new stint.
  Red-flag stops count if the tyres were changed.
* **Which (window, car) pairs are used (`valid`).** The car exists in the last frame and is not in the pit lane, has not finished or
  retired, and a retiring car without a next stop is dropped (its "no more stops" would come from the retirement, not from strategy).
  `laps` and `cmp` exist only where a next stop exists (conditional metrics); `pit` and `nomore` are defined for every valid pair
  (no further stop means "does not pit within 5 laps").
* **Where windows end.** Window ends lie on a 10 s grid (every 20th cache frame), 30 s apart for `medium` and 60 s for `long`
  (`--hop-s`), so one race gives about 150 1-lap windows and about 70 10-lap windows; each window carries up to 22 labelled cars.
  Neighbouring windows overlap heavily, which is why the splits below are by season, never random.
* **Where the labels come from.** `python -m f1strategy.finetune.labels` reads the Parquet datasets (the raw, un-normalised
  `pit_stops`, `stint`, `lap_number`, compound one-hots), aligns them to the cache frames by session time and writes
  `cache/<race>/ft_labels.npz` (labels at every cache frame, plus a table of raw strategy features every 10 s for the baselines).
  On the 2019 Australian GP it finds Hamilton's single stop (in-lap 15, medium after soft) and labels every frame before it
  with the laps to go (15 at the start, 1 in lap 15).

### Class balance, metrics and thresholds

The binary tasks are imbalanced: only 12-14 % of the (window, car) pairs pit within 5 laps, so "never pits" is 86-88 % accurate and the ROC-AUC can look comfortable while
the actual decisions are poor. The report therefore shows, for every binary task, the positive rate next to AUC, average precision (AP, the area under the precision-recall curve),
and F1 / precision / recall. A random or constant predictor has an AP equal to the positive rate and, if it calls everything positive, an F1 of `2p / (1 + p)`: **0.221** (pit5, 2026, 1-lap
windows) and **0.236** (10-lap windows); these are the reference values for the F1 columns. The compound task is imbalanced as well (see below), so its accuracy is read against the majority class and
next to the macro-F1, which averages over the classes that occur in the truth (a class with 19 samples counts as much as one with 12,000).

**F1 depends on the decision threshold.** `evaluate` reports F1, precision and recall at the threshold 0.5. For a rare class that threshold is a poor choice: a model whose scores rank the cars well but whose
probabilities rarely exceed 0.5 gets a tiny recall and an F1 near zero (the 10-lap model below: precision 0.91, recall 0.03) without being worse at ranking. F1 numbers of different methods are comparable only at thresholds
chosen the same way: fit the threshold on the validation season (the F1-maximising one) and apply it unchanged to the test season, or compare AP and the best-threshold F1 (`f1_best`, an upper bound that uses the
evaluated set itself). `evaluate` fits the threshold of every method (model and baselines alike) on the validation season (`--val-years`, default 2025) and applies it unchanged to the test season; the `F1 / P / R` columns of its table are at those thresholds, `F1best` is the upper bound. The first 2026 table below (3 seeds) uses the threshold 0.5; the second one fits the thresholds on 2025. The report also has a block per pit horizon with what the ranking can deliver independent of any threshold (the best precision at 30 / 50 / 70 % recall, the best recall at 40 / 50 % precision), and `--ensemble` adds the mean prediction of the given runs (e.g. the seeds) as one more row.

**Label distribution** (ground truth of the evaluated (window, car) pairs; `evaluate` prints it for every run). The 2025 row is derived from the base rates and counts of the validation report.

| set | windows | pairs | pit5 positive | pit5 negative | pit5 rate | no-more positive | no-more negative | no-more rate |
|---|---|---|---|---|---|---|---|---|
| 2025 validation, 1 lap | 4,292 | 78,070 | 10,923 | 67,147 | 14.0 % | 32,123 | 45,947 | 41.1 % |
| 2026 test, 1 lap | 3,024 | 54,681 | 6,778 | 47,903 | 12.4 % | 28,185 | 26,496 | 51.5 % |
| 2026 test, 10 laps | 1,297 | 23,406 | 3,138 | 20,268 | 13.4 % | 13,700 | 9,706 | 58.5 % |

| set | pairs with a next stop (laps task) | stops with a known compound | SOFT | MEDIUM | HARD | INTERMEDIATE | WET |
|---|---|---|---|---|---|---|---|
| 2025 validation, 1 lap | 45,947 | 45,682 | 9,256 (20.3 %) | 17,263 (37.8 %) | 17,554 (38.4 %) | 1,609 (3.5 %) | 0 |
| 2026 test, 1 lap | 26,496 | 26,368 | 7,979 (30.3 %) | 6,511 (24.7 %) | 11,859 (45.0 %) | 19 (0.1 %) | 0 |
| 2026 test, 10 laps | 9,706 | 9,654 | 3,440 (35.6 %) | 2,476 (25.7 %) | 3,738 (38.7 %) | 0 | 0 |

* The training seasons' distribution is not tabulated here (run `evaluate --years 2019-2024`, or the label-distribution code on them).
* **The 2026 labels differ from 2025:** fewer pit5 positives (12.4 % against 14.0 %) and many more cars without a further stop (51.5 % against 41.1 %), which fits a season with more one-stop races
  (a hypothesis, not checked). A baseline that learned the old balance (`prior`, `rule`) is penalised by this shift.
* **Compound:** no wet tyres at all in the 2026 test races and 19 intermediate samples on 1-lap windows (none on 10-lap windows), so the macro-F1 of the 1-lap and the 10-lap scale average over different class sets and are not comparable.

**Class weights in the training loss.** (Measured with `--pit-pos-weight auto`: on the 2025 validation season recall at 0.5 rose to 0.52 and the F1 to 0.46 at an unchanged AUC; on the 2026 test, F1@.5 rose from 0.267 to 0.376 (1 lap) and from 0.064 to 0.431 (10 laps), but at validation-fitted thresholds the F1 did not improve, see [the 2026 table with fitted thresholds](#test-season-2026-with-validation-fitted-thresholds-and-class-weights-seed-0).) The loss can weigh the rare classes up (`--pit-pos-weight`, `--cmp-weights`; [`finetune/weights.py`](src/f1strategy/finetune/weights.py)): the positive class of the pit logits gets the weight `((1 - p) / p) ** k`
with `p` the training positive rate (`sqrt`: k = 0.5, about 2.5 for p = 14 %; `auto`: k = 1, about 6; or any number); `--cmp-weights balanced|sqrt` does the same for the compound classes by inverse frequency.
What this does and does not do: it pushes the probabilities up, so recall at the threshold 0.5 rises and precision falls; the Brier score gets worse (the probabilities are no longer calibrated); the ranking quality (AUC, AP) changes little,
because a weight acts, to first order, like a shift of the decision threshold. Weights are therefore a way to make 0.5 a sensible threshold, not a way to find more stops than the model can already rank; compare weighted and unweighted
runs on AP and on F1 at a threshold fitted on the validation season, and use `--select ap` or `--select f1_best` so that `best.pt` is not chosen on the AUC alone. The weights used are written to `args.json`.

### Leak control of the input (`finetune/scrub.py`)

A window may contain an **earlier** stop, and a stop leaves obvious fingerprints: the in/out laps are 20+ s slower, the car is in the
pit lane, off the racing line, at the limiter. A model that reads these learns "a stop is in this window" instead of reading tyres,
traffic and race state. The fingerprint features are therefore overwritten in **all frames of all cars** before the encoder sees
the window (`--scrub`):

| Level | Removed | Remark |
|---|---|---|
| `none` | nothing | ablation: how much do the fingerprints help? |
| `basic` (default) | `in_pit`, `last_lap_time_s` | the lap time of the in/out lap and the pit-lane flag. `pace_last3_s` stays: by definition it excludes in/out laps and laps under SC / VSC / red |
| `strict` | `basic` + `lateral_offset_m`, `heading_rel_track_sin/cos`, `on_track`, `stint`, `pit_stops` | also the pit-lane geometry and the stop counters; tyre age and compound stay, they *are* the strategy state |

Removed columns are set to a constant (`--scrub-fill zero`, safe for every encoder) or to NaN (`nan`, the cache's own "missing"). **What no
scrub can remove:** a stop still shows in `position` and the gaps (the car loses about 20 s) and in a reset `tyre_age`. That is real
information, a strategist sees it too; the tabular baselines see the same state at the end of the window. Report results for `basic`
and, as an ablation, for `none` and `strict`.

### Freeze modes: how much of the pre-trained model may change?

`--mode` decides what is trained. The pre-training heads (the 1-layer reconstruction head and the contrastive projection head) are always deleted; the new
head reads a pooled embedding (`--pool cls_last`: the `[CLS]` vector and the last usable time step, i.e. the end of the sequence).

| `--mode` | Trained | Use |
|---|---|---|
| `frozen` | the new head only; the backbone (also dropout) is fixed, so the embedding is exactly the pre-trained one | first experiment: does the existing representation already contain the answer? The pooled features are computed **once**, so the head trains in seconds and `--head linear` / `--head mlp` can be compared cheaply |
| `partial` | head + the last `--unfreeze-last` transformer layers (+ final norm); graph encoder frozen | middle way, cheap, keeps the per-frame graph vectors |
| `full` | everything; backbone at `--lr-backbone` (default 2e-5, small), head at `--lr-head` (1e-3) | the embedding may shift a little while the knowledge about race patterns is kept; `--head-warmup-steps N` trains the head alone for N steps first (linear probe, then fine-tune) |
| `scratch` | everything, random weights, same architecture | control: what is pre-training worth? Use a larger `--lr-backbone` (e.g. 2e-4) |

The `linear` and `mlp` heads have one output block per car slot, like the pre-training head, so slot *k* is read from the part of the embedding that describes slot *k*.
They turned out to be the weak point (see [the results](#experiments-and-results-validation-2025)), hence a third head:

* **`--head car`** is one MLP **shared by all slots**. Its input per car is the car's own state at the end of the window (last usable frame, change since the first
  usable frame, visibility mask; already scrubbed), the global race features and a projection of the pooled embedding (`--ctx-dim`, default 64); the per-slot linear read-out of
  the embedding is added to the logits (`--no-slot-branch` drops it). The backbone and its pre-trained knowledge are untouched; shared weights mean that "tyre age 25 on
  mediums" is learned once instead of once per slot. `--ctx-dim 0 --no-slot-branch` removes the embedding completely: a **tabular control** that shows what the sequence
  embedding adds on top of the car's end-of-window state. In the experiments this control was the best configuration.

### Baselines

All baselines are scored by the same `metrics.summarize` on the identical (window, car) pairs; none sees the sequence, only the strategy state of the car
at the **end** of the window (that is what a strategist glances at), so any gain of the model must come from the sequence and the field around the car.

| Baseline | What it does |
|---|---|
| `prior` | base rate, median laps, most frequent compound of the training seasons; no input |
| `rule` | the rule of thumb: median stint length of the current compound (training seasons) minus the tyre age is the laps to go; next compound from a (current compound, stops so far) transition table |
| `gbdt` | gradient-boosted trees (scikit-learn `HistGradientBoosting`, `pip install scikit-learn`) on the raw strategy features of the car and the race: tyre age, compound, stint, stops, position, gaps, pace, laps remaining, flags, weather, track length. The one to beat |
| model, per-slot `linear` / `mlp` heads, `frozen` / `partial` / `full` | what the pre-trained embedding alone can read out, and what moving the backbone adds |
| model, `car` head with and without embedding | whether the embedding adds anything to the car's own end-of-window state |
| model, `--mode scratch`, `--scrub none` | controls: what pre-training is worth, how much the stop fingerprints help (available, not run so far) |

### Seasons

Training 2019-2024, validation 2025 (model selection; the pre-training saw these races without labels, so it is not a clean test), **test 2026** (`--train-years`, `--val-years`, `evaluate --years`). The test season was not in the pre-training corpus (2019-2025), so it is untouched by
both stages. `train.py` never reads the test seasons. 2026 is a new regulation season (new cars, 22 cars on the grid, new tyre allocations),
so a drop against 2025 is expected and is itself a result. The 2026 races have to be scraped and cached like the others
(`scripts/scrape_data.sh 2026`, then `pretrain.cache`, then `finetune.labels`; `scrape.sh` covers 2019-2025 only).

### Running it

The recipe that came out of the experiments below (frozen backbone, shared per-car head, no embedding; 1-lap windows as the main scale, 10-lap windows as a second scale; three seeds):

```bash
# 0) labels next to every cache, reads parquet_datasets/ and cache/ (add --only 2026 once the 2026 races are cached)
python -m f1strategy.finetune.labels --parquet parquet_datasets --cache cache

# 1) main configuration, 1-lap windows: ~80 s per seed, the pooled features are computed once (~30 s)
for s in 0 1 2; do
python -m f1strategy.finetune.train --cache cache --init runs/mixed_gnn/best.pt --out runs/final_tab_s$s \
    --scale medium --mode frozen --head car --ctx-dim 0 --no-slot-branch --steps 3000 --eval-every 100 --seed $s --amp
done

# 2) 10-lap windows (a separate scale: see the results for how to read it)
for s in 0 1 2; do
python -m f1strategy.finetune.train --cache cache --init runs/mixed_gnn/best.pt --out runs/final_long_tab_s$s \
    --scale long --mode frozen --head car --ctx-dim 0 --no-slot-branch --steps 600 --eval-every 50 --seed $s --amp
done

# 3) with the pre-trained embedding as context (regularised); optional, this is the pre-training's contribution
for s in 0 1 2; do
python -m f1strategy.finetune.train --cache cache --init runs/mixed_gnn/best.pt --out runs/final_long_emb_s$s \
    --scale long --mode frozen --head car --ctx-dim 16 --no-slot-branch --head-dropout 0.3 --weight-decay 0.05 \
    --steps 300 --eval-every 25 --seed $s --amp
done

# 4) the model next to prior / rule / gbdt, overall and per race. gbdt uses every core: limit it.
for s in 0 1 2; do
OMP_NUM_THREADS=4 python -m f1strategy.finetune.evaluate --cache cache --run runs/final_tab_s$s/best.pt \
    --years 2025 --train-years 2019-2024 --report val2025_tab_s$s.json        # validation season
done
# test season, once, after the configuration is fixed:
#   ... evaluate --run runs/final_tab_s$s/best.pt --years 2026 --train-years 2019-2024 --report test2026_tab_s$s.json

# 5) class weights on the best unweighted configurations: train the weighted variants (same steps, same checkpoint selection) ...
for w in sqrt auto; do
python -m f1strategy.finetune.train --cache cache --init runs/mixed_gnn/best.pt --out runs/final_tab_w${w}_s0 \
    --scale medium --mode frozen --head car --ctx-dim 0 --no-slot-branch --steps 3000 --eval-every 100 --seed 0 --pit-pos-weight $w --amp
python -m f1strategy.finetune.train --cache cache --init runs/mixed_gnn/best.pt --out runs/final_long_tab_w${w}_s0 \
    --scale long --mode frozen --head car --ctx-dim 0 --no-slot-branch --steps 600 --eval-every 50 --seed 0 --pit-pos-weight $w --amp
done
# ... choose the weight on the validation season (several runs in one table; --val-years "" = threshold 0.5, where the weight matters)
OMP_NUM_THREADS=4 python -m f1strategy.finetune.evaluate --cache cache --baselines prior --years 2025 --val-years "" \
    --run runs/final_tab_s0/best.pt,runs/final_tab_wsqrt_s0/best.pt,runs/final_tab_wauto_s0/best.pt
# ... and compare unweighted and best-weighted on the test season, thresholds fitted on 2025
OMP_NUM_THREADS=4 python -m f1strategy.finetune.evaluate --cache cache --years 2026 --val-years 2025 \
    --run runs/final_tab_s0/best.pt,runs/final_tab_w<best>_s0/best.pt --report runs/eval/test2026_weights_medium.json
python -m pytest tests/finetune
```

The other configurations of the experiments (per-slot heads, `partial` / `full`) are the same command with `--head linear|mlp`, `--mode partial|full` (see the options below; for `full`
use `--lr-backbone 1e-5 --head-warmup-steps 300`). `--mode scratch` (random weights) and `--scrub none` / `strict` exist as controls but have not been run.
Always pass the same `--train-years` to `evaluate` as to `train`: the baselines are fitted on those seasons.

Further options of `evaluate`: several runs in one table (`--run a.pt,b.pt,...`), `--ensemble` (mean of all runs as one more row), `--groups "B=0,1,2;E=3,4,5;Bgbdt=0,1,2,gbdt,gbdt,gbdt"` (named mean predictions of subsets of the runs; a baseline name is allowed as a member; rows `ens_<name>`, compared race by race with `python scripts/compare_by_race.py report.json ens_E ens_B`), `--match-from other_scale/best.pt` (score only the windows that end where the other scale's windows can end), `--val-years` (season of the thresholds), `--report`.

| Option (`finetune.train`) | Default | Meaning |
|---|---|---|
| `--init` | required | pre-trained `best.pt` (a mixed checkpoint works at `--scale medium` and `long`); also the architecture source for `scratch` |
| `--scale` | `medium` | `medium` (1 lap) / `long` (10 laps) |
| `--mode`, `--unfreeze-last` | `frozen`, 2 | see [freeze modes](#freeze-modes-how-much-of-the-pre-trained-model-may-change) |
| `--tasks`, `--horizons`, `--loss-weights` | all four, `5`, `nomore=0.5` | which losses are trained; laps for the "within H laps" question (`3,5,10` trains three logits); loss weights |
| `--pit-pos-weight`, `--cmp-weights`, `--select` | `1`, `none`, `auc` | positive-class weight of the pit logits (`1` / `sqrt` / `auto` / number), compound class weights (`none` / `sqrt` / `balanced`), pit metric that selects `best.pt` (`auc` / `ap` / `f1_best`) |
| `--head`, `--head-hidden`, `--head-layers`, `--head-dropout`, `--pool` | `linear`, 512, 1, 0.1, `cls_last` | head shape (`linear` = one layer, `mlp` = hidden layers, `car` = shared per-car MLP) and pooling (`cls`, `last`, `mean`, `cls_last`, `cls_last_mean`) |
| `--ctx-dim`, `--no-slot-branch` | 64, off | `car` head only: width of the embedding context (0 = no embedding, tabular control); drop the per-slot read-out |
| `--scrub`, `--scrub-fill` | `basic`, `zero` | leak control of the input, see above |
| `--train-years`, `--val-years`, `--hop-s` | `2019-2024`, `2025`, 30 s / 60 s | season split and spacing of the window ends |
| `--steps`, `--batch-size`, `--eval-every` | 3000, 32 / 16, 250 | optimiser steps (frozen mode: head steps on precomputed features), samples per step, validation interval |
| `--lr-head`, `--lr-backbone`, `--head-warmup-steps`, `--warmup`, `--weight-decay`, `--grad-clip` | 1e-3, 2e-5, 0, 100, 0.01, 1.0 | AdamW with two learning rates (the backbone group is empty in `frozen`), linear warm-up, cosine decay |
| `--amp`, `--device`, `--workers`, `--seed` | off, auto, 4, 0 | as in pre-training |

`best.pt` of a run holds backbone + head weights and everything `evaluate.py` needs (head config, scale, scrub columns); the checkpoint with the best validation
score (ROC-AUC of the first horizon, else laps MAE, else compound accuracy) is kept. `log.jsonl` has the losses and every validation metric.

### Development record: validation experiments, controls and intermediate runs

> The sections from here to "Status and limitations" are the working record in the order the work was done: validation experiments, the choice of the class weight and of the training length, the embedding controls and the first test runs on 2026.
> They explain how the final systems were chosen and carry the details behind the [Final results](#final-results-2026-test-season). Where a later number supersedes an earlier one the section says so; the numbers to quote are the final results.

### Experiments and results (validation 2025)

Everything below is **validation**: trained on 2019-2024 (125 races), checkpoint chosen and scored on 2025 (24 races). The pre-training had seen the 2025 races (without labels), and the
checkpoint of every run was selected on the same 2025 windows, so model numbers are, if anything, slightly optimistic; the baselines are fitted on 2019-2024 only. The 2026 test has not been run yet.
Seeds change the initialisation and the shuffling of the head only (the backbone is frozen). Metrics: see [the tasks](#the-tasks-and-how-the-labels-are-cut).

**1-lap windows (`medium`): 4,292 windows, 78,070 (window, car) pairs.** Three seeds are reported as the mean.

| | pit5 AUC | pit5 AP | laps MAE | compound acc | no-more AUC |
|---|---|---|---|---|---|
| `prior` | 0.500 | 0.180 | 7.83 | 0.384 | 0.500 |
| `rule` (median stint - tyre age) | 0.684 | 0.237 | 7.19 | 0.558 | **0.940** |
| `gbdt` (tabular, end-of-window state) | **0.792** | 0.414 | 6.49 | 0.537 | 0.927 |
| per-slot `linear` head on the embedding, frozen (validation log) | 0.638 | - | 8.71 | 0.442 | 0.838 |
| per-slot `mlp` head (2 layers), frozen | 0.642 | 0.237 | 7.35 | 0.440 | 0.853 |
| per-slot `mlp` head, `partial` (last 2 layers) | 0.637 | 0.234 | 7.79 | 0.449 | 0.863 |
| per-slot `mlp` head, `full` | 0.626 | 0.225 | 8.05 | 0.467 | 0.866 |
| `car` head with embedding (context 64 + per-slot branch), frozen | 0.777 | 0.414 | 6.69 | 0.543 | 0.906 |
| `car` head, regularised embedding (context 16, dropout 0.3, validation log) | 0.780 | - | 6.20 | 0.525 | 0.916 |
| **`car` head, no embedding**, 3 seeds, 3000 steps | 0.782 | **0.426** | **6.21** | **0.576** | 0.922 |

The three seeds of the last row: pit5 AUC 0.784 / 0.782 / 0.779, AP 0.429 / 0.426 / 0.422, laps MAE 6.213 / 6.211 / 6.219, compound accuracy 0.574 / 0.576 / 0.577. The same head
trained for 2,000 steps instead of 3,000 gave 0.779 / 0.422 / 6.19 / **0.590** / 0.929: the compound accuracy falls with longer training while the pit5 AUC (which selects `best.pt`) still creeps up.

**10-lap windows (`long`): 1,838 windows, 33,246 pairs.** A 10-lap window can only end after about lap 10, so these are different (later, easier) samples with a different base rate:
the numbers of the two scales must not be compared with each other, only with the `gbdt` of the same scale.

| | pit5 AUC | pit5 AP | laps MAE | compound acc | no-more AUC |
|---|---|---|---|---|---|
| `prior` | 0.500 | 0.150 | 7.22 | 0.359 | 0.500 |
| `rule` | 0.700 | 0.242 | 6.76 | 0.508 | **0.928** |
| `gbdt` | **0.794** | 0.414 | 5.79 | 0.513 | 0.914 |
| `car` head, **no embedding**, 3 seeds, 600 steps | 0.786 | 0.425 | **5.62** | 0.577 | 0.912 |
| `car` head, regularised embedding (context 16), 3 seeds, 300 steps | 0.779 | 0.420 | 5.65 | **0.591** | 0.895 |
| `car` head, embedding context 64 + per-slot branch, 1 seed, 600 steps (peak at step 200: 0.790, then over-fits) | 0.790 | **0.437** | 6.26 | 0.550 | 0.889 |

Three seeds, no embedding: pit5 AUC 0.785 / 0.787 / 0.785, laps MAE 5.615 / 5.600 / 5.648, compound 0.578 / 0.576 / 0.576. With the regularised embedding: pit5 AUC 0.783 / 0.777 / 0.777,
laps MAE 5.723 / 5.687 / 5.531, compound 0.592 / 0.583 / 0.598.

**What the experiments say**

1. **A per-slot read-out of the pooled embedding is not enough.** The `linear` and `mlp` heads, in every freeze mode, stay below the rule of thumb (pit5 AUC 0.63-0.64 against 0.68). The pre-training log
   pointed the same way: its tyre-set task only reached about 5 laps of tyre-age error (8.9 for the mean), so the embedding carries the tyre state coarsely. It is not a label problem: the slot order of
   cache and labels was checked (identical driver codes, per-slot tyre-age correlation 1.0 on three races).
2. **Unfreezing the backbone does not help.** `partial` and `full` are worse than `frozen` (0.637 and 0.626 against 0.642): the training loss keeps falling while the validation score stays flat or
   drops, 24,000 strongly correlated windows from 125 races are too few to move 16 M parameters.
3. **What works is the car's own state, read by a head shared across slots.** The `car` head with the embedding removed reaches the gradient-boosting level (pit5 AUC 0.782 against 0.792, a
   0.01 gap that is larger than the seed spread of about 0.003) and beats `gbdt` on average precision (+0.012), laps MAE (6.21 against 6.49) and compound accuracy (0.576 against 0.537).
   It adds only the change of the car's features over the window (e.g. tyre age, position, pace between the first and the last frame) to what `gbdt` sees.
4. **On 1-lap windows the pre-trained embedding adds nothing, and hurts when used freely.** With the embedding the validation score peaks after about 300 steps while the training loss keeps
   falling (probably over-fitting to race-specific information in the embedding; not verified); a smaller, regularised context removes most of the damage but does not beat the control.
5. **The 10-lap scale does not change that picture.** Against the `gbdt` of the same scale the deficit in pit5 AUC is the same as on one lap (-0.008 against -0.010), the gain in laps MAE is smaller
   (-0.17 against -0.28), the gain in compound accuracy larger (+0.064 against +0.039). The longer context is therefore not clearly exploited by this head. The regularised embedding gives the
   **only consistent gain from pre-training that we found**: compound accuracy 0.591 against 0.577 on 10-lap windows (all three embedding seeds above all three control seeds), at the price of
   pit5 AUC (-0.007) and no-more AUC (-0.017). The two configurations also differ in steps and regularisation, so this is suggestive, not proven.
6. **"No more stops" is best answered by the rule.** Predicting a stop beyond the chequered flag from `median stint - tyre age` and the laps remaining gives AUC 0.940 / 0.928, above every learned model (0.92 / 0.91).
7. **Races differ a lot.** The per-race table of `evaluate` (`--report`) showed for the weak `mlp` model a pit5 AUC between 0.33 (2025 round 10, where the rule reaches 0.71) and 0.85; with 24 validation races, compare
   methods race by race, not only on the pooled number.
8. **Practical.** The pooled features of 24,000 windows take about 30 s, one head trains in about a minute (frozen mode); a full backbone fine-tuning takes 4-5 minutes for 2,000 steps. `best.pt` is chosen on the pit5 AUC only, so the other
   tasks are those of that step (read them from `log.jsonl`, or train one task per run with `--tasks`). `gbdt` uses every CPU core (`OMP_NUM_THREADS=4`).

**Not run (yet):** the 2026 test of the mixed 1-lap system AE, a seed set and a race-by-race interval for the matched 1-lap / 10-lap comparison, `Bgbdt` against `gbdt` alone, a weight search for the mixture of B, E and `gbdt`, the mixed A and E ensemble on 1-lap windows, `--cmp-weights`, a separate `--tasks cmp,nomore` model, `partial` / `full` with the `car` head, `--mode scratch`, the scrub ablations (`--scrub none` / `strict`), per-task checkpoints, an ensemble of the three seeds.
The `partial` / `full` runs used the default seasons (2019-2024 / 2025) like all the others.

### Choosing the class weight (validation 2025, threshold 0.5)

Three weights of the pit logits on the best unweighted configurations (`car` head, no embedding, frozen backbone, seed 0; `none` = the unweighted run, `sqrt` and `auto` as in [Class balance](#class-balance-metrics-and-thresholds)),
evaluated on the 2025 validation races at the fixed threshold 0.5, where the weight matters (14.0 % / 14.2 % positive; "everything is a stop" gives F1 0.245 / 0.249).

| scale | weight | AUC | AP | P | R | F1@.5 | F1best |
|---|---|---|---|---|---|---|---|
| 1 lap | none | 0.784 | **0.429** | **0.536** | 0.264 | 0.354 | **0.463** |
| 1 lap | `sqrt` | 0.785 | 0.426 | 0.415 | 0.520 | **0.462** | **0.463** |
| 1 lap | `auto` | **0.786** | 0.418 | 0.303 | **0.735** | 0.429 | 0.460 |
| 10 laps | none | 0.785 | **0.425** | **0.635** | 0.127 | 0.212 | 0.453 |
| 10 laps | `sqrt` | 0.787 | 0.415 | 0.413 | 0.500 | **0.453** | 0.456 |
| 10 laps | `auto` | **0.788** | 0.405 | 0.307 | **0.741** | 0.434 | **0.458** |

* **The ceiling does not move.** The F1 at the best threshold is the same for every weight (0.463 / 0.463 / 0.460 on one lap, 0.453 / 0.456 / 0.458 on ten laps): the F1 a model can reach is set by how well it ranks the cars
  (AUC, AP), and the weight only decides *where* on the precision-recall curve the threshold 0.5 lies: unweighted P 0.54 / R 0.26, `sqrt` P 0.42 / R 0.52, `auto` P 0.30 / R 0.74 (one lap).
* **Which weight.** By the rule "highest F1@.5, average precision not more than 0.01 below the unweighted run" the weight is `sqrt` on both scales (on ten laps the AP drop is exactly 0.010). Stronger weights lower the AP a little
  (0.429 to 0.418 and 0.425 to 0.405: a heavy weight distorts the ranking slightly); AUC, laps MAE (6.21 / 6.19 / 6.23 and 5.62 / 5.63 / 5.64) and compound accuracy (0.574 / 0.573 / 0.585 and 0.578 / 0.577 / 0.576) do not move.
  The 2026 comparison below used `auto`, not this validation-best `sqrt`.
* **If missing a stop costs more than a false alarm,** pick a larger weight or a lower threshold: `auto` finds 74 % of the stops at a precision of 0.30. That is a decision about the costs, not a better model; the new report block
  "what the ranking can deliver" (best precision at 30 / 50 / 70 % recall, best recall at 40 / 50 % precision) shows the whole trade-off without a threshold.

### Longer training and head variants (validation 2025, seed 0)

All runs: frozen backbone, `car` head without embedding, weight `sqrt`, evaluated on the 2025 validation races at the fixed threshold 0.5 (`F1best` = best-threshold F1). The step counts of the `exp_*` runs follow the commands that were
given for them (3000 steps), not a recorded log.

**10-lap windows** (14.2 % positive, 33,246 pairs)

| run | change | steps | AUC | AP | F1best | laps MAE | compound acc | no-more F1 |
|---|---|---|---|---|---|---|---|---|
| `final_long_tab_wsqrt_s0` | - | 600 | 0.787 | 0.415 | 0.456 | 5.63 | **0.577** | **0.850** |
| `ctrl_long_wsqrt_s3000` | longer training | 3000 | 0.800 | 0.460 | 0.478 | 5.66 | 0.550 | 0.824 |
| `exp_hor_s0_l` | horizons 5,1,3,10 as auxiliary tasks | 3000 | **0.802** | **0.468** | 0.482 | 5.51 | 0.560 | 0.828 |
| `exp_l2_s0_l` | head: 2 layers x 256 | 3000 | 0.800 | 0.455 | 0.481 | **5.40** | 0.560 | 0.836 |
| `exp_d3_s0_l` | head: 1024 units, dropout 0.3, weight decay 0.05 | 3000 | 0.801 | 0.457 | **0.483** | 5.62 | 0.553 | 0.819 |

**1-lap windows** (14.0 % positive, 78,070 pairs; all runs 3000 steps)

| run | change | AUC | AP | F1best | laps MAE | compound acc | no-more F1 |
|---|---|---|---|---|---|---|---|
| `final_tab_wsqrt_s0` | - | **0.785** | 0.426 | **0.463** | 6.19 | 0.573 | 0.822 |
| `exp_hor_s0` | horizons 5,1,3,10 | 0.783 | **0.427** | 0.459 | 6.30 | 0.577 | 0.828 |
| `exp_l2_s0` | 2 layers x 256 | 0.784 | 0.423 | 0.457 | **6.10** | **0.591** | **0.829** |
| `exp_d3_s0` | 1024 units, dropout 0.3 | 0.783 | 0.425 | 0.459 | 6.32 | 0.569 | 0.826 |

* **On 10-lap windows the length of the training was the main factor.** The 600 steps of the earlier 10-lap runs were carried over from the embedding variant, which over-fits after about 200 steps; the embedding-free head did not
  over-fit and was under-trained. Going to 3000 steps gives +0.013 AUC and +0.045 AP; the head variants add at most +0.008 AP (several horizons) or -0.27 laps MAE (two layers) on top of that control, which a single seed cannot separate from noise.
  The earlier 10-lap tables (validation and the 2026 test with the 600-step models) are therefore under-trained; this revision was decided on the validation season, after the 2026 test had already been looked at with the old setting.
* **On 1-lap windows nothing beats the plain configuration** (AUC 0.783-0.785, AP 0.423-0.427, best-threshold F1 0.457-0.463 for all four).
* **Other tasks pay for it.** `best.pt` is chosen on the pit5 AUC, so the compound and no-more numbers of a run are those of the pit-best step: on 10-lap windows the compound accuracy falls from 0.577 to 0.550-0.560 and the no-more F1 from 0.850 to
  0.819-0.836 with the longer training. If those tasks matter, train them as separate runs (`--tasks cmp,nomore`).

**Seeds and the configuration fixed for the 2026 test.** Three seeds of the 10-lap variants A (plain, 3000 steps) and B (horizons 5,1,3,10), mean (range), validation 2025; and the three 1-lap variants for seed 0.

| 10 laps, 3 seeds | AUC | AP | F1best | laps MAE | compound acc | no-more F1 |
|---|---|---|---|---|---|---|
| A | 0.799 (0.798-0.800) | 0.458 (0.456-0.460) | 0.476 (0.473-0.478) | 5.65 (5.60-5.70) | 0.556 (0.550-0.566) | 0.829 (0.824-0.837) |
| B | 0.800 (0.799-0.801) | 0.457 (0.455-0.459) | 0.481 (0.480-0.482) | 5.57 (5.51-5.60) | 0.558 (0.554-0.564) | 0.827 (0.822-0.832) |

| 1 lap, seed 0 | AUC | AP | F1best | laps MAE | compound acc |
|---|---|---|---|---|---|
| A (`final_tab_wsqrt`) | 0.785 | 0.426 | 0.463 | 6.19 | 0.573 |
| B (horizons 5,1,3,10) | 0.782 | 0.427 | 0.460 | 6.29 | 0.574 |
| C (B + 2 layers x 256) | 0.782 | 0.434 | 0.461 | 6.05 | 0.575 |

A and B are tied on ten laps (AP differs by 0.0004, AUC by 0.001; B has +0.005 best-threshold F1 and -0.08 laps MAE, about the size of the seed ranges). The rule fixed beforehand ("B if the mean AP is at most 0.005 below A and the mean laps MAE is lower")
selects **B for the 10-lap windows**; on one lap no variant is better beyond the seed spread, so **A (`final_tab_wsqrt`, 3 seeds) stays for the 1-lap windows**. These two configurations, the `ensemble` (mean of the three seeds) of each, are what is run on the 2026 test season, once.
Primary metrics (fixed in advance): pit5 AP, F1 at the threshold fitted on 2025, laps MAE; secondary: AUC, compound accuracy, no-more F1.

### Embedding or not, matched (validation 2025, 10-lap windows)

Both variants: frozen backbone, `car` head, horizons 5,1,3,10, weight `sqrt`, 3000 steps, three seeds. **B**: no embedding (`--ctx-dim 0 --no-slot-branch`). **E**: the pre-trained embedding as a 16-dimensional context
of the head (`--ctx-dim 16 --no-slot-branch --head-dropout 0.3 --weight-decay 0.05`). `ensemble` = mean prediction of all six runs. Fixed threshold 0.5; `F1best` = best-threshold F1.

| run | pit5 AUC | pit5 AP | pit5 F1best | pit1 AP | pit3 AP | pit10 AP | laps MAE | compound acc | no-more F1 |
|---|---|---|---|---|---|---|---|---|---|
| B, seed 0 / 1 / 2 | 0.801 / 0.799 / 0.801 | 0.459 / 0.455 / 0.458 | 0.480 / 0.481 / 0.482 | 0.195 / 0.191 / 0.204 | 0.339 / 0.339 / 0.342 | 0.652 / 0.650 / 0.652 | 5.51 / 5.60 / 5.60 | 0.564 / 0.554 / 0.557 | 0.832 / 0.828 / 0.822 |
| E, seed 0 / 1 / 2 | 0.793 / 0.802 / 0.791 | 0.455 / 0.440 / 0.457 | 0.480 / 0.488 / 0.484 | 0.175 / 0.159 / 0.172 | 0.335 / 0.318 / 0.332 | 0.643 / 0.644 / 0.647 | 6.17 / 6.07 / 6.04 | 0.543 / 0.561 / 0.585 | 0.834 / 0.867 / 0.840 |
| **ensemble of the six** | **0.813** | **0.483** | **0.500** | **0.211** | **0.363** | **0.678** | **5.50** | 0.584 | 0.849 |

* **Single models:** E is not better than B (pit5 AUC 0.795 against 0.800 on average, AP 0.451 against 0.457, best-threshold F1 0.484 against 0.481, laps MAE 6.09 against 5.57), and its seeds vary more (AUC 0.791-0.802).
  On its own the embedding adds nothing.
* **The mixture is clearly better than any member:** +0.013 AUC, +0.025 AP and +0.012-0.020 best-threshold F1 over the best single runs, on every horizon (pit1 AP 0.211, pit3 0.363, pit10 0.678). Averaging models of the same family
  usually gains a few thousandths; this is several times more, which suggests that the models with and without the embedding make *different* errors, i.e. that the embedding carries information the tabular state does not.
**Control with the same number of members** (validation 2025, 10-lap windows; each row is the mean prediction of the members listed, fixed threshold 0.5):

| ensemble of | members | pit5 AUC | pit5 AP | pit5 F1best | pit1 AP | pit3 AP | pit10 AP | laps MAE | compound acc | no-more F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| B only | 3 | 0.801 | 0.459 | 0.483 | 0.199 | 0.342 | 0.653 | 5.53 | 0.560 | 0.828 |
| B only | 6 | 0.801 | 0.460 | 0.484 | 0.198 | 0.342 | 0.654 | 5.54 | 0.555 | 0.828 |
| E only | 3 | 0.801 | 0.466 | 0.494 | 0.175 | 0.340 | 0.664 | 5.96 | 0.577 | 0.852 |
| **B and E** | 3 + 3 | **0.813** | **0.483** | **0.500** | **0.211** | **0.363** | **0.678** | **5.50** | **0.584** | 0.849 |

* **The number of members explains nothing.** Six B runs are no better than three (AUC 0.801, AP 0.460 against 0.459): the models without the embedding make nearly the same errors. The mixture of three B and three E runs gains
  +0.012 AUC, +0.023 AP and +0.016 best-threshold F1 over the six B runs, on every horizon. The embedding models carry information that the tabular state does not; used alone, in the same head, the embedding did not show it (E alone: AUC 0.795, AP 0.451).
* **The E ensemble is better than the B ensemble in best-threshold F1 (0.494 against 0.483) and compound accuracy, worse in the stop within one lap (AP 0.175 against 0.199) and in laps MAE (5.96 against 5.53).**

### Test season 2026 (16 races)

*Intermediate run: the first 10-lap models (600 steps, no extra horizons), three seeds, threshold 0.5. Superseded by the [final results](#final-results-2026-test-season).*

Run once on all 16 races of 2026 that were available (1-lap windows: 3,024 windows, 54,681 pairs; 10-lap windows: 1,297 windows, 23,406 pairs), after the configuration was fixed on the validation season (`car` head, no embedding, frozen backbone, 3 seeds).
Baselines are fitted on 2019-2024. The pre-training never saw 2026, and nothing here was tuned on it. The model rows are the mean of three seeds; F1, precision and recall are at the threshold 0.5 (see
[Class balance, metrics and thresholds](#class-balance-metrics-and-thresholds)).

**1-lap windows**

| | pit5 AUC | pit5 F1 | pit5 precision | pit5 recall | laps MAE | compound acc | compound macro-F1 | no-more AUC | no-more F1 |
|---|---|---|---|---|---|---|---|---|---|
| `prior` | 0.500 | 0.000 | 0.000 | 0.000 | 6.73 | 0.450 | 0.155 | 0.500 | 0.000 |
| `rule` | 0.687 | 0.272 | 0.208 | 0.392 | 6.45 | 0.582 | 0.341 | 0.842 | 0.474 |
| `gbdt` | **0.775** | **0.363** | 0.395 | **0.335** | **5.83** | 0.585 | 0.425 | 0.882 | 0.771 |
| model (`car` head, no embedding), 3 seeds | 0.773 | 0.260 | **0.581** | 0.167 | 5.99 | **0.593** | **0.428** | **0.886** | **0.805** |

**10-lap windows**

| | pit5 AUC | pit5 F1 | pit5 precision | pit5 recall | laps MAE | compound acc | compound macro-F1 | no-more AUC | no-more F1 |
|---|---|---|---|---|---|---|---|---|---|
| `prior` | 0.500 | 0.000 | 0.000 | 0.000 | 6.02 | 0.387 | 0.186 | 0.500 | 0.738 |
| `rule` | 0.674 | 0.274 | 0.210 | 0.393 | 6.21 | 0.524 | 0.427 | 0.824 | 0.515 |
| `gbdt` | 0.782 | **0.379** | 0.416 | **0.348** | **5.18** | 0.582 | 0.572 | **0.854** | 0.776 |
| model (`car` head, no embedding), 3 seeds | **0.784** | 0.060 | **0.912** | 0.031 | 5.21 | **0.610** | **0.611** | 0.851 | **0.800** |

Reference F1 of "everything is a stop": 0.221 (1 lap) / 0.236 (10 laps) for pit5; 0.680 / 0.738 for no-more. The `prior` no-more F1 of 0.738 on 10-lap windows is exactly this reference (its training base rate lies above 0.5).
Spread over the three seeds: pit5 AUC 0.771-0.776 (1 lap), 0.781-0.786 (10 laps); laps MAE 5.92-6.09 and 5.18-5.25; compound accuracy 0.585-0.606 and 0.610.

**What the test says**

1. **The model ranks stops as well as gradient boosting, not better.** pit5 AUC 0.773 against 0.775 on one lap and 0.784 against 0.782 on ten laps, within a seed spread of about 0.003. On validation the model was 0.010 behind on one lap; that gap closed.
2. **The favourable preliminary result did not survive.** On the first 5 races the 10-lap model led by 0.04 AUC (0.860 against 0.818) and the laps MAE by 0.3; with all 16 races both advantages are gone (0.784 against 0.782; 5.21 against 5.18).
   Five races are not a test set: the per-race spread of the pit5 AUC is large (0.33-0.85 on validation).
3. **F1 at 0.5 favours the gradient boosting, but mostly through the threshold.** On pit5 the model's precision is high and its recall low (0.58 / 0.17 on one lap; 0.91 / 0.03 on ten laps): its probabilities stay below 0.5 for most
   real stops, while the ranking (AUC, and on validation the best-threshold F1 of 0.46 for both) is equal to `gbdt`. A threshold fitted on the validation season is needed before the F1 columns can separate the two (the second 2026 table does that: equal on one lap, the model ahead on ten laps); the
   `prior` and `rule` rows show what a bad threshold or a bad model gives (F1 0.00 / 0.27).
4. **Laps to the next stop:** the model is slightly worse than `gbdt` on one lap (MAE 5.99 against 5.83; seed spread about +-0.08) and equal on ten laps (5.21 against 5.18). The validation advantage (-0.28 / -0.17 laps) did not carry over to 2026.
5. **Compound:** all three methods are at the level of the tyre rule on one lap (accuracy 0.59 / 0.585 / 0.582, majority class 0.45). On ten laps the model is ahead (accuracy 0.610 against 0.582 for `gbdt`, 0.524 for the rule; macro-F1 0.611 against 0.572, over three classes),
   the same direction as on validation (+0.064 accuracy) and the one place where the model clearly beats gradient boosting.
6. **No more stops:** the model is on par or slightly ahead (AUC 0.886 / 0.851 against 0.882 / 0.854; F1 0.805 / 0.800 against 0.771 / 0.776, classes balanced so 0.5 is a fair threshold). The rule of thumb fell from 0.94 / 0.93 AUC on validation to 0.84 / 0.82 when the
   share of cars without a further stop rose from 41 % to 52 %.
7. **In short:** a frozen, embedding-free per-car head matches a tuned gradient-boosting model on a new season; it neither beats it on ranking nor suffers more from the regulation change. The pre-trained embedding is not part of this model; the regularised
   embedding variant has not been run on 2026.

### Test season 2026 with validation-fitted thresholds, and class weights (seed 0)

*Intermediate run: one seed, 600-step 10-lap models. Superseded by the [final results](#final-results-2026-test-season); the class-weight findings (point 2) still hold.*

Same 16 races, evaluated by the new `evaluate` (several runs in one table): the threshold of every method is fitted on 2025 and applied unchanged to 2026. Model rows: the `car` head without embedding,
seed 0, unweighted (`final_*_tab_s0`) and with `--pit-pos-weight auto` (`final_*_tab_wauto_s0`); baselines fitted on 2019-2024. Only the weight `auto` was tried, and the choice among weights on the validation season was skipped.
`F1best` uses the threshold of the test races themselves (an upper bound); `F1@.5` the threshold 0.5. A single seed: the seed spread of the earlier table (about 0.003 AUC) applies.

**pit within 5 laps, 1-lap windows** (12.4 % positive; "everything is a stop" gives F1 0.221)

| | AUC | AP | thr | F1 | P | R | F1best | F1@.5 |
|---|---|---|---|---|---|---|---|---|
| `car` head, unweighted | 0.773 | **0.373** | 0.28 | **0.396** | **0.385** | 0.407 | **0.403** | 0.267 |
| `car` head, weight `auto` | 0.760 | 0.359 | 0.67 | 0.390 | 0.362 | 0.423 | 0.391 | **0.376** |
| `gbdt` | **0.775** | 0.328 | 0.29 | 0.393 | 0.307 | **0.545** | 0.393 | 0.363 |
| `rule` | 0.687 | 0.197 | 0.44 | 0.286 | 0.211 | 0.443 | 0.312 | 0.272 |
| `prior` | 0.500 | 0.124 | 0.14 | 0.221 | 0.124 | 1.000 | 0.221 | 0.000 |

**pit within 5 laps, 10-lap windows** (13.4 % positive; reference F1 0.236)

| | AUC | AP | thr | F1 | P | R | F1best | F1@.5 |
|---|---|---|---|---|---|---|---|---|
| `car` head, unweighted | 0.781 | **0.432** | 0.25 | **0.427** | 0.439 | 0.415 | **0.438** | 0.064 |
| `car` head, weight `auto` | **0.788** | **0.432** | 0.67 | 0.398 | **0.523** | 0.322 | 0.434 | **0.431** |
| `gbdt` | 0.782 | 0.375 | 0.23 | 0.410 | 0.308 | **0.612** | 0.419 | 0.379 |
| `rule` | 0.674 | 0.202 | 0.32 | 0.298 | 0.213 | 0.496 | 0.318 | 0.274 |
| `prior` | 0.500 | 0.134 | 0.14 | 0.236 | 0.134 | 1.000 | 0.236 | 0.000 |

**The other tasks** (1-lap / 10-lap windows)

| | laps MAE | compound acc | compound macro-F1 | no-more AUC | no-more F1 |
|---|---|---|---|---|---|
| `car` head, unweighted | 5.97 / 5.18 | 0.585 / 0.610 | 0.419 / 0.611 | 0.885 / 0.850 | 0.819 / 0.800 |
| `car` head, weight `auto` | **5.71** / 5.20 | **0.606** / **0.615** | **0.436** / **0.615** | 0.888 / 0.853 | 0.815 / 0.801 |
| `gbdt` | 5.83 / **5.18** | 0.585 / 0.582 | 0.425 / 0.572 | 0.882 / **0.854** | 0.797 / **0.809** |
| `rule` | 6.45 / 6.21 | 0.582 / 0.524 | 0.341 / 0.427 | 0.842 / 0.824 | 0.771 / 0.774 |
| `prior` | 6.73 / 6.02 | 0.450 / 0.387 | 0.155 / 0.186 | 0.500 / 0.500 | 0.680 / 0.738 |

1. **The unweighted model finds stops more precisely than gradient boosting where it matters.** The AUC is the same (0.773 / 0.781 against 0.775 / 0.782), but the average precision is higher on both scales
   (+0.045 on one lap, +0.057 on ten laps; the positive rates are 12.4 % and 13.4 %): the cars the model is most sure about are right more often. The F1 at the validation-fitted threshold is equal on one lap
   (0.396 against 0.393) and ahead on ten laps (0.427 against 0.410; at the best threshold 0.438 against 0.419). Whether this is more than seed or race noise is checked with `scripts/compare_by_race.py` (below); until then it is one seed.
2. **Class weights do not help once the threshold is fitted.** They move the operating point: F1@.5 rises from 0.267 to 0.376 (1 lap) and from 0.064 to 0.431 (10 laps), but at the validation-fitted thresholds the F1 does not rise
   (0.396 to 0.390; 0.427 to 0.398), the AUC and AP are a little lower on one lap (0.773 to 0.760; 0.373 to 0.359) and equal on ten laps. The weighted model's best-threshold F1 equals the unweighted one (0.391 against 0.403; 0.434 against 0.438).
   The weights are useful in one way: a weighted model is usable at the plain threshold 0.5 (F1@.5 0.431 on ten laps, as good as the tuned unweighted model).
3. **The threshold does not transfer perfectly from 2025 to 2026.** The weighted 10-lap model loses 0.036 F1 between the best threshold and the one fitted on 2025 (0.434 against 0.398; the positive rate fell from 14.0 % to 13.4 %);
   the unweighted one loses 0.011. F1 differences below about 0.03 are within this transfer noise.
4. **Laps to the stop:** equal to `gbdt` on ten laps (5.18); on one lap the unweighted model is a little worse (5.97 against 5.83) and the weighted one better (5.71). The seed spread of the unweighted model is 5.92-6.09, so 5.71 is outside it, but it is one seed
   and the only task where the weight acts through the shared hidden layer; not a result before it is repeated.
5. **Compound:** 0.585 / 0.610 (accuracy) equal to or above `gbdt`. The weighted model's +0.02 on one lap is inside the earlier seed spread (0.585-0.606). Per class (unweighted, 1 lap) the model finds only 30 % of the soft-tyre stops
   (precision 0.80) and mixes them up with medium (precision 0.45, recall 0.68); soft tyres are 30 % of the 2026 stops against 20 % on the 2025 validation races, a label shift that the class weights of the pit logits do not touch
   (`--cmp-weights` was not used). The 19 intermediate stops are never found.
6. **No more stops:** all learned methods are equal within noise (AUC 0.85-0.89, F1 0.80-0.82); the rule is clearly behind (0.842 / 0.824 AUC).

**What to report** (superseded by [the final test](#test-season-2026-the-final-configurations)). The unweighted `car` head with a threshold fitted on the validation season: level with gradient boosting on AUC, laps and compound, ahead on AP (both scales) and, on ten-lap windows, on F1. The weighted variant is
an alternative operating point, not an improvement. Several seeds in one table and the race-by-race comparison:

```bash
OMP_NUM_THREADS=4 python -m f1strategy.finetune.evaluate --cache cache --years 2026 --val-years 2025 --train-years 2019-2024 \
    --run runs/final_tab_s0/best.pt,runs/final_tab_s1/best.pt,runs/final_tab_s2/best.pt,runs/final_tab_wauto_s0/best.pt \
    --report runs/eval/test2026_seeds_medium.json
python scripts/compare_by_race.py runs/eval/test2026_seeds_medium.json final_tab_s0 gbdt     # paired, per race, bootstrap interval
```

### Test season 2026: the final configurations

*The A and B systems of the [final results](#final-results-2026-test-season) against `gbdt` race by race (the columns B and A of Tables 1 and 2 come from here).*

Run once, after the configurations had been fixed on the validation season (see [Seeds and the configuration fixed](#longer-training-and-head-variants-validation-2025-seed-0)): **10-lap windows: variant B** (`car` head, no embedding, frozen backbone, horizons 5,1,3,10,
weight `sqrt`, 3000 steps), **1-lap windows: variant A** (`final_tab_wsqrt`: same without the extra horizons). Three seeds each and their mean prediction (`ensemble`); thresholds fitted on 2025; baselines fitted on 2019-2024; 16 races
(1-lap windows: 3,024 windows, 54,681 pairs; 10-lap windows: 1,297 windows, 23,406 pairs). The extra horizons are scored for B as well; `gbdt` is fitted for the same horizons.

**10-lap windows** (`ensemble` of three seeds against `gbdt`; in brackets the range of the three seeds)

| pit within | positive | AUC | AP | F1 | F1best |
|---|---|---|---|---|---|
| 1 lap | 3.1 % | **0.815** / 0.801 | **0.255** / 0.221 | **0.272** / 0.195 | **0.289** / 0.256 |
| 3 laps | 8.5 % | **0.790** / 0.774 | **0.327** / 0.265 | **0.340** / 0.310 | **0.367** / 0.331 |
| 5 laps | 13.4 % | **0.791** / 0.782 (0.783-0.795) | **0.414** / 0.375 (0.399-0.416) | **0.419** / 0.410 (0.391-0.428) | **0.449** / 0.419 (0.438-0.453) |
| 10 laps | 23.8 % | **0.811** / 0.803 | **0.597** / 0.588 | 0.565 / **0.566** | **0.586** / 0.571 |

| other tasks, 10 laps | ensemble | `gbdt` |
|---|---|---|
| laps MAE | **5.161** | 5.177 |
| compound accuracy / macro-F1 | 0.561 / 0.572 | **0.582** / 0.572 |
| no-more AUC / F1 | **0.859** / **0.833** | 0.854 / 0.809 |

**1-lap windows** (`ensemble` of three seeds against `gbdt`)

| | ensemble (seed range) | `gbdt` |
|---|---|---|
| pit5 AUC | 0.767 (0.764-0.770) | **0.775** |
| pit5 AP | **0.368** (0.359-0.377) | 0.328 |
| pit5 F1 at the 2025 threshold | **0.397** (0.390-0.396) | 0.393 |
| pit5 F1best | **0.399** | 0.393 |
| laps MAE | 5.945 | **5.830** |
| compound accuracy / macro-F1 | **0.598** / **0.433** | 0.585 / 0.425 |
| no-more AUC / F1 | **0.887** / **0.822** | 0.882 / 0.797 |

**Race by race** (`scripts/compare_by_race.py`: mean over the 16 races of `ensemble - gbdt`, 95 % bootstrap interval of the mean, races in which the ensemble is better)

| | 10 laps: mean diff [interval], better in | 1 lap: mean diff [interval], better in |
|---|---|---|
| pit5 AP | +0.006 [-0.040, +0.055], 7/16 | +0.005 [-0.044, +0.058], 6/16 |
| pit5 AUC | -0.007 [-0.026, +0.011], 6/16 | -0.013 [-0.039, +0.011], 6/16 |
| pit5 F1 | -0.006 [-0.075, +0.051], 10/16 | -0.018 [-0.078, +0.030], 9/16 |
| pit5 F1best | -0.015 [-0.046, +0.015], 5/16 | -0.026 [-0.056, +0.002], 6/16 |
| laps MAE (lower is better) | +0.229 [-0.543, +0.974], 7/16 | +0.253 [-0.484, +1.044], 9/16 |
| compound accuracy | -0.082 [-0.206, +0.049], 4/16 | -0.019 [-0.119, +0.085], 6/16 |
| no-more AUC | -0.005 [-0.016, +0.007], 8/16 | +0.002 [-0.009, +0.013], 7/16 |
| no-more F1 | +0.021 [-0.020, +0.066], 12/16 | +0.021 [-0.023, +0.073], 11/16 |

1. **The final models are level with gradient boosting; no difference is real.** Every interval of the race-by-race comparison contains 0 (the closest: pit5 F1best on one lap, -0.026 [-0.056, +0.002], gradient boosting slightly ahead).
2. **The pooled average precision overstates the model.** Pooled over all pairs the ensemble's AP is higher (+0.039 on ten laps, +0.040 on one lap), but averaged race by race the difference is +0.006 / +0.005 with an interval of about +-0.05.
   The pooled AP also ranks cars *across* races, the per-race AP only within a race; the model's scores seem to be comparable across races more than those of `gbdt`, which does not help to pick the stops of one race. This is an explanation, not something that was tested.
3. **Short horizons are where the model looks best (pooled).** For the stop within 1 and 3 laps the ensemble has the higher AUC, AP and F1 on ten-lap windows (AP 0.255 against 0.221 and 0.327 against 0.265; F1best 0.289 against 0.256 and 0.367 against 0.331), and the extra horizons are the only thing variant B adds. These horizons were not part of
   the race-by-race comparison of the table above (the script now includes them when the report has them), so they are not confirmed yet.
4. **The seeds differ more on the test season than on validation.** The 10-lap pit5 AUC of the three seeds spans 0.783-0.795 and the F1 at the fitted threshold 0.391-0.428; a threshold fitted on one season transfers with an error of the order of 0.03 F1.
   Differences below that are not to be read.
5. **Other tasks:** laps MAE equal on ten laps and 0.12 behind on one lap; compound accuracy 0.561 against 0.582 (10 laps), 0.598 against 0.585 (1 lap), macro-F1 equal; no-more slightly ahead (F1 +0.02 in 11-12 of 16 races, not real). With the longer training the compound accuracy of the 10-lap model fell from 0.610 to 0.561
   (the checkpoint is chosen on the pit5 AUC).
6. **What the numbers mean for the pre-training.** The final models do not use the pre-trained backbone: with `--ctx-dim 0 --no-slot-branch` the head reads only the car's own state in the window (last frame and the change since the first), so they are a small
   network on tabular features, not a fine-tuned temporal model. The pre-trained embedding was tried (per-slot heads, `partial` / `full` fine-tuning, the embedding as context of the `car` head) and, on the validation season, added nothing on one lap and at most a small compound gain on ten laps;
   a mixed ensemble of models with and without the embedding is better than either alone, on the validation season (with a same-size control) and on the 2026 test season ([matched comparison](#embedding-or-not-matched-validation-2025-10-lap-windows), [2026 test](#test-season-2026-mixed-ensemble-with-and-without-the-embedding)).

### Test season 2026: mixed ensemble (with and without the embedding)

*Source of the BE column of the final results; the controls that qualify it follow below.*

Run once on the 16 races of 2026 (10-lap windows: 1,297 windows, 23,406 pairs) after the control above had been run on the validation season: `ensemble` = mean of the three B and the three E runs, thresholds fitted on 2025, baselines fitted on 2019-2024.
This is the third look at the 2026 season; the hypothesis (mixing models with and without the embedding) and its same-size control come from the validation season.

| pit within | positive | AUC | AP | F1 | F1best |
|---|---|---|---|---|---|
| 1 lap | 3.1 % | **0.818** / 0.801 | **0.282** / 0.221 | **0.276** / 0.195 | **0.313** / 0.256 |
| 3 laps | 8.5 % | **0.797** / 0.774 | **0.361** / 0.265 | **0.368** / 0.310 | **0.379** / 0.331 |
| 5 laps | 13.4 % | **0.800** / 0.782 | **0.455** / 0.375 | **0.452** / 0.410 | **0.462** / 0.419 |
| 10 laps | 23.8 % | **0.818** / 0.803 | **0.636** / 0.588 | **0.593** / 0.566 | **0.594** / 0.571 |

(mixed ensemble / `gbdt`.) Single members, pit5 AP: B 0.416 / 0.416 / 0.399, E 0.375 / 0.422 / 0.379, mixed ensemble **0.455**; the ensemble of the three B runs alone had 0.414.

| other tasks, 10 laps | mixed ensemble | `gbdt` |
|---|---|---|
| laps MAE | 5.19 | **5.18** |
| compound accuracy / macro-F1 | **0.611** / **0.618** | 0.582 / 0.572 |
| no-more AUC / F1 | **0.861** / **0.821** | 0.854 / 0.809 |

Race by race, `ensemble - gbdt` (`scripts/compare_by_race.py`, 16 races, 95 % bootstrap interval of the mean):

| | mean diff [interval] | better in | real? |
|---|---|---|---|
| pit5 AP | **+0.051 [+0.017, +0.092]** | 11/16 | **yes** |
| pit5 AUC | +0.015 [-0.008, +0.036] | 12/16 | no |
| pit5 F1 | +0.025 [-0.052, +0.086] | 11/16 | no |
| pit5 F1best | +0.027 [-0.008, +0.064] | 10/16 | no |
| laps MAE | +0.147 [-0.515, +0.847] | 7/16 | no |
| compound accuracy | +0.001 [-0.088, +0.103] | 6/16 | no |
| no-more AUC / F1 | +0.002 [-0.011, +0.017] / +0.013 [-0.037, +0.071] | 7/16, 9/16 | no |

1. **The mixed ensemble is the first configuration that beats gradient boosting beyond the race-to-race noise**, on the pre-fixed primary metric (pit5 average precision, +0.051, interval above 0). The B-only ensemble had +0.006 [-0.040, +0.055] on the same races.
2. **It is the combination that helps, not the members:** on the test season the E runs alone are no better than the B runs (AP 0.375-0.422 against 0.399-0.416), as on validation, and the mixture is clearly above both (0.455).
3. **The pooled numbers agree on all horizons** (pit1 AP 0.282 against 0.221, pit3 0.361 against 0.265, pit10 0.636 against 0.588); the race-by-race comparison of the other horizons is run with the current `compare_by_race.py`.
4. **Compound:** the E members carry it (0.567-0.607 against 0.556-0.561 for B; mixed 0.611), not significant per race.
5. **Caveats.** Eight metrics were compared and one is significant (the primary one; no correction for the number of comparisons); the F1 at the fitted threshold (+0.042 pooled) and the AUC are not significant per race; a six-member ensemble is compared with a single
   `gbdt`, and the control "mix `gbdt` or another diverse tabular model into the tabular ensemble" (is it any diversity, or the pre-trained embedding?) has not been run. The same comparison on 1-lap windows has not been run.
6. **What it says about the pre-training:** the frozen embedding is not enough alone (it is not better than the tabular head in the pooled numbers), but fused late with tabular models it gives a gain over the tabular-only ensemble that holds on an unseen season. The controls below show that most of this gain is model diversity (a `gbdt` partner gives a large part of it) and that the embedding adds a small, real extra in the pit5 average precision (+0.019).

**The embedding models alone, on 2026.** The ensemble of the three E runs (no tabular-only member) against `gbdt` on the same races:

| 10-lap windows, 2026 | E ensemble | `gbdt` |
|---|---|---|
| pit5 AUC / AP | 0.786 / **0.402** | 0.782 / 0.375 |
| pit5 F1 / F1best | **0.446** / **0.448** | 0.410 / 0.419 |
| pit1 / pit3 / pit10 AP | 0.225 / **0.303** / 0.584 | 0.221 / 0.265 / **0.588** |
| laps MAE | 5.56 | **5.18** |
| compound accuracy / macro-F1 | **0.589** / **0.593** | 0.582 / 0.572 |
| no-more AUC / F1 | 0.852 / 0.802 | **0.854** / **0.809** |

Race by race against `gbdt`: pit5 AP **+0.045 [+0.011, +0.086], better in 13/16 races (real)**; AUC +0.013 [-0.008, +0.036], F1best +0.027 [-0.007, +0.063], laps MAE +0.489 [-0.119, +1.185] (worse, not real), compound and no-more not real.
The B-only ensemble had +0.006 [-0.040, +0.055] on the pit5 AP. That one interval contains 0 and the other does not is *not* a test of B against E: the direct paired comparison of the groups (`--groups`, below) is still to be run.
Choosing subsets of the six runs after looking at the 2026 results is not allowed to count: one such subset (one B run with the three E runs, pit5 AP +0.057 [+0.023, +0.098]) was run exploratively and is not reported as a result.

**1-lap windows, validation 2025** (control with the same number of members; medium E = `--ctx-dim 16 --no-slot-branch --head-dropout 0.3 --weight-decay 0.05`, otherwise like A):

| ensemble of | members | pit5 AUC | AP | F1best | laps MAE | compound acc | no-more AUC |
|---|---|---|---|---|---|---|---|
| A only | 3 | 0.784 | 0.425 | 0.461 | 6.19 | 0.578 | 0.924 |
| A only | 6 | 0.784 | 0.426 | 0.460 | 6.18 | 0.579 | 0.925 |
| E only | 3 | 0.791 | 0.424 | 0.466 | 6.25 | 0.516 | 0.930 |

The single E runs have AUC 0.782 / 0.785 / 0.792 and AP 0.402 / 0.401 / 0.438. Six A runs are as good as three (the A models are nearly identical), E alone is not better than A in the AP. The mixed A and E ensemble on 1-lap windows has not been run.

**The decisive controls, race by race (2026, 10-lap windows, `--groups`).** Groups of the six runs: `B` = three runs without the embedding, `E` = three with it, `BE` = all six, `Bgbdt` = the three B runs plus `gbdt` with the same weight as the E runs have in `BE` (3 + 3).
Mean over the 16 races of the first group minus the second, 95 % bootstrap interval (a positive laps-MAE difference means the first group is worse).

| | E - B | BE - B | BE - Bgbdt |
|---|---|---|---|
| pit5 AP | +0.039 [-0.005, +0.082], 13/16 | **+0.045 [+0.020, +0.074]**, 14/16 | **+0.019 [+0.003, +0.037]**, 12/16 |
| pit5 AUC | +0.020 [-0.000, +0.041] | **+0.022 [+0.009, +0.035]** | +0.010 [-0.001, +0.023] |
| pit5 F1 at the 2025 threshold | +0.014 [-0.033, +0.059] | **+0.031 [+0.002, +0.061]** | -0.011 [-0.063, +0.028] |
| pit5 F1best | **+0.042 [+0.004, +0.081]** | **+0.042 [+0.013, +0.075]** | +0.007 [-0.014, +0.028] |
| pit1 / pit3 / pit10 AP | +0.023 / +0.036 / +0.031, none real | **+0.029 / +0.040 / +0.046**, all real | +0.009 / +0.016 / +0.010, none real |
| laps MAE | +0.260 [-0.157, +0.689] | -0.082 [-0.335, +0.162] | **+0.352 [+0.008, +0.740]** (worse) |
| compound accuracy | +0.078 [-0.024, +0.192] | **+0.083 [+0.018, +0.160]** | **+0.083 [+0.018, +0.160]** (*) |
| no-more AUC / F1 | +0.004 / -0.026, none real | **+0.007 [+0.003, +0.012]** / -0.008 | -0.001 / +0.014, none real |

(*) `gbdt` gives no compound probabilities, so the compound of `Bgbdt` is that of the three B runs: this row compares E's compound information with B's, not with `gbdt`.

1. **Mixing models with and without the embedding beats the tabular-only ensemble on every horizon and on the compound** (pit5 AP +0.045, AUC +0.022, best-threshold F1 +0.042; race-by-race intervals above 0).
2. **Most of that gain is model diversity, not the embedding.** A plain tabular partner (`gbdt`) in place of the embedding models recovers about 0.026 of the 0.045 AP. What the embedding adds beyond it is **+0.019 pit5 AP** (interval 0.003-0.037, 12/16 races),
   +0.010 AUC and +0.007 best-threshold F1 (neither real), and nothing real on the other horizons. The laps MAE of the mixture is worse than with `gbdt` as the partner (`gbdt` is the best laps model).
3. **The embedding alone is directionally better than the tabular models** (E - B: AP +0.039, AUC +0.020, best-threshold F1 +0.042, the last one real), but not more than that.
4. **Caveats.** Each comparison has about 14 metrics and about three intervals exclude 0 at the +0.019 level, so only the pre-fixed primary metric (pit5 AP) is read as a result; one set of seeds; the 50 % weight of the partner is arbitrary; `Bgbdt` against `gbdt` alone is not in this table.

### Status and limitations

* **Implemented, tested and run on the corpus.** `tests/finetune` (23 tests: the label logic with the 12 / 5 example, penalties, pit lane and retirements; metrics; scrub levels; the baselines;
  the model, pooling, freeze modes, the per-slot and the per-car head) passes. Labels, training and evaluation were run on 2019-2025 (results above), and once on the 2026 test season (below).
* **Checked assumptions about code outside this stage.** The scrub overwrites columns of `raw["drv"]` with a constant before `SeqMasker.plain` (`--scrub-fill zero`, used in all runs; `nan` is untested);
  the slot indices of the labels (the Parquet `slot` column) are the slots of the cache.
* **What the model really is.** The best configuration reads the car's own end-of-window state (and its change over the window) with a head shared by all slots; the pre-trained backbone is frozen
  and its embedding is not used. It matches gradient boosting rather than beating it. The pre-training contributes as a second view: models that get the embedding as context make different errors, and the mean of models with and without it beats gradient boosting on the 10-lap windows (pit5 AP +0.05 race by race on 2026, see [the mixed ensemble](#test-season-2026-mixed-ensemble-with-and-without-the-embedding)); a `gbdt` partner in place of the embedding models recovers about half of that gain, the embedding's own extra is +0.019 AP.
* **Per-slot heads.** Slots are alphabetical per race, so slot *k* is a different driver in every race; reading slot *k* from a pooled vector was the weak point of the `linear` / `mlp` heads.
* **Sample counts are correlated.** One window labels up to 22 cars and neighbouring windows overlap (30 s apart on one lap, 60 s on ten laps); the effective sample size is much smaller than the number of
  (window, car) pairs. Compare methods on the same races and read the per-race table of `evaluate.py`.
* **Validation is not independent.** The pre-training saw 2025 without labels and the checkpoints are selected on it; the 2026 test season is the clean number.
* **Pooled and per-race metrics differ.** Average precision pooled over all pairs also ranks cars across races, per-race values only within a race; the final test shows a pooled advantage of the model (AP +0.04) that disappears race by race (+0.005, interval +-0.05). Report both, and judge by the per-race comparison.
* **Class balance.** Positives are rare (12-14 % for pit5), so F1 at a fixed threshold, AP and AUC can tell different stories; see [Class balance, metrics and thresholds](#class-balance-metrics-and-thresholds). The 2026 season has a different label balance from 2025.
* **Different samples per scale.** 10-lap windows end after lap 10 at the earliest; scale results are compared with the `gbdt` of the same scale only.
* **The label is conditional where it must be.** `laps` and `cmp` are scored only where a next stop exists; a car without one is covered by `nomore`.
* **Rare cases.** Red-flag stops, cars that stop twice in a few laps, wet races (intermediate / wet are rare classes) and safety-car stops (cheap stops are not predictable from the sequence) are in the data as they are.

## Web app (test-season demo)

`f1strategy.webapp` is a small web app that runs the **final ensemble BE** of the [fine-tuning results](#final-results-2026-test-season) on any labelled race of 2019-2026, with the **test season (2026)** as the intended use.
Load a race first (this reads its drivers and its lap bounds), then pick a driver and the lap range of the replay (lap numbers outside the race are refused); the page shows

* the **race replay** as a GIF (made like the continuous mode of the CLI: 1 s sampling, 10 fps, `RaceAnimator`, see [Animation](#animation); the replay speed is selectable: slow 20× (default; the CLI's 30× is "normal"), normal 30×, fast 60× race time, and no GIF has more than 450 frames; the chosen driver is drawn larger with a black outline, and one click replays the laps around each of his actual stops),
* the **predicted strategy** (stop laps and tyres) next to the stops the driver **actually** made,
* the ensemble's **probability of a stop within 5 laps** over the race, with predicted and actual stops marked (optionally also the pit-within-1 and pit-within-3 curves),
* the **overlap with the real strategy**, per driver and for the whole race (see below),
* a **whole-field overview** (closed by default): one row per car in finishing order with predicted and actual stops, a one-line agreement summary, and a click on a row opens that driver.

Every module can be collapsed; which ones are open, the last race, driver and lap range are remembered in the browser, and Enter loads the race or runs the model. The first stint shows the tyre the driver actually started on (read from the FastF1 laps), the driver chip uses the team colour of the FastF1 results, and the stop-lap estimates and the threshold slider apply to the overview too.

```bash
pip install -e ".[web]"               # Flask, the only extra dependency
python -m f1strategy.webapp.app       # from the repo root, then open http://127.0.0.1:2000
```

It needs what the evaluation needs: the races scraped, cached and labelled (`cache/<year>_round_NN/` with `ft_labels.npz`, see [Seasons](#seasons)) and the six member runs in `runs/`.
The FastF1 cache `~/fastf1_cache` is enabled at start-up (`fastf1.Cache.enable_cache`), so races that are already cached are read locally and the F1 API is not contacted for them; race names, driver names, team colours, starting tyres and the replay GIFs come from it.
Only races that have labels are listed, grouped by season. Seasons before 2026 were used for training (2019-2024) or for selection and thresholds (2025), and the pre-training saw 2019-2025, so the app flags those predictions as **not out-of-sample**; only 2026 is a clean test.
Options (environment variables): `F1_MODEL_CACHE` (race caches, default `cache`), `F1_RUNS` (default `runs`), `F1_WEB_CACHE` (predictions and GIFs made by the app, default `webapp_cache`, safe to delete), `F1_YEARS` (default `2019-2026`), `F1_PORT` (default `2000`).

| Part | What it does |
|---|---|
| `src/f1strategy/webapp/inference.py` | Loads `runs/long_B_s{0,1,2}` and `runs/long_E_s{0,1,2}` (`load_finetuned`), builds the 10-lap windows of one race exactly as `finetune.evaluate` does (`finetune_index`, `FtDataset`, `predict_windows`, same scrub), averages the six members with `finetune.ensembling.ensemble` (the `ens_BE` row), caches the result per race in `webapp_cache/predictions/<race>.npz` and extracts the stops (per driver and for the whole field). The first request for a race scores all its windows (about 70 per race, six models); later requests are instant. |
| `src/f1strategy/webapp/app.py` | Flask routes: `/api/races`, `/api/race?race=` (drivers and lap bounds), `POST /api/predict`, `/api/field?race=` (predicted and actual stops and the overlap of every car, and pooled; both take `tolerance`), `/api/gif?race=&from=&to=&driver=&speed=slow|normal|fast` (GIFs are cached in `webapp_cache/gifs/`). |
| `src/f1strategy/webapp/metrics.py` | The overlap of predicted and real strategy (matching, lap-level compounds, pooling); pure Python. |
| `src/f1strategy/webapp/gif.py` | The replay GIF (CLI continuous mode, driver highlighted); no torch needed. |
| `src/f1strategy/webapp/static/index.html` | The single-page front end, with a threshold slider and a stop-lap estimator selector that re-read the stops from the cached predictions. |

**How the predicted strategy is read from the model.** The decision threshold for "stop within 5 laps" is the one `evaluate` fitted for `ens_BE` on the 2025 season
(`thresholds.ens_BE.pit5` of `runs/eval/test2026_groups_long.json`, 0.46; 0.5 if that report is missing). Each connected run of windows above the threshold (one bump of the probability curve, ended when the curve stays below it for more than 3 laps) is one expected stop.
A run needs at least two windows or one window with a probability of at least 0.5; a single weaker one is treated as noise. The tyre is the compound with the highest mean probability over the run. When no stop is predicted the page says why (peak probability against the threshold), and a slider moves the threshold to see how the stops change.
The actual stops are read from the same labels the model is scored against (stop lap = laps completed + laps to go, the label convention of [The tasks](#the-tasks-and-how-the-labels-are-cut), in the car's own laps).

**Where the stop lap comes from.** The pit5 curve decides *that* a stop is coming; four estimators can place the stop *lap* (selectable in the page): the first window of the bump where the pit-within-1, -3 or -5 head crosses its own threshold (`p1`, `p3`, `p5`; stop lap = that window's lap + h - 1, causal: nothing after the alarm is used), or the median of the laps-to-stop head over the bump (`reg`).
The shorter-horizon heads have lower F1 and AP than pit5 (see the results tables), so they are not used to *detect* stops, only to place them. Measured once on the 16 test races (423 real stops; the app predicted 307 stops, 252 of them within 10 laps of a real stop; a predicted stop is compared with the nearest real one; error = predicted - actual, in laps):

| Estimator | stops it places | MAE | median abs. error | bias | within 1 lap | within 3 laps |
|---|---|---|---|---|---|---|
| `p1` pit-within-1 first alarm | 168 | **2.73** | **1** | -2.10 | **53 %** | **67 %** |
| `p3` pit-within-3 first alarm | 205 | 3.31 | 2 | -2.02 | 32 % | 64 % |
| `p5` pit-within-5 first alarm | 223 | 3.66 | 3 | -1.44 | 26 % | 54 % |
| `reg` laps-to-stop head | 248 | 3.65 | 3 | +1.73 | 22 % | 52 % |

`p1` is the most accurate but never fires inside the bump for a third of the stops (84 of 252), so the default is `p1` with `reg` as the fallback for those (the page shows which one was used for each stop); the rows are computed on different subsets of the stops, so they are not strictly comparable.
The alarms come early (negative bias: the heads fire a little before the stop) and the laps-to-stop head late. Detection at the fitted threshold: 63 % of the real stops (267 of 423) have a predicted stop within 10 laps, and 82 % of the predicted stops (252 of 307) are within 10 laps of a real one.

**Overlap with the real strategy.** The page compares the predicted stops with the real ones for the chosen driver (strategy card) and for every driver and the whole race (module "Overlap with the real strategy"). Two different things are measured. The **overlap of the stops** is about *timing*: a predicted stop is *matched* with a real stop when they are at most *t* laps apart (default `t = 3`, editable in the page), one-to-one and closest pair first, so two predicted stops near one real stop count once. The **stint overlap** is about *how much of each stint is shared*: it does not need the stops to be close, a stint that is only partly right is partly credited. From the matches:

| Measure | Definition |
|---|---|
| Recall | matched stops / real stops |
| Precision | matched stops / predicted stops |
| Overlap | 2 × matched / (real + predicted stops): 100 % = the same set of stops, 0 % = no common stop (undefined if a car has no stop in either) |
| Right tyre | matched stops whose predicted compound equals the real compound |
| Mean lap error | mean absolute lap difference of the matched stops |
| Stint overlap | Stints on the same compound are paired with the real ones (largest common lap range first, one-to-one). A pair scores 2 × common laps / (laps of the real stint + laps of the predicted stint); a stint without a partner scores 0. The whole strategy pools all stints: 2 × common laps / (real stint laps + predicted stint laps), i.e. the share of the race spent in the same stint on both sides. Stints are inclusive lap ranges: the first stint is the tyre the driver started on, a stop at the end of lap *L* ends a stint on lap *L* and the next one starts on lap *L* + 1 |

Example of the stint overlap: the driver really stops on lap 10 for softs and again on lap 18, the model predicts laps 12 and 20. The real soft stint is laps 11-18 and the predicted one laps 13-20; they share 6 laps, so the stint scores 2 × 6 / (8 + 8) = 75 %. If the first and the last stints are on the same tyres on both sides, they score 91 % each for a 30-lap race (10 common laps of 10 + 12 and 12 + 10), and the whole strategy 87 %, while the stops themselves overlap 100 % at `t = 3`.

The per-stint scores are shown in the strategy card of the chosen driver. The whole-race row pools all stops and stint laps of all cars (a car with more stops weighs more). The model needs about 10 laps of history, so stops in the first laps can never be predicted and count as missed.
Like the rest of the page this is *not* an out-of-sample result for seasons before 2026. The formulas live in `f1strategy/webapp/metrics.py` (pure Python, covered by `tests/unit/test_webapp.py`).

**What this is not.** It is the *model's expectation* of the driver's strategy, not an optimiser: the network answers when a car is likely to pit, onto which compound and whether it stops again, it does not search for the fastest strategy.
Read it with the numbers of the test season in mind (BE: pit5 AUC 0.800, average precision 0.455; laps to the next stop off by 5.2 laps on average; compound accuracy 0.611, 16 races), so a predicted stop lap is a rough estimate.
10-lap windows need ten laps of history, so there are no predictions for the first laps of a race, and a car is only scored while it is on track, running and still has a stop ahead of it or is classified as having none (the `valid` rule of the labels).
Windows end every 60 s and overlap heavily, so the curve is dense but not independent.

## Archived: the single-snapshot model

The first pre-training model encoded **one snapshot at a time**: its tokens were the 151 nodes of one graph (`[GLOBAL]`, 22 driver
slots, 128 track tokens), so attention ran over space and never over time. It was replaced by the
[temporal model](#temporal-sequence-pre-training), and its code (`pretrain/model.py`, `masking.py`, `losses.py`, `train.py`,
`bench.py`) and tests were removed from the repository. `pretrain/schema.py`, `cache.py` and `data.py` remain because the
temporal model reads the same caches. The description and the results of its one full run (35,000 steps on 150 races) are kept
below as the baseline the temporal model is measured against and for the thesis. Its commands, options and checkpoint loader
are no longer documented because they no longer run.

### Model (snapshot model)

One token per snapshot element: `[GLOBAL] + 22 driver slots + 128 track tokens` (151 tokens; the 10 m ring is pooled to a fixed
128 tokens whatever the circuit, so a token is a fixed *fraction of the lap* and circuits share one position vocabulary).

* **Separate input projections** for global (2 x 23 inputs), driver (2 x 42) and track tokens (18 static features, 6 flag
  bits and their visibility, car count), a token-type embedding, and a **ring-position embedding shared by cars and track**:
  a car gets the embedding of the track token it is on. A learnable "unknown position" is used when a car's location is
  hidden, and a learnable ghost embedding marks the masked car in the ghost-car task.
* **BERT encoder** (bidirectional, pre-LN, GELU, scaled-dot-product attention). Driver slots carry no order or identity
  (slot = alphabetical code in that race), so the encoder is permutation-equivariant over cars (tested).
* **Graph structure as a learned additive attention bias** per layer and head: circular ring-distance buckets between
  tokens (T5-style: exact below 16 tokens, logarithmic above, 24 buckets, plus a bucket for the global token and one for
  unknown positions), and the proximity-edge features of every car pair through a small MLP and one linear map per layer.
  Absent cars are masked as attention keys.
* **Inputs are `[value * visible, visible]`**, never a silently zeroed value; missing data (Parquet nulls) is "not visible".
* **Heads (pre-training):** a driver head (all 42 driver features, compound as 6 logits), a flag
  head (yellow / double yellow per track token) and a global head (all 23 global features). `F1Bert.encode` returns the hidden
  states `[B, 151, hidden]` that fine-tuning would use.
* Embedding lookups and the distance bias are written as broadcasts and one-hot matmuls: their backward pass is a dense
  reduction, whereas an index-based backward accumulated a huge number of indices into very few rows and was ~45x slower
  than the forward pass on the GPU.

### The snapshot pretext tasks

Every sample in a batch is assigned one task (default shares A 35 % / B 25 % / C 20 % / D 20 %), so each loss stays clean and
each task's leakage is controlled on its own.

| | Task | What is hidden | Predicted |
|---|---|---|---|
| **A** | Telemetry value regression | 15 % of the (car, channel) cells of `speed_kmh`, `throttle`, `brake`, `rpm` | the hidden values (`brake` is 0/1, so BCE instead of regression) |
| **B** | Ghost car | **all** features of one random car; the other cars and proximity edges stay | every feature of that car, incl. tyre compound (cross-entropy) |
| **C** | Flag / marshal-sector condition | *global mode* (50 %): all flag bits on all track tokens + all global status flags. *local mode*: yellow / double yellow on a few marshal sectors (each picked with p = 0.3, flagged ones with p = 0.7) | yellow / double yellow per track token, `is_yellow/sc/vsc/red/...` from the global token |
| **D** | Strategy state | 15 % of the (car, group) cells of: compound; tyre age / stint / stops / fresh; pace; gaps + position | the hidden values; this is the signal later fine-tuning for undercut / overcut needs |

### Leakage controls (what makes the tasks non-trivial)

Several inputs restate each other; hiding only the target would turn a task into a copy. Everything below is enforced in
`masking.py` and covered by `tests/pretrain/`.

* **speed -> `vx_mps`, `vy_mps` are hidden with it**: for a car on track `|v|` is 0.96 x speed (corr. 0.85 on the 2019 Australian GP).
* **Edge features restating a hidden car feature are hidden on every edge touching that car**: `rel_speed_kmh` (speed), and
  `gap_s`, `order_neighbor`, `drs_window` (gaps / position).
* **Flags**: the track flag bits (`flag_sc` etc. equal the global status), the global status flags and `drs_enabled` (switched off
  under SC) are hidden together; in local mode `is_yellow`, `is_green`, `n_yellow_sectors` are hidden too, since they reveal
  whether a masked sector is flagged.
* **Ghost car `ghost_edge_mode`**: `relational` (default: edges stay visible, only `rel_speed_kmh` and the car's own
  features are hidden), `topology` (edge existence only; ring position hidden too) or `none`. In `relational` mode the ghost's
  gaps/progress are largely derivable from its neighbours' edges, so `topology` is the harder, more informative variant.
* A test overwrites every hidden cell with garbage and requires bit-identical encoder output.

Known soft leak, left in on purpose: a car's time gap divided into the progress difference gives a smoothed speed over the last
seconds. That is genuine context, not a copy; hide the gap features together with speed if you want to remove it.

### Training details (snapshot model)

* **Loss:** Huber (delta 1) for continuous features, BCE for binary ones, cross-entropy for the tyre compound; flags use
  `pos_weight` (yellow 20, global flags 3 by default; the first run used yellow 5). Each task's loss is averaged over its own
  target cells, then summed with `--task-weights`.
* **Flagged frames are oversampled** (`--flag-oversample`, default 5x, first run 2x) through a `WeightedRandomSampler`: flags are
  ~1 % of frames, but they are all of task C.
* **Validation never splits frames of the same race randomly** (neighbours are near duplicates): whole races are held out when
  >= 5 are available (first run: 15 of 150, drawn with seed 0), else every 10th 180 s block of each race with a 60 s embargo
  on both sides (interleaved, not cut from the end: the last laps have progress / tyre-age values never seen in training,
  which would make validation an extrapolation test).
* **Fixed validation subset and masks:** `--eval-frames` frames (half of them flagged, if there are enough) are evaluated
  every `--eval-every` steps with *every* task forced in turn and the same masks each time (generator seeded per task), so
  evaluations are comparable. Metrics are reported in physical units next to a predict-the-batch-mean baseline (e.g.
  `val/A_speed_kmh_mae` vs `..._baseline`).
* **Optimiser:** AdamW (betas 0.9 / 0.98), linear warm-up then cosine decay to 5 % of the peak rate, gradient clipping at 1,
  optional bfloat16 autocast (`--amp`).
* **Checkpoints:** `last.pt` every `--save-every` steps and `best.pt` whenever the mean validation loss over `--select-tasks`
  (default `ABD`) improves; both hold weights, optimiser state, config, arguments and the feature schema. `log.jsonl` gets one
  line per `--log-every` steps and per evaluation (appended on resume).
* **Data notes:** statistics are fixed physical scales, not fitted, so a new race needs no refit. The cache keeps every 5th
  frame (2 Hz). Driver slots are padded to 22 and marshal sectors to 40; the cache builder fails loudly if the manifest
  schema changes.

### Results of the first run (snapshot model)

Setup: 150 race caches (2019-2025) at 2 Hz, `small` preset (5.04 M parameters), 1,565,657 training frames, 15 held-out
races (168,723 frames, of which 512 are evaluated), batch 64, bf16, one CUDA GPU at ~1 s/step. The log shows the run was
restarted once: it was resumed from the step-15,000 checkpoint with the settings above and trained to step 35,000
(about 6 hours for those 20,000 steps).

<p align="center">
  <img src="docs/images/pretraining-metrics.png" alt="Training loss, per-task losses, validation losses, learning rate and gradient norm of the first pre-training run" width="560"><br>
  <em>Produced by <code>tests/visualize_training.py</code> from <code>train.log</code>, i.e. the resumed segment (steps 15,050-35,000):
  total and validation loss, the four task losses, learning rate and gradient norm.</em>
</p>

Validation metrics on the held-out races (fixed masks; lower is better unless marked). The baseline predicts the mean of the
targets in the batch, so it is a deliberately easy bar:

| Task | Metric | Baseline | Step 22,000 (`best.pt`) | Step 35,000 (`last.pt`) |
|---|---|---|---|---|
| A | speed MAE (km/h) | 63.4 | 13.3 | 11.5 |
| A | throttle MAE (%) | 37.0 | 12.0 | 10.8 |
| A | RPM MAE | 2,310 | 675 | 651 |
| A | brake accuracy (higher is better) | 0.711 | 0.911 | 0.914 |
| B | ghost car: position MAE (places) | 4.95 | 1.56 | 1.42 |
| B | ghost car: speed MAE (km/h) | 66.1 | 39.2 | 34.8 |
| B | ghost car: tyre-age MAE (laps) | 7.74 | 5.18 | 4.90 |
| B | ghost car: compound accuracy | - | 0.691 | 0.690 |
| D | position MAE (places) | 4.82 | 1.39 | 1.29 |
| D | pace MAE (s) | 1.77 | 0.77 | 0.73 |
| D | tyre-age MAE (laps) | 7.89 | 4.58 | 4.42 |
| D | compound accuracy | - | 0.759 | 0.723 |
| C | yellow-token recall / precision (local mode) | - | 0.030 / 0.099 | 0.018 / 0.060 |
| C | SC / VSC recall (global mode) | - | 0.83 / 0.85 | 0.65 / 0.80 |

How to read it, honestly:

* **A, B and D clearly learn** something beyond the mean: speed, throttle, RPM, race position, pace and tyre age are
  recovered with a fraction of the baseline error, and a hidden car's race position is placed within about 1.4 places.
* **Task C is the weak spot.** Training loss for C reaches ~0.01, but the validation loss is ~0.8, and sector-level yellow flags
  are almost never found (recall 2-3 %). Safety-car and VSC states are recovered much better. Flag events are rare and
  validation is evaluated on only 512 frames (half of them flagged), so the C numbers are noisy.
* **Over-fitting starts after about step 22,000.** The training loss keeps falling (total ~0.22 at step 15,000, ~0.15 at 35,000)
  while the validation selection loss (tasks A, B, D) is lowest at step 22,000 (0.0854) and rises to 0.0956 by step 35,000, driven
  by task D (0.126 -> 0.158); A and B still improve. `best.pt` is therefore the better checkpoint to start from. More
  regularisation or more varied data is the obvious next experiment (see the untested options above).
* One run, one seed, a small fixed evaluation subset: differences of a few percent between rows are within noise.

### Limitations of the snapshot model

* No fine-tuning, no downstream heads or labels yet.
* **Single snapshots only** (this model; the [temporal model](#temporal-sequence-pre-training) addresses it): no temporal context across frames. Stacking a window of snapshots is the natural next step, and
  the data (10 Hz Parquet, `RaceSequence.windows`) already supports it.
* Driver identity / team is not an input (slots are arbitrary per race), so the encoder cannot learn driver-specific behaviour yet.
* Task C needs flag events in the training data; a race with no SC/VSC contributes only yellow-sector signal, and the results
  above show that local yellow flags are not learned well so far.
* The cache keeps 2 Hz; 10 Hz is interpolated and redundant for these tasks, but short transients (a lock-up, a flag lasting a
  few seconds) can fall between kept frames.
* Validation uses 512 frames of 15 races and one seed; use `--eval-frames 2048` or more before drawing fine conclusions.

## Limitations and caveats

**Graph and telemetry (stage 1)**

- **DRS detection points are not in any F1 data feed.** Pass them yourself (`drs_detection_points_m=[...]`, metres from
  the start/finish line) or estimate them (`drs_detection_offset_m`: zone start minus an offset). The nearest 10 m node is
  flagged `is_drs_detection`, so it is within 5 m of the exact point. DRS activation zones themselves *are* inferred
  from telemetry.
- **Marshal sector markers** are assumed to mark the *start* of each sector. If sector flags look shifted on a real
  circuit, this is the assumption to check.
- **DRS channel semantics.** Values 10, 12, 14 are treated as "open" and 8 as "eligible"; FastF1 documents these as
  needing more research. `drs_window` approximates the 1 s rule with the true gap, not with the timing at the detection point.
- **Pit lane** is not modelled geometrically: a car in the pit lane is projected to the nearest main-track node; use
  `in_pit`.
- **One outline per session** - taken from one lap, so temporary track changes within a session are not represented. A race
  without any clean timed lap cannot be exported at all (Belgian GP 2021).
- **Not included yet:** per-driver blue flags, penalties, forecasts, anything outside the FastF1 feeds.
- **10 Hz is interpolated.** The real streams are ~4.5 Hz; see [10 Hz and the real telemetry rate](#10-hz-and-the-real-telemetry-rate).
- **GIFs live in memory while they are written** (8-bit frames), hence the `max_frames` guard; use `every` or a shorter
  window for long races. There is no built-in video encoder; `render(i)` gives you the frames.
- **Data quality is FastF1's.** Missing drivers, missing telemetry and all-zero position samples are handled (zero
  samples are dropped), but wrong source data stays wrong.

**Versions and environment**

- **Minimum versions.** The declared lower bounds (numpy 1.24, pandas 2.0, scipy 1.10, networkx 3.0, matplotlib 3.7, pillow 9.1,
  polars 1.0, torch 2.7.1, FastF1 3.4) are exercised by CI, but with FastF1 itself mocked: they show the code works with those
  versions, not that FastF1 3.4's live API behaves identically. Development, the corpus and the first training run used FastF1 3.8.3.
- **FastF1 versions.** `fastf1>=3.4` is declared; the API surface used was inspected against FastF1 3.8.3. The offline tests
  inject the session instead of importing FastF1, so older FastF1 releases are only checked at install level.
- **Machine-specific paths.** `scripts/scrape.sh` activates a hard-coded virtual environment and `requirements.txt` contains a
  local editable install; both need adapting on another machine (see [Installation](#installation) and [the corpus](#building-the-corpus-bulk-scraping)).

**Corpus and verification status**

- The logic of stage 1 is covered by 540 test functions on a synthetic session with known ground truth, and the live tests check the
  2025 Belgian Grand Prix (695 nodes, 20 drivers) against the real API.
- The full pipeline has now also been run at 10 Hz over the 2019-2025 calendars: 150 races ended up in the training cache. Their
  continuity reports were not collected in this repository, so per-race data quality beyond the failures listed in
  [the corpus section](#building-the-corpus-bulk-scraping) is **not verified**; use `tests/test_dataset.py` on a dataset before trusting it.
- The scrape script stops a season at the first failing round (see the corpus section), so a fresh run reproduces a slightly
  different set of races than the one the first model was trained on unless that is handled.
- The `edges` table grows with how many cars run within 5 s / 50 m of each other, so crowded races (starts, safety-car queues)
  are the largest.
- The limitations of the temporal model are listed in [Results so far and status](#results-so-far-and-status).

## Testing and continuous integration

```bash
pip install -e ".[dev]"
python -m pytest                           # offline tests (default)
python -m pytest --cov                     # with coverage
python -m pytest -m live tests/live        # live tests against the real API (network, slow)
ruff check . && ruff format --check .      # lint + format
```

### Test tiers

| Tier | Where | What |
|---|---|---|
| Unit | `tests/unit` | One module at a time: geometry on analytic shapes (a circle has a known curvature), race-control replay, telemetry interpolation, anchoring, timing, exporter, plotting, sequence / Parquet round trips, CLI helpers, documentation drift. Includes property-based tests (hypothesis). |
| Integration | `tests/integration` | End to end: dataset assembly, determinism, **causality**, continuous workflow (file -> windows -> tensors -> GIF), CLI. |
| Pre-training | `tests/pretrain` | Cache equals the source dataset, race-cache readers, whole-race and block splits, flagged-frame oversampling; windows and the leak-free window split, circuit matching and the contrastive pair sampler; task-mask invariants (targets never visible, ghost car one slot over all frames, tyre cells only, pit-window cars exactly 18-24 s behind a visible reference car, zone = contiguous block); edge features restating a hidden speed are hidden; all three graph encoders forward / backward; **masked vectors carry no information** and **ghost values do not leak** (noise in hidden cells gives identical output); losses, metrics and baselines (interpolation at the window edge); the benchmark and the `train` CLI (resume, init-from, every option, mixed-scale runs, non-finite gradients). Needs PyTorch. |
| Live | `tests/live` | The real FastF1 API on the 2025 Belgian GP. Deselected by default. |

All offline tests run against `tests/synthetic/session.py`: a synthetic session that mimics FastF1's structure (column
names, units, dtypes, quirks such as all-zero position samples and the separate clocks) around a circuit with *exactly
known* geometry, positions, gaps, flags, a pit stop, a retirement, an SC, a VSC and DRS windows. Each data source can be
switched off to test degraded input. Warnings are treated as errors. The pre-training tests build small caches from it.

`tests/test_dataset.py` and `tests/visualize_training.py` are **utility scripts** that live in `tests/` but are not tests: the
first verifies a real dataset, the second plots a training log (see above).

### Documentation

`README.md` is generated: the feature tables, the command line table and the storage table come from the code. Edit
`docs/readme_template.md` (the placeholders are the names TRACK, DRIVER, GLOBAL, EDGE, CLI, SIZES and a few more, each written between double curly
braces, and are
filled in) and run `python scripts/generate_readme.py` (`--check` verifies); a test fails when the README is stale, when a
feature or CLI option is missing from it, when a source module is missing from the project structure, or when an image it
references does not exist.

### Live tests

They need network access to F1's servers and download hundreds of MB on first use, so they run in a separate scheduled
workflow rather than on every push. Their reference values come from a real run on the 2025 Belgian GP.

### GitHub Actions

| Workflow | Trigger | Does |
|---|---|---|
| `ci.yml` | push to `master`/`main`, pull requests | lint + format check; tests on Python 3.10-3.13 (Linux) and 3.12 (Windows) with a 95 % coverage gate; tests against the *minimum* supported dependency versions; package build + install of the wheel (`f1-graph --help` smoke test). |
| `live-data.yml` | weekly (Mondays 06:00 UTC), manual | the live tests, with the FastF1 cache cached between runs. |

## Project structure

<!-- BEGIN:project-structure -->
```
Formula-1/
├── main.py                       launcher: python main.py (works without installing)
├── pyproject.toml                packaging, dependencies, pytest / ruff / coverage config
├── requirements.txt              pip freeze of the author's environment (reference only)
├── scripts/
│   ├── generate_readme.py        renders README.md from docs/readme_template.md
│   ├── scrape.sh                 starts one background scraping worker per season 2019-2025
│   ├── scrape_data.sh            scrapes one season, round by round, into parquet_datasets/
│   ├── calculate_overlap.py      calculates the overlap percentages per race, per season and across all seasons
│   └── diagnose_track.py         compares the reconstructed track of one race across seasons (reference lap, sampling, scale, DRS) + figure
├── src/f1strategy/
│   ├── __init__.py               public API, __version__
│   ├── __main__.py               python -m f1strategy
│   ├── cli.py                    command line interface
│   ├── session.py                SessionAnalyser: loads the session, builds components, facade
│   ├── plotting.py               track map of a race graph (PNG)
│   ├── animation.py              RaceAnimator: GIF from a RaceSequence
│   ├── reporting.py              console tables
│   ├── utils.py                  units, position cleaning, circular runs, time formatting
│   ├── domain/
│   │   ├── driver.py             DriverNode
│   │   └── sector.py             SectorNode, track status codes
│   ├── track/
│   │   └── model.py              TrackModel: the 10 m ring + layout layers
│   ├── racecontrol/
│   │   └── timeline.py           RaceControlTimeline: flags, SC, VSC, DRS on/off
│   ├── telemetry/
│   │   ├── store.py              TelemetryStore: interpolation, progress, gaps
│   │   └── timing.py             DriverTiming: tyres, pits, pace
│   ├── graph/
│   │   ├── builder.py            RaceGraphBuilder: networkx graph at a time
│   │   └── exporter.py           GraphExporter / GraphArrays: fixed-schema arrays
│   ├── sequence/
│   │   ├── sampling.py           time_grid
│   │   ├── builder.py            SequenceBuilder: dense (graph-free) frames, chunked
│   │   ├── dataset.py            RaceSequence: compact continuous dataset
│   │   └── parquet.py            ParquetSequenceWriter / ParquetSequence (Polars)
│   ├── seqbert/
│   │   ├── config.py             the three sequence scales (10 s / 1 lap / 10 laps), model presets
│   │   ├── data.py               WindowIndex, window dataset, leak-free split, circuit ids, contrastive pair sampler
│   │   ├── masking.py            SeqMasker: ghost car, tyre set, pit-return window, zone (vector) masking
│   │   ├── encoders.py           graph -> vector: flatten, sector, GNN
│   │   ├── model.py              SeqF1Bert: nn.TransformerEncoder over time, 1-layer head, projection head
│   │   ├── losses.py             reconstruction / contrastive losses, physical-unit metrics, baselines
│   │   ├── train.py              temporal pre-training loop, checkpoints
│   │   └── bench.py              time and memory per scale x encoder x batch size
│   ├── finetune/
│   │   ├── labels.py             ground truth (laps to the next stop, compound, no more stops) from the Parquet data -> ft_labels.npz
│   │   ├── scrub.py              removes the pit-stop fingerprints (in_pit, lap time, ...) from the input
│   │   ├── dataset.py            labelled windows ending on a 10 s grid, season splits
│   │   ├── ensembling.py         mean predictions of several runs
│   │   ├── model.py              backbone from best.pt, pre-training heads removed, new head, freeze modes
│   │   ├── losses.py             masked BCE / Huber / cross-entropy, warm-up + cosine schedule
│   │   ├── metrics.py            AUC, AP, F1, MAE, accuracy ... (numpy only)
│   │   ├── baselines.py          prior, rule of thumb, gradient-boosted trees
│   │   ├── train.py              fine-tuning loop (frozen mode: features computed once)
│   │   ├── weights.py            class weights for the imbalanced fine tuning tasks
│   │   └── evaluate.py           model vs baselines on a test season, per race
│   ├── pretrain/
│   │   ├── schema.py             feature lists, task groups, leak maps, per-race normalisation
│   │   ├── cache.py              Parquet datasets -> memory-mappable race caches
│   │   └── data.py               RaceCache, PretrainDataset, validation split, frame weights
│   └── webapp/
│       ├── app.py                Flask app: races, drivers, prediction, race GIF (python -m f1strategy.webapp.app)
│       ├── inference.py          ensemble BE on one race (as in finetune.evaluate), cached per race; stop extraction
│       ├── gif.py                race replay GIF with the chosen driver highlighted, selectable speed
│       ├── metrics.py            overlap of the predicted and the real strategy (pure Python)
│       └── static/index.html     single-page front end
├── tests/
│   ├── unit/                     one module at a time
│   ├── integration/              end to end, causality, CLI
│   ├── finetune/                 labels, metrics, scrub levels, baselines (numpy); model, freeze modes, losses (torch)
│   ├── pretrain/                 cache + race-cache readers, windows, task masks / leakage, encoders, contrastive, benchmark, training
│   ├── live/                     real FastF1 API (deselected by default)
│   ├── synthetic/                the synthetic FastF1 session used by all offline tests
│   ├── test_dataset.py           utility: verify a Parquet dataset and render a diagnostic GIF
│   └── visualize_training.py     utility: plot train.log
├── docs/                         readme_template.md, images/ (figures of this README), docs/ (project notes)
└── .github/workflows/            ci.yml, live-data.yml
```
<!-- END:project-structure -->

## Repository artefacts

Directories that scripts create (large ones are not meant to be committed; check `.gitignore` before adding them):

| Path                     | Written by | Content |
|--------------------------|---|---|
| `graphs/`                | `python main.py` (`--out-dir`) | sector PNGs / `.npz`, continuous GIFs and datasets; the examples kept there are a Barcelona run (`graph_Barcelona_lap42_sector*.png`, `sequence_lap40-50.gif`, `sequence_lap1-10.gif`), older sector plots (`graph_hu_25_*`, `graph_sector*.png`) and `test.gif`, the verification GIF of the 2019 Australian GP |
| `parquet_datasets/`      | `scripts/scrape.sh` | one `<year>_round_<NN>.ds/sequence_lap1-<N>/` Parquet dataset per race (~100 MB each) |
| `scraping_logs/`         | `scripts/scrape.sh` | `output_<year>.log` per season, FastF1 log output included (large for 2023-2025) |
| `cache/`                 | `pretrain.cache` | one memory-mappable cache directory per race (~118 MB each) |
| `runs/pre1/`             | `pretrain.train` (removed) | the archived snapshot-model run: `best.pt`, `last.pt`, `log.jsonl`, `args.json` |
| `runs/<name>/`           | `seqbert.train` | `best.pt` (best weights), `ckpt.pt` (latest evaluation point with optimiser, resumable), `args.json`, `log.jsonl` |
| `cache/<race>/ft_labels.npz` | `finetune.labels` | fine-tuning labels per cache frame and car (laps to the next stop, compound, no more stops, valid) plus a raw strategy-feature table every 10 s |
| `runs/ft_<name>/`        | `finetune.train` | `best.pt` (backbone + new head), `args.json`, `log.jsonl` with the validation metrics; `report_*.json` from `finetune.evaluate` |
| `webapp_cache/predictions/` | `f1strategy.webapp` | `<race>.npz`: the ensemble's predictions and the labels for every window and car of a race (cache of the web app, safe to delete) |
| `webapp_cache/gifs/`     | `f1strategy.webapp` | race GIFs by race and lap range (cache of the web app, safe to delete) |
| `figures/`               | `seqbert.visualize` | the five report figures of the temporal model (copies used in this README live in `docs/images/seqbert-*.png`) |
| `train.log`, `nohup.out` | `nohup` | console output of a training run / of an early scrape (`nohup.out` is git-ignored) |
| `docs/docs/`             | by hand | project notes: see [Related work](#related-work) |

## Changelog and migration

**Since 0.4.0 (stage 3 and 4, not yet released; `__version__` is still 0.4.0).** New `f1strategy.pretrain` package (schema, cache,
data, masking, model, losses, train, bench) and its tests; `torch` is now a runtime dependency; bulk scraping scripts
(`scripts/scrape.sh`, `scripts/scrape_data.sh`); `--to-lap` is clamped to the session's last lap; helper scripts
`tests/test_dataset.py` and `tests/visualize_training.py`; README rewritten around the whole pipeline.

**Temporal pre-training (also unreleased).** New `f1strategy.seqbert` package (config, data, masking, encoders, model, losses,
train, bench) and its tests: windows of 10 s / 1 lap / 10 laps, three graph encoders (flatten, sector, GNN), a BERT encoder over
time, tasks B (ghost car), T (tyre set), P (pit-return window), Z (zone) and an optional contrastive objective, interpolation /
majority / mean baselines in the validation metrics, mixed-scale training (`--scale mixed`: one model on all three scales, per-scale batch sizes and probabilities, per-scale validation and `best_<scale>.pt`), an optional elapsed-time embedding, `best.pt`, `--resume`, `--init-from`, `--dropout`, an optional per-feature
loss normalisation, gradient-norm logging and skipping of non-finite steps. The single-snapshot model (`pretrain/model.py`,
`masking.py`, `losses.py`, `train.py`, `bench.py`) and its tests were removed (kept as an [archive](#archived-the-single-snapshot-model));
the pre-training schema drops `official_position`, `pos_age_s` and `car_age_s` (leaks).

**Supervised fine-tuning (also unreleased).** New `f1strategy.finetune` package (labels, scrub, dataset, model, losses, metrics, baselines, train, evaluate) and
`tests/finetune`: labels for the next tyre-change stop cut from the Parquet data, input scrub levels, four freeze modes, a new head replacing the pre-training heads,
season-based train / validation / test split and prior / rule / gradient-boosting baselines. Optional dependency: `scikit-learn` (only for the `gbdt` baseline).

**Web app (also unreleased).** New sub-package `f1strategy.webapp` (`python -m f1strategy.webapp.app`, port 2000): a Flask app that runs the BE ensemble for a chosen race and driver and shows the race GIF, the predicted and the actual stops and the pit probability curves; the stop lap is placed by the pit-within-1 head with the laps-to-stop head as fallback. Per-driver and pooled overlap with the real strategy, selectable replay speed (slow by default). Optional dependency: `flask` (`pip install -e ".[web]"`).

**0.4.0 (10 Hz and Parquet).** Two new driver features (`pos_age_s`, `car_age_s`, so 45 in total),
`RaceGraphBuilder.snapshot()` (plain data; `build()` now wraps it and returns the same graph), `GraphExporter.export_snapshot()`
and `FrameRecord`, a graph-free sampling path that is bit-for-bit equal to the graph path, `hz=` everywhere, Parquet
export / import (`polars` is now a dependency), and `--format parquet` is the default for `--continuous`
(`--step` now defaults to unset, meaning 1 s unless `--hz` is given). `FLAG_BITS` lives in `f1strategy.graph.exporter`
(still importable from `f1strategy.sequence.dataset`).

**0.3.0 (continuous data).** Normalisation moved into `GraphArrays.normalised_copy()` (the exporter output with
`normalise=True` is unchanged), `GraphArrays` gained `xy_bbox`, `race_distance_m` and `normalised`, two driver features
were added (`lap_fraction_sin`, `lap_fraction_cos`), and Pillow became a direct dependency.

**Behaviour changes since the first graph version:** pit stops are now a pure count of pit-lane entries up to `t`;
`drs_enabled` is `False` (not unknown) until a message enables DRS whenever a race-control feed exists; the normalised
`progress_m` is scaled by the race distance; pooling keeps the mask in the pooled shape. An earlier `SectorNode` treated
track status `"7"` as the red flag; in FastF1 `"5"` is red and `"7"` is VSC ending (fixed, regression-tested).

**Migrating from the flat layout** (the original single-file classes):

| Old file | New location | Import |
|---|---|---|
| `SectorNodeClass.py` | `f1strategy/domain/sector.py` | `from f1strategy import SectorNode` |
| `DriverNodeClass.py` | `f1strategy/domain/driver.py` | `from f1strategy import DriverNode` |
| `TrackModelClass.py` | `f1strategy/track/model.py` | `from f1strategy import TrackModel` |
| `RaceControlTimelineClass.py` | `f1strategy/racecontrol/timeline.py` | `from f1strategy import RaceControlTimeline` |
| `TelemetryStoreClass.py` | `f1strategy/telemetry/store.py` | `from f1strategy import TelemetryStore` |
| `DriverTimingClass.py` | `f1strategy/telemetry/timing.py` | `from f1strategy import DriverTiming` |
| `RaceGraphBuilderClass.py` | `f1strategy/graph/builder.py` | `from f1strategy import RaceGraphBuilder` |
| `GraphExporterClass.py` | `f1strategy/graph/exporter.py` | `from f1strategy import GraphExporter` |
| `SessionAnalyserClass.py` | `f1strategy/session.py` | `from f1strategy import SessionAnalyser` |
| `main.py` | `f1strategy/cli.py` (+ thin `main.py`) | `python main.py` still works |

## Related work

`docs/docs/` holds the project notes: `cikkek.txt` (summaries, in Hungarian, of related papers) and the abstract of the
accompanying student research (TDK) paper, *Graph-Based Analysis of Formula 1 Races* (`TDK_Abstract.docx`), plus a thesis template.
The papers summarised are
[Data-driven pit stop decision support for Formula 1 using deep learning models](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2025.1673148/full)
(Frontiers in Artificial Intelligence, 2025: FastF1 data 2020-2024, per-lap features, Bi-LSTM pit-stop classifier) and
[Predicting Lap Times in Formula 1: A Deep Learning Approach Using LSTM Networks](https://ieeexplore.ieee.org/abstract/document/11427134)
(IEEE). Both work per lap on tabular features; this project instead models the *whole field at one moment* as a graph on
the track and learns from continuous telemetry.

## Acknowledgements and disclaimer

Built on [FastF1](https://github.com/theOehrly/Fast-F1); circuit layout details (corners, marshal sectors) come from the
MultiViewer API through FastF1. This is an unofficial project and is not associated with Formula 1 companies. F1, FORMULA
ONE, FORMULA 1, FIA FORMULA ONE WORLD CHAMPIONSHIP and related marks are trade marks of Formula One Licensing B.V.

There is currently no `LICENSE` file; add one before others reuse the code.
