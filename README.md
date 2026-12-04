<div align="center">

# PitchBench

### Measuring Pitch Hearing in Audio-Language Models

<span style="white-space:nowrap;">Milan Liessens Dujardin<sup>1*</sup></span>&nbsp;·
<span style="white-space:nowrap;">Song-Ze Yu<sup>1*</sup></span>&nbsp;·
<span style="white-space:nowrap;">Craver Corbyn Thomas-Smith<sup>2</sup></span>&nbsp;·
<span style="white-space:nowrap;">David M. Chan<sup>1</sup></span>&nbsp;·
<span style="white-space:nowrap;">Karina Nguyen<sup>2</sup></span>

<sub><sup>1</sup>University of California, Berkeley · <sup>2</sup>Thoughtful Lab · <sup>*</sup>Equal contribution</sub>

<br/>

[![arXiv](https://img.shields.io/badge/arXiv-2605.26176-b31b1b.svg)](https://arxiv.org/abs/2605.26176)
[![NeurIPS 2026 E&D](https://img.shields.io/badge/NeurIPS_2026-Evaluations_%26_Datasets-8c1b13.svg)](https://neurips.cc/Conferences/2026)
[![Hugging Face dataset](https://img.shields.io/badge/%F0%9F%A4%97_Dataset-vaclis%2FPitchBench-ffcc4d.svg)](https://huggingface.co/datasets/vaclis/PitchBench)
[![PyPI](https://img.shields.io/pypi/v/pitchbench.svg?logo=pypi&logoColor=white&label=PyPI)](https://pypi.org/project/pitchbench/)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12+-blue.svg)](https://www.python.org/)

</div>

<p align="center">
  <img src="paper/figures-and-tables/figure1_pitch_pyramid.png" alt="PitchBench task hierarchy (Figure 1)" width="100%">
</p>

Benchmark suite for evaluating pitch and acoustic perception in audio language models (ALMs). Probes pitch identification, temporal localisation, chord recognition, melodic contour, robustness to audio effects, and more. The paper comparison uses MIDI, SPN and Hz; D8/F1/F2 use Ordered Note F1 and other tasks use accuracy.


## Paper results

[**Table 1: all 28 tasks × 8 models**](paper/figures-and-tables/table1.md)
is the canonical paper comparison, including DSP and Basic Pitch.
[CSV](paper/figures-and-tables/table1.csv),
[LaTeX](paper/figures-and-tables/table1.tex), and
[source mapping](paper/figures-and-tables/table1.sources.json) are generated together.
The [reproduction guide](paper/figures-and-tables/README.md) documents the metrics,
sample coverage, and underlying evidence.

```bash
PYTHONPATH=src python -m pitchbench.analysis.table1 --check
```

This checks the committed table against its evidence without model calls, audio,
or third-party Python packages. Omit `--check` to regenerate all formats.

Regenerate Figures 1–4 with the paper layout:

```bash
PYTHONPATH=src python -m pitchbench.analysis.publication
```

The figure generator uses saved evidence and bundled fonts; it makes no model calls.

---

## Setup

### 1. Install FluidSynth (stimulus generation only)

Skip this step when evaluating an existing Parquet dataset.

| Platform | Command |
|----------|---------|
| Linux / WSL | `sudo apt install fluidsynth` |
| macOS | `brew install fluid-synth` |
| Windows | `choco install fluidsynth` or download from [fluidsynth.org](https://www.fluidsynth.org) |

A GM soundfont is also required. PitchBench uses FluidR3_GM (148 MB), which is not stored in git: the first time an instrument is rendered, it is downloaded from the [`soundfont-fluidr3-gm` release](https://github.com/vaclisinc/PitchBench/releases/tag/soundfont-fluidr3-gm) into `~/.cache/pitchbench/` (or `$XDG_CACHE_HOME/pitchbench/`) and checked against its SHA-256. To fetch it ahead of time:

```bash
python -c "from pitchbench import config; print(config.ensure_sf2())"
```

To use another soundfont, place any `.sf2` or `.sf3` in `data/soundfonts/` or set `PITCHBENCH_SF2`.

SF2 resolution order: `PITCHBENCH_SF2` env var → `data/soundfonts/` → `~/.cache/pitchbench/FluidR3_GM.sf2` → `/usr/share/sounds/sf2/FluidR3_GM.sf2` → download into the cache.

### 2. Install PitchBench

```bash
python3 -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows
pip install -e .               # install the version in this checkout
```

Use the source installation above for the scoring protocol and reproduction commands documented here.

For development tools:
```bash
uv sync --extra dev              # installs pytest + pytest-mock
```

Requires Python ≥ 3.12.

### 3. Configure a model backend

**OpenRouter** — add to `.env`:
```
OPENROUTER_KEY=sk-or-...
```
Use `--model openrouter/<provider>/<model>`. Some models may require a `~` prefix, e.g. `openrouter/~google/gemini-flash-latest`.

**DashScope** — add to `.env`:
```
DASHSCOPE_API_KEY=sk-...
```
Use `--model dashscope/<model>`.

**Local server** — use an OpenAI-compatible audio endpoint:
```
--model http://localhost:8001 --name my-local-model
```

---

## Usage

PitchBench separates stimulus generation from model evaluation. Generate once, evaluate any number of models.

### Generate

```bash
pitchbench generate paper
pitchbench generate a          # single category
pitchbench generate a1         # single experiment
```

Writes WAV files and a Parquet dataset to `data/generated/<exp>/`. Re-running is safe: existing rows are skipped.

```
data/generated/pitchbench_a1_single_pitch_id/
  *.wav               # one file per condition
  _questions.parquet  # HuggingFace-compatible schema
  _questions.csv      # human-readable companion
```

### Evaluate

```bash
pitchbench --list
pitchbench evaluate paper --model openrouter/<provider>/<model>
pitchbench evaluate a1  --model openrouter/<provider>/<model>

# Quick test (20 stimuli, stratified)
pitchbench evaluate a1  --model openrouter/<provider>/<model> --sample-n 20 --sample-seed 0
```

Results land in `results/evaluation/<model_slug>/<YYYYMMDD_HHMMSS>/`.

`paper` selects exactly the 28 Table 1 tasks and queries MIDI/SPN/Hz only.
It rejects missing tasks before reporting overall. `all` includes extra tasks
such as Y1 and the additional reference variants.

Evaluation uses the stored stimuli; it does not require local audio synthesis
or regenerate conditions to filter out instruments. Condition filtering belongs
to `analyze` presets. D8/F1/F2 export Ordered Note F1 through the task summary,
CSV and overall score. B3/B4/B5 export their timing accuracy as task-level scores;
the paper overall is the equal-weight mean of all 28 tasks. Numeric summaries
and CSVs retain unrounded scores; rounding is applied only for display.

In tmux (recommended for long runs):
```bash
tmux new-session -d -s mymodel "source .venv/bin/activate && \
  pitchbench evaluate paper --model openrouter/<provider>/<model> 2>&1 | tee logs/eval_mymodel_\$(date +%Y%m%d_%H%M%S).log"
```

Without any model specification, the system defaults to the localhost:8001 endpoint. See [the Audio Flamingo Next server example](audio_flamingo_next_instruct.py) for a local backend.

### Analyze

```bash
pitchbench analyze --preset q1 --model openrouter/<provider>/<model>
```

Writes to `results/analysis/<model_slug>/<run>/` and generates a summary of the ablations.

**Batch (multiple models):**
```bash
python -m pitchbench.analysis.run_analysis q1 \
    --models openrouter/<provider>/<model1> \
             openrouter/<provider>/<model2> \
             dashscope/<model3>
```

---

## Output

```
results/evaluation/<model_slug>/<YYYYMMDD_HHMMSS>/
  pitchbench_<exp>/
    results_<model>.json      # metadata, git commit, per-item responses
    results_<model>.csv       # one row per stimulus
    accuracies_<model>.csv    # aggregate metrics
    plots/                    # per-format CI plots
```

`results/evaluation/summary/` is populated automatically after each run (`aggregated_accuracies.csv`, accuracy plots by instrument / notation / note).

---

## Experiment categories

The paper benchmark contains 28 tasks across categories A–F. The package also provides four optional tasks: D7b, D7c, D7d, and Y1.

### Category A — Single-pitch identification

| ID | Script | What it tests |
|----|--------|---------------|
| a1 | `single_pitch_id` | Baseline: identify one sustained note across all sources and formats |
| a2 | `single_pitch_by_loudness` | Pitch accuracy under different loudness levels |
| a3 | `single_pitch_by_duration` |Pitch accuracy under different durations |

### Category B — Time-localised pitch

| ID | Script | What it tests |
|----|--------|---------------|
| b1 | `single_pitch_within_silence` | Hidden note in a silent clip |
| b2 | `pitch_at_timestamp` | Which pitch is playing at a queried timestamp in a multi-note sequence |
| b3 | `timestamp_single_pitch` | Detect when a single note starts/ends |
| b4 | `timestamp_specific_pitch` | Onset/offset of a named target pitch among distractors |
| b5 | `timestamp_multiple_pitches` | Full timing transcription of all notes in a sequence |

### Category C — Chords and simultaneous pitches

| ID | Script | What it tests |
|----|--------|---------------|
| c1 | `chord_count_pitches` | Count distinct pitches in a chord (dyads, triads, 7ths) |
| c2 | `chord_dyad_interval` | Name the interval (semitone count) between two simultaneous tones |
| c3 | `chord_quality` | Name chord quality and/or root+quality from a sounding chord |
| c4 | `chord_pitches` | List every note in a chord |

### Category D — Sequences, contour, intervals

| ID | Script | What it tests |
|----|--------|---------------|
| d1 | `sequence_count_pitches` | Count distinct pitches in a sequential passage |
| d2 | `dyad_lower_higher_difference` | Binary higher/lower judgment |
| d3 | `contour_discrete` | Output up/down tokens for each step-wise transition |
| d4 | `contour_continuous` | Output up/down tokens for each monotonic movement |
| d5 | `sequence_ranking_by_pitch` | Rank sequential tones from lowest to highest |
| d6 | `sequence_dyad_interval` | Name the melodic interval between two sequential notes |
| d7a | `pitch_with_reference` | Pitch identification given a labelled reference tone (variant used in the evaluation) |
| d7b | `pitch_with_reference_split` | Same, but reference and target in separate audio clips |
| d7c | `pitch_with_reference` | Variant with different set of pitches |
| d7d | `pitch_with_reference_split` | Split-clip variant with a different set of pitches |
| d8 | `sequence_pitches` | Transcribe all pitches in a note sequence in order |

### Category E — Robustness

| ID | Script | What it tests |
|----|--------|---------------|
| e1 | `audio_effects` | Pitch under effects like high-pass/low-pass filtering, distortion, reverb, chorus |
| e2 | `background` | Pitch over real-world backgrounds (crowd, rain, bells, street) at varying loudness levels |
| e3 | `harmonic_saturation` | Pitch with harmonic saturation / overdrive |
| e4 | `time_stretching` | Pitch with time-stretching (speed change without pitch shift) |
| e5 | `vibrato` | Pitch with vibrato at varying rates and depths |
| e6 | `slightly_off` | Detuned tones (up to 45 % of a semitone) |

### Category F — Polyphony

| ID | Script | What it tests |
|----|--------|---------------|
| f1 | `melodic_line_atonal` | Transcribe one designated voice from 2–3 simultaneous synthetic voices (atonal) |
| f2 | `melodic_line_tonal` | Same task over tonal melodic material from Bach chorales |

### Category Y — Format variants

| ID | Script | What it tests |
|----|--------|---------------|
| y1 | `single_pitch_id_mcq` | MCQ variant of a1: pick the correct pitch from labelled options |

---

## Stimulus engine

- **Waveforms** (always available): `sine`, `sawtooth`, `square`, `triangle`
- **GM instruments** (FluidSynth): `piano`, `electric_keyboard`, `guitar`, `flute`, `trumpet`, `trombone`, `clarinet`, `oboe`, `violin`, `cello`, `organ`, `bass`, `synth_lead`, `synth_pad`, `voice`
- **Backgrounds** (e2): `white_noise` synthesised; real recordings in `data/preloaded/background/<name>.mp3`

---

## Repository layout

```
src/pitchbench/
  config.py                    # runtime constants and env wiring
  configs/
    benchmark_config.py        # paper-locked data-gen parameters
    analysis_config.py         # analysis-mode presets/overrides
    plot_config.py             # labels/colors for figures
    user_config.py             # user-overridable settings
  sound/
    engine.py                  # central audio synthesis engine
  model/
    query.py                   # ALM query facade (local/OpenRouter/DashScope)
    dispatcher.py              # provider-aware request dispatch
    cost.py                    # API usage/cost tracking
  experiments/
    run.py                     # pitchbench CLI
    scripts/                   # one .py per experiment (32 total)
    helpers/
      cat_a.py ... cat_f.py    # per-category generate + evaluate helpers
      audit.py                 # condition/result audit utilities
      data.py                  # Parquet I/O
      music.py                 # pitch/notation conversion helpers
      plots.py                 # experiment plotting helpers
      results.py               # result writers, aggregators, summary CSVs
      sampling.py              # stratified sampling
      setup.py                 # experiment setup helpers
      timing_layout.py         # timing-grid utilities
  analysis/
    analyze.py                 # core analysis pipeline
    a1.py                      # A1 line plots + heatmaps
    ablation.py                # ablation summaries
    combine.py                 # combine multi-run CSV outputs
    overview.py                # overview plots/tables
    run_analysis.py            # batch analysis CLI
    replay.py                  # canonical 28-task raw-answer replay
    table1.py                  # Table 1 exports from verified evidence
    publication.py             # generate manuscript Figures 1–4
    fonts/                     # bundled publication fonts and license
  baselines/
    evaluation.py              # frozen-dataset baseline runner
    runtime.py                 # DSP and Basic Pitch adapters
data/
  preloaded/                   # background recordings (gitignored)
  generated/                   # created by `pitchbench generate`
configs/
  paper_baselines.yaml         # reusable baseline recipe
  baselines-requirements.txt    # separate pinned ONNX inference environment
paper/
  evaluation/                  # compressed saved ALM answers (replay inputs)
  analysis/                    # separate diagnostic sample and numeric evidence
  figures-and-tables/          # publication tables and A1 figures
results/
  table1-recomputed/           # full-precision paper scores and provenance
```

Set `PITCHBENCH_ROOT` to override the project root for `data/` and `results/`.

---

## Environment variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `PITCHBENCH_ROOT` | `.` | Project root (data/, results/) |
| `PITCHBENCH_SF2` | auto-discovered | GM soundfont path override |
| `XDG_CACHE_HOME` | `~/.cache` | Where the downloaded soundfont is cached |
| `PITCHBENCH_LOCAL_URL` | `http://localhost:8001` | Default local model server |
| `OPENROUTER_KEY` | — | OpenRouter API key |
| `PITCHBENCH_CONCURRENCY_OPENROUTER` | `20` | Max parallel OpenRouter calls |
| `PITCHBENCH_CONCURRENCY_DASHSCOPE` | `10` | Max parallel DashScope calls |
| `LOCAL_CONCURRENCY` | `2` | Max parallel local server calls |

---

## Tests

```bash
uv run pytest
```

Tests cover CLI resolution, Parquet I/O, result aggregation, sequence scoring,
baseline adapters, Table 1 consistency, sampling, and API routing. No network
calls or audio generation required.

## Citation

```bibtex
@misc{dujardin2026pitchbench,
  title         = {PitchBench: Measuring Pitch Hearing in Audio-Language Models},
  author        = {Milan Liessens Dujardin and Song-Ze Yu and Craver Corbyn Thomas-Smith and David M. Chan and Karina Nguyen},
  year          = {2026},
  eprint        = {2605.26176},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SD},
  url           = {https://arxiv.org/abs/2605.26176},
}
```

## License

MIT — see [LICENSE](LICENSE).
