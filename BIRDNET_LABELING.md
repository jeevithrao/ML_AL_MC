# CP3 — Independent model-assisted weak annotation

Status: code and synthetic tests complete. CP2 real benchmark, real model inference and real coverage remain pending. Do not claim soundscape accuracy or manual validation from agreement. The new model is not yet trained or deployed.

## Prerequisites

Use a private, authorized copy of BirdCLEF 2024's `unlabeled_soundscapes`, `train_metadata.csv`, and the existing baseline checkpoint. Keep the hidden test pool out of training. CP1 cache should be produced by `src/soundscape_pool.py` using the same pool directory and checkpoint. Start with the benchmark from CP2. A full 8,444 x 48-window run may be much more expensive than the original focal experiment: measure both models before deciding the sample budget.

## BirdNET 3.0 (versioned, separate environment recommended)

BirdNET Analyzer 3.0.0 supports combined CSV output and resume for directory analyses. Install in a separate environment if TensorFlow conflicts with PyTorch. The first execution may download the model; internet and model access must be enabled. Model 3.0 is Apache 2.0 with an acceptable use policy; cite the model and software version. See https://birdnet-team.github.io/BirdNET-Analyzer/v3.0.0/usage/cli.html and https://birdnet-team.github.io/BirdNET-Analyzer/stable/models.html. Do not mix scores from 2.4 and 3.0.

```bash
python -m pip install birdnet_analyzer==3.0.0
# Measure a SINGLE file first, using the original path and separate output folder.
python -m birdnet_analyzer.analyze /PATH/unlabeled_soundscapes/RECORDING.ogg -o /PATH/birdnet_pilot --birdnet 3.0 --rtype csv --min_conf 0.3 --n_workers 1 --no-split_tables
# After benchmarking, run on the full pool or selected original recordings:
python -m birdnet_analyzer.analyze /PATH/unlabeled_soundscapes -o /PATH/birdnet_v3 --birdnet 3.0 --rtype csv --min_conf 0.3 --n_workers 2 --no-split_tables
```

Do not run against test soundscapes. Save the analyzer's `birdnet.analyze-params.csv` and record exact package version. The importer only accepts combined CSV with per-recording `Start (s)`, `End (s)`, `Scientific name`, `Confidence`, and `File`. Do not use Raven's combined table (it uses cumulative times). Inspect the output file and path, normally `BirdNET_CombinedTable.csv`. If analyzing just one recording, use the emitted detection CSV; it must contain the same required columns. A run with zero mapped detections stops rather than producing a deceptive success. Paths must correspond exactly to the original CP1 pool, using relative paths or original absolute paths. No fuzzy name or filename matching. If scanning in another environment, explicitly convert CSV File paths to relative pool paths and retain provenance.

```bash
python src/birdnet_consensus.py --cache /PATH/soundscape_v1 --birdnet-csv /PATH/birdnet_v3/BirdNET_CombinedTable.csv --metadata /PATH/train_metadata.csv --out /PATH/consensus_v1 --teacher-threshold 0.8 --birdnet-threshold 0.8
```

## Method and limitations

1. Map scientific names to the exact 182-class order using BirdCLEF metadata. Taxonomic name drift and ambiguous mappings abstain and are reported. Do not silently map by common name.
2. Align each BirdNET interval to each five-second window with at least 1.5 seconds of overlap. Aggregate overlapping detections by maximum BirdNET score per class.
3. Both models must independently exceed their provisional 0.8 thresholds on a class before it enters the weak positive target. Keep disagreements and abstentions for review. The lower score is a conservative weighting heuristic, not a calibrated probability of correctness.
4. No detections from BirdNET, or unlabeled classes, are **unknown**, not negative. Near-silent windows are withheld using the same RMS heuristic as CP1. `target=0, known=false` is not a training target.
5. `labels/*.npz` contains `target`, `known`, `weight`, `teacher`, `birdnet`, `relative`, `start_s`; class order and provenance are in `consensus_report.json`. `window_labels.csv` gives a per-window provisional status; the report counts disagreements, mapped taxa, unmatched paths, and coverage. Full-pool coverage equals the number of source recordings actually present in CP1 cache, not the CSV row count. The report includes only cached inputs; partial BirdNET detection coverage is not evidence that other windows are true negatives.
6. Keep supervised focal BCE in the later fine-tuning mix; use masked, confidence-weighted weak positive loss with low weight, and a matched supervised-only control. Positive-only loss by itself would encourage indiscriminate positives. Test on the untouched focal split plus independently annotated held-out soundscapes. Two-model agreement is not target-domain ground truth or real human-oracle active learning. BirdNET is a model-based oracle; call the result assisted weak supervision unless expert labels are actually collected.

## Tests

`python -m unittest discover -s tests -p 'test_birdnet_consensus.py' -v`

Reference: Kahl et al., BirdNET: A deep learning solution for avian diversity monitoring, *Ecological Informatics* 61 (2021), 101236. Model and parameters must be recorded separately for the actual run.
