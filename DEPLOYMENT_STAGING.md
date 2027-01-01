# CP6 — candidate ONNX export and browser staging (not live deployment)

Prerequisites: real CP1–CP5 runs, `distilled_r1/student_best.pt`, corresponding `config.json`, `distillation_report.json`, and `final_comparison/evaluation_report.json`. No actual candidate exists in the development workspace yet, so export and browser execution remain untested against it. Do not claim performance improvements or deploy automatically.

## 1. Create a staging copy

```bash
python src/stage_candidate.py --distill /PATH/distilled_r1 --evaluation /PATH/final_comparison/evaluation_report.json --docs docs --out /PATH/birdclef_candidate_stage
```

The exporter checks exact checkpoint fingerprints against the two CP5 reports, the original 182-class order, the app's mel configuration and precomputed fixture lengths. It exports a float32 MobileNetV3-small ONNX graph (opset 17, input `mel` of shape N x 1 x 128 x 313, output `logits` of shape N x 182) and checks PyTorch-vs-ONNX Runtime logits and top-1 on the existing fixture, a deterministic random batch and a constant input. It recomputes the existing Python DSP fixture and regenerates `fixture_logits.bin` from PyTorch rather than ONNX. The output is an isolated **staging** copy of the original app, labeled as such. Every critical file is hashed in `candidate_manifest.json`. Original `docs/`, live GitHub Pages, and original checkpoint stay unchanged. A staging export can be generated before independent field evaluation, but its manifest records the missing evidence; staging does not imply approval.

## 2. Browser smoke test

```bash
python -m pip install playwright
python -m playwright install chromium
python src/browser_candidate_smoke.py --stage /PATH/birdclef_candidate_stage --report /PATH/browser_report.json
```

The script checks the staged file hashes, serves the app from localhost, opens mobile-sized Chromium, runs the existing four browser self-test verdicts including 48 kHz resampling, and uploads an audio fixture through the existing file-picker path. It requires internet access to the existing ONNX Runtime Web CDN. A `CHECK` is not silently accepted as a pass. The report binds the tested manifest/checkpoint by hash. This is a headless Chromium smoke test, not a substitute for actual Android Chrome/microphone testing; manually test on a phone including noisy recordings, silence, recording permissions, audio selection and latency. Original app uses a 0.5 display threshold; it is not calibrated for field soundscapes and is not a deployment confidence guarantee.

You can preview the stage with `python -m http.server 8000 --directory /PATH/birdclef_candidate_stage` then visit `http://localhost:8000`.

## 3. Promotion gate (manual, future)

- Verify the final candidate's metrics on focal and independently annotated held-out field data, review per-class support/limitations and compare old/new latency on the intended device.
- Verify the staged export and browser report passed for the *same* manifest, and test recording on the actual phone.
- Preserve the old model and original fixture (record main commit SHA) so rollback is straightforward.
- Only after explicit approval, on a separate release branch replace the deployed `docs/model/student_fp32.onnx` **and** `docs/data/fixture_logits.bin` together with the tested pair. Keep class order, DSP data, and app source unchanged unless a reviewed change requires them. Re-run self-test on that release branch, then merge/publish after approval. Do not copy the staging research banner into the live app unintentionally.
- Rollback restores both the original ONNX model and original fixture logits together. No release or rollback is performed by the CP6 scripts.

## Full real-run order

1. [CP2 benchmark notebook](https://colab.research.google.com/github/jeevithrao/ML_AL_MC/blob/feat/real-soundscape-active-learning/notebooks/07_soundscape_benchmark.ipynb): attach original Kaggle audio and existing teacher checkpoint; save `benchmark_report.json` and decide budget from actual throughput.
2. [CP1 soundscape pipeline](SOUNDSCAPE_AL.md): run the ten-recording smoke test first, then inference of all selected/all pool recordings if feasible. Keep the predictions in persistent storage. Do not overwrite a different checkpoint cache.
3. [CP3 BirdNET labeling](BIRDNET_LABELING.md): benchmark one original file with BirdNET 3.0 before committing full-pool compute; generate independent detections, align to CP1 windows, export consensus report. No prediction is human-verified truth.
4. [CP4 adaptation](ADAPTATION.md): preserve the committed focal split and original mel bank. Run a small smoke test, then matched control/adaptation training; keep the teacher selection manifest for every round. Actual improvement needs independent field evaluation. Repeat CP1/CP3/CP4 only if results justify it.
5. [CP5 distillation/evaluation](DISTILLATION_EVALUATION.md): train lightweight student, freeze candidate, run one final held-out comparison. Explicit unknown labels remain masked. Preserve independent field holdout. Focal-only metrics cannot establish field accuracy.
6. Run CP6 commands above on the approved-to-test candidate. Stop before live promotion.

Run data and training work in a GPU notebook or locally using the RTX 2050 and small batches; Python ONNX export can run on CPU. Do not push BirdCLEF dataset or private checkpoint files into GitHub, and do not share API credentials. Large storage and GPU quota may be the actual bottleneck, so use CP2 measured throughput rather than promising the original two-day deadline without evidence.

Synthetic unit tests: `python -m unittest discover -s tests -p 'test_candidate_staging.py' -v`.
