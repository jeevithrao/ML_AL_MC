"""Resumable, recording-grouped inference for the genuinely unlabeled pool.

Predictions are not annotations. No test soundscape is accepted by this runner.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np

EXTENSIONS = {'.ogg', '.wav', '.flac'}


def discover(root):
    root = Path(root).resolve()
    if root.name != 'unlabeled_soundscapes':
        raise ValueError('Point --pool at the BirdCLEF unlabeled_soundscapes directory, not test data')
    files = sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not files:
        raise ValueError(f'No audio found in {root}')
    return root, files


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def cache_path(out, relative):
    return Path(out) / 'predictions' / (hashlib.sha256(relative.encode()).hexdigest() + '.npz')


def atomic_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def run_pool(root, files, out, classes, signature, scorer, limit=None):
    """One atomic cache per source recording. A failed file is reported, never omitted silently."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    manifest = out / 'manifest.json'
    config = {'signature': signature, 'classes': list(classes), 'pool_root': str(root)}
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError('Cache configuration changed; choose a new output directory')
    atomic_json(manifest, config)
    report = {'total_recordings': len(files), 'selected_recordings': len(files if limit is None else files[:limit]), 'completed': 0, 'cached': 0, 'windows': 0, 'failed': []}
    start = time.monotonic()
    for path in files if limit is None else files[:limit]:
        rel = path.relative_to(root).as_posix(); dst = cache_path(out, rel)
        stamp = [path.stat().st_size, path.stat().st_mtime_ns]
        try:
            if dst.exists():
                with np.load(dst, allow_pickle=False) as z:
                    if z['stamp'].tolist() == stamp and str(z['relative']) == rel:
                        report['cached'] += 1; report['windows'] += len(z['start_s']); continue
            starts, rms, probs = scorer(path)
            starts, rms, probs = np.asarray(starts), np.asarray(rms), np.asarray(probs)
            if (probs.shape != (len(starts), len(classes)) or rms.shape != starts.shape or not len(starts)
                    or not np.isfinite(probs).all() or not np.isfinite(rms).all() or np.any((probs < 0) | (probs > 1))):
                raise ValueError('Invalid prediction shapes or values')
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix('.tmp.npz')
            np.savez_compressed(tmp, relative=rel, stamp=np.asarray(stamp, dtype=np.int64), start_s=starts,
                                rms=rms.astype(np.float32), probabilities=probs.astype(np.float32))
            os.replace(tmp, dst)
            report['completed'] += 1; report['windows'] += len(starts)
        except Exception as exc:
            report['failed'].append({'file': rel, 'error': str(exc)})
        done = report['completed'] + report['cached'] + len(report['failed'])
        if done % 25 == 0:
            print(f'{done}/{report["selected_recordings"]} recordings', flush=True)
    report['seconds'] = round(time.monotonic() - start, 2)
    atomic_json(out / 'run_report.json', report)
    return report


def make_scorer(checkpoint, classes, backbone, device, batch):
    import librosa
    import soundfile as sf
    import torch
    from model import make_model
    from audio_config import SR, CHUNK_SEC, N_FFT, HOP, N_MELS, FMIN, FMAX, TOP_DB
    net = make_model(backbone, n_classes=len(classes), pretrained=False)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    net.load_state_dict(state['model'] if 'model' in state else state)
    net.to(device).eval()
    samples = SR * CHUNK_SEC
    def score(path):
        # Soundscapes use all consecutive windows, not the focal-recording loudest-3 rule.
        y, sr = sf.read(path, dtype='float32', always_2d=True)
        y = y.mean(axis=1)
        if sr != SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
        if not len(y):
            raise ValueError('Empty recording')
        starts, rms, probs, pending = [], [], [], []
        def flush():
            x = torch.from_numpy(np.stack(pending)).to(device)
            x = ((x + 40.0) / 40.0).unsqueeze(1)
            with torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.float16, enabled=device.startswith('cuda')):
                probs.append(torch.sigmoid(net(x).float()).cpu().numpy())
            pending.clear()
        for offset in range(0, len(y), samples):
            w = y[offset:offset+samples]; starts.append(offset / SR)
            rms.append(float(np.sqrt(np.mean(w.astype(np.float64)**2))))
            w = np.pad(w, (0, samples-len(w)))
            m = librosa.feature.melspectrogram(y=w, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS,
                                               fmin=FMIN, fmax=FMAX, power=2.0)
            pending.append(librosa.power_to_db(m, ref=np.max, top_db=TOP_DB).astype(np.float32))
            if len(pending) == batch: flush()
        if pending: flush()
        return np.array(starts), np.array(rms), np.concatenate(probs)
    return score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pool', required=True); p.add_argument('--checkpoint', required=True)
    p.add_argument('--classes', default='results/classes.json'); p.add_argument('--out', required=True)
    p.add_argument('--backbone', default='efficientnet_b0'); p.add_argument('--batch', type=int, default=8)
    p.add_argument('--device', default='cuda'); p.add_argument('--limit', type=int)
    a = p.parse_args()
    if a.batch < 1 or (a.limit is not None and a.limit < 1): p.error('batch and limit must be positive')
    root, files = discover(a.pool); classes = json.loads(Path(a.classes).read_text())
    if not isinstance(classes, list) or not classes or len(set(classes)) != len(classes):
        p.error('classes must be an ordered list of unique species codes')
    print(f'Discovered {len(files)} unlabeled recordings')
    signature = {'checkpoint_sha256': digest(a.checkpoint), 'backbone': a.backbone, 'pipeline_sha256': digest(__file__), 'audio_config_sha256': digest(Path(__file__).with_name('audio_config.py'))}
    report = run_pool(root, files, a.out, classes, signature, make_scorer(a.checkpoint, classes, a.backbone, a.device, a.batch), a.limit)
    print(json.dumps(report, indent=2))
    if report['failed']: raise SystemExit(1)


if __name__ == '__main__': main()
