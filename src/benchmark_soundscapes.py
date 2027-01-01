"""Benchmark a deterministic sample of real unlabeled BirdCLEF recordings.

Run with the competition dataset and existing EfficientNet checkpoint attached.
No training or application changes. The output estimates are measured extrapolations.
"""
import argparse
import math
import random
import tempfile
import time
from pathlib import Path
import json

from soundscape_pool import discover, digest, make_scorer, run_pool, cache_path, atomic_json


def sample_paths(files, n, seed):
    if n < 1 or not files:
        raise ValueError('Need a positive sample size and nonempty pool')
    return sorted(random.Random(seed).sample(list(files), min(n, len(files))))


def estimate(windows, elapsed, total_windows, sample_files, total_files, cache_bytes):
    """Use real window counts rather than extrapolating by recording count alone."""
    if min(windows, elapsed, total_windows, sample_files, total_files) <= 0:
        raise ValueError('Cannot estimate without a successful nonempty run')
    speed = windows / elapsed
    return {'windows_per_second': speed,
            'estimated_full_pool_hours': total_windows / speed / 3600,
            'estimated_cache_gib': cache_bytes / sample_files * total_files / 1024**3}


def benchmark(args):
    import soundfile as sf
    import torch
    root, files = discover(args.pool)
    classes = json.loads(Path(args.classes).read_text())
    if not isinstance(classes, list) or not classes or len(set(classes)) != len(classes):
        raise ValueError('Invalid class order')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA not available. Enable a GPU accelerator or use --device cpu.')
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    print(f'Found {len(files)} recordings; reading audio headers...', flush=True)
    inventory=[]; bad=[]
    for f in files:
        try:
            info = sf.info(f)
            if info.frames <= 0 or info.samplerate <= 0: raise ValueError('empty or invalid audio header')
            # Resampling rounds to sample counts, so this is an approximate window inventory.
            inventory.append({'file': f.relative_to(root).as_posix(), 'seconds': info.frames/info.samplerate,
                              'windows': math.ceil(info.frames/(info.samplerate*5))})
        except Exception as exc: bad.append({'file':f.relative_to(root).as_posix(),'error':str(exc)})
    atomic_json(out/'inventory.json', {'recordings': inventory, 'header_failures':bad})
    # Do not silently exclude broken sampled files. Sample from the full discovered pool.
    selected = sample_paths(files, args.sample, args.seed)
    device_name = str(torch.cuda.get_device_name(args.device)) if args.device.startswith('cuda') else 'CPU'
    signature={'checkpoint_sha256': digest(args.checkpoint), 'backbone':'efficientnet_b0', 'benchmark_seed':args.seed}
    t=time.monotonic(); scorer=make_scorer(args.checkpoint,classes,'efficientnet_b0',args.device,args.batch)
    setup=time.monotonic()-t
    if args.device.startswith('cuda'): torch.cuda.reset_peak_memory_stats(args.device)
    print(f'Running {len(selected)} fresh recordings on {device_name}, batch={args.batch}',flush=True)
    # Unique temporary cache ensures cached results cannot masquerade as fresh timing.
    with tempfile.TemporaryDirectory(prefix='fresh-',dir=out) as temp:
        run=run_pool(root,selected,temp,classes,signature,scorer)
        size=sum(p.stat().st_size for p in (Path(temp)/'predictions').glob('*.npz'))
        summary={'device':device_name,'batch_size':args.batch,'seed':args.seed,'sampled_files':[p.relative_to(root).as_posix() for p in selected],
                 'total_recordings':len(files),'readable_headers':len(inventory),'header_failures':bad,
                 'estimated_total_windows':sum(r['windows'] for r in inventory),'setup_seconds':round(setup,3),
                 'sample_run':run,'peak_gpu_allocated_mib':round(torch.cuda.max_memory_allocated(args.device)/1024**2,1) if args.device.startswith('cuda') else None}
        if not bad and not run['failed'] and run['completed']==len(selected) and run['seconds']>0:
            summary.update(estimate(run['windows'],run['seconds'],summary['estimated_total_windows'],run['completed'],len(files),size))
        else: summary['estimate_unavailable']='Incomplete inventory or benchmark; resolve errors and rerun.'
        atomic_json(out/'benchmark_report.json',summary)
    print(json.dumps(summary,indent=2))
    if 'estimate_unavailable' in summary: raise SystemExit(1)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--pool',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--classes',default='results/classes.json');p.add_argument('--out',required=True);p.add_argument('--device',default='cuda');p.add_argument('--batch',type=int,default=8);p.add_argument('--sample',type=int,default=10);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
    if a.batch<1 or a.sample<1: p.error('batch and sample must be positive')
    benchmark(a)

if __name__=='__main__': main()
