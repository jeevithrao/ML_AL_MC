"""Provisional candidates and uncertainty-ranked review queue, never ground-truth labels."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def review_candidates(probabilities, rms, threshold=.9, silence_rms=1e-4):
    p = np.asarray(probabilities, dtype=np.float64)
    rms = np.asarray(rms)
    if p.ndim != 2 or not p.shape[1] or rms.shape != (len(p),): raise ValueError('shape mismatch')
    # Multi-label entropy, concentrated on the most uncertain species rather than
    # diluted by 182 mostly negative classes. No top-1 vs top-2 exclusivity assumption.
    q = np.clip(p, 1e-7, 1-1e-7)
    entropy = -(q*np.log2(q)+(1-q)*np.log2(1-q))
    k = min(5, p.shape[1]); uncertainty = np.partition(entropy, -k, axis=1)[:, -k:].mean(1)
    valid = rms >= silence_rms
    return (p >= threshold) & valid[:,None], np.where(valid, uncertainty, -1.)


def build_queue(cache, out, budget=200, threshold=.9, silence_rms=1e-4):
    cache, out = Path(cache), Path(out); out.mkdir(parents=True, exist_ok=True)
    classes = json.loads((cache/'manifest.json').read_text())['classes']
    counts = np.zeros(len(classes), dtype=np.int64); candidates=[]
    summary = dict(recordings=0, windows=0, candidate_positive_windows=0, near_silent_windows=0)
    with (out/'window_candidates.csv').open('w', newline='') as f:
        fields=['recording','start_s','end_s','rms','status','candidate_species','top_species','top_score','uncertainty']
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
        for path in sorted((cache/'predictions').glob('*.npz')):
            with np.load(path,allow_pickle=False) as z:
                name=str(z['relative']); starts=z['start_s']; p=z['probabilities']; rms=z['rms']
            mask,u=review_candidates(p,rms,threshold,silence_rms); counts+=mask.sum(0)
            summary['recordings']+=1; summary['windows']+=len(p); summary['candidate_positive_windows']+=int(mask.any(1).sum()); summary['near_silent_windows']+=int((u<0).sum())
            top=p.argmax(1); record=[]
            for i in range(len(p)):
                status='near_silent' if u[i]<0 else ('provisional' if mask[i].any() else 'review_needed')
                row=dict(recording=name,start_s=float(starts[i]),end_s=float(starts[i]+5),rms=float(rms[i]),status=status,
                         candidate_species=';'.join(classes[c] for c in np.flatnonzero(mask[i])),top_species=classes[top[i]],top_score=float(p[i,top[i]]),uncertainty=float(u[i]))
                writer.writerow(row)
                if u[i]>=0: record.append(row)
            if record: candidates.append(max(record,key=lambda r:r['uncertainty']))
    # One window per recording initially; round-robin predicted species limits duplicates.
    buckets={}
    for r in sorted(candidates,key=lambda r:(-r['uncertainty'],r['recording'])): buckets.setdefault(r['top_species'],[]).append(r)
    queue=[]
    while buckets and len(queue)<budget:
        for species in list(buckets):
            if len(queue)>=budget: break
            queue.append(buckets[species].pop(0))
            if not buckets[species]: del buckets[species]
    with (out/'review_queue.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields+['verified_species','annotation_source']);writer.writeheader();writer.writerows(queue)
    summary.update(threshold=threshold,silence_rms=silence_rms,review_queue_size=len(queue),candidate_counts=dict(zip(classes,map(int,counts))),unverified_predictions=True)
    (out/'review_summary.json').write_text(json.dumps(summary,indent=2))
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',required=True);p.add_argument('--out',required=True);p.add_argument('--budget',type=int,default=200);p.add_argument('--threshold',type=float,default=.9);p.add_argument('--silence-rms',type=float,default=1e-4);a=p.parse_args()
    if a.budget<1 or not 0<a.threshold<1 or a.silence_rms<0: p.error('invalid budget or threshold')
    print(json.dumps(build_queue(a.cache,a.out,a.budget,a.threshold,a.silence_rms),indent=2))
