"""Align BirdNET CSV detections to our 5-second windows; create weak labels, not truth."""
import argparse
import csv
from collections import defaultdict, Counter
import json
import math
from pathlib import Path, PurePosixPath
import os
import numpy as np
from soundscape_pool import atomic_json, digest


def normalize_name(name):
    return ' '.join(name.casefold().split())


def taxonomy(metadata, classes):
    names = defaultdict(set)
    codes = set(classes)
    with open(metadata, encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not {'primary_label','scientific_name'} <= set(reader.fieldnames or []):
            raise ValueError('Use BirdCLEF train_metadata.csv with primary_label and scientific_name')
        for row in reader:
            name = normalize_name(row['scientific_name'])
            if row['primary_label'] in codes and name:
                names[name].add(row['primary_label'])
    mapping = {name: next(iter(cs)) for name, cs in names.items() if len(cs)==1}
    return mapping, {name: sorted(cs) for name,cs in names.items() if len(cs)>1}


def recording_id(value, root):
    # Only exact paths within the original pool; never guess on basenames of nested files.
    raw = value.strip().replace('\\','/')
    root = str(root).replace('\\','/').rstrip('/')
    if raw.startswith(root+'/'): raw=raw[len(root)+1:]
    elif raw.startswith('unlabeled_soundscapes/'): raw=raw.split('/',1)[1]
    p=PurePosixPath(raw)
    if p.is_absolute() or '..' in p.parts or ':' in raw or not p.parts: return None
    return p.as_posix()


def load_detections(path, root, mapped, known_files):
    records=defaultdict(list); stats=Counter(); unmapped=Counter(); unmatched=Counter()
    with open(path,encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        required={'Start (s)','End (s)','Scientific name','Confidence','File'}
        if not required <= set(reader.fieldnames or []):
            raise ValueError('Expected BirdNET combined CSV with columns: '+', '.join(sorted(required)))
        for row in reader:
            stats['rows']+=1
            rid=recording_id(row['File'],root)
            if rid not in known_files:
                stats['unmatched_recording']+=1; unmatched[row['File']]+=1; continue
            code=mapped.get(normalize_name(row['Scientific name']))
            if not code:
                stats['unmapped_taxon']+=1; unmapped[row['Scientific name']]+=1; continue
            try:
                s,e,p=map(float,(row['Start (s)'],row['End (s)'],row['Confidence']))
                if not all(map(math.isfinite,(s,e,p))) or not (0<=s<e and 0<=p<=1): raise ValueError()
            except (ValueError,TypeError):
                stats['invalid_rows']+=1; continue
            records[rid].append((s,e,code,p)); stats['mapped_rows']+=1
    return records, dict(stats),dict(unmapped),dict(unmatched)


def align(starts, detections, classes, min_overlap=1.5):
    """NaN is no observed BirdNET detection, NOT a negative prediction."""
    scores=np.full((len(starts),len(classes)),np.nan,dtype=np.float32)
    by_code={c:i for i,c in enumerate(classes)}
    starts=np.asarray(starts,dtype=float)
    for begin,end,code,score in detections:
        if code not in by_code: continue
        overlap=np.minimum(starts+5,end)-np.maximum(starts,begin)
        rows=np.flatnonzero(overlap>=min_overlap)
        col=by_code[code]
        scores[rows,col]=np.fmax(scores[rows,col],score)
    return scores


def weak_labels(teacher, external, rms, teacher_threshold=.8, birdnet_threshold=.8, silence_rms=1e-4):
    teacher=np.asarray(teacher,dtype=np.float32); external=np.asarray(external,dtype=np.float32); rms=np.asarray(rms)
    if teacher.shape != external.shape or teacher.ndim!=2 or rms.shape!=(len(teacher),): raise ValueError('shape mismatch')
    audible=rms[:,None]>=silence_rms
    tp=(teacher>=teacher_threshold)&audible
    bp=(external>=birdnet_threshold)&audible
    agreed=tp&bp
    # Mask only jointly supported positives. Unknown labels never enter BCE as negatives.
    weight=np.where(agreed,np.minimum(teacher,np.nan_to_num(external,nan=0.0)),0).astype(np.float32)
    return agreed,weight,tp,bp


def run(a):
    cache=Path(a.cache); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((cache/'manifest.json').read_text()); classes=manifest['classes']
    cache_files={}
    for p in sorted((cache/'predictions').glob('*.npz')):
        with np.load(p,allow_pickle=False) as z: rid=str(z['relative'])
        if rid in cache_files: raise ValueError('duplicate cached recording '+rid)
        cache_files[rid]=p
    if not cache_files: raise ValueError('No CP1 predictions; run real pool inference first')
    mapping,ambiguous=taxonomy(a.metadata,classes)
    if not mapping: raise ValueError('No scientific names map to project classes')
    records,stats,unmapped,unmatched=load_detections(a.birdnet_csv,manifest['pool_root'],mapping,cache_files)
    if stats.get('mapped_rows',0)==0: raise ValueError('No BirdNET rows mapped to cached recordings and classes; check CSV paths and taxonomy')
    if stats.get('invalid_rows',0): raise ValueError('Invalid BirdNET rows; clean the input CSV before training')
    # Prevent stale output files from an earlier run from appearing as training data.
    labels=out/'labels'
    if labels.exists() and any(labels.iterdir()): raise ValueError('Output already contains labels; choose a fresh directory')
    labels.mkdir(exist_ok=True)
    counts=Counter(); class_counts=Counter(); file_counts=Counter()
    fields=['recording','start_s','status','consensus_species','teacher_only_species','birdnet_only_species']
    with (out/'window_labels.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for rid,path in cache_files.items():
            with np.load(path,allow_pickle=False) as z:
                starts=z['start_s']; rms=z['rms']; teacher=z['probabilities']
            external=align(starts,records.get(rid,[]),classes,a.min_overlap)
            agreed,weight,tp,bp=weak_labels(teacher,external,rms,a.teacher_threshold,a.birdnet_threshold,a.silence_rms)
            np.savez_compressed(labels/path.name,relative=rid,start_s=starts,target=agreed.astype(np.uint8),known=agreed,weight=weight,teacher=teacher,birdnet=external)
            for i,s in enumerate(starts):
                status='consensus_weak_positive' if agreed[i].any() else ('near_silent' if rms[i]<a.silence_rms else ('disagreement_review' if (tp[i]|bp[i]).any() else 'abstain'))
                if (tp[i]^bp[i]).any() and agreed[i].any(): status='consensus_with_disagreement'
                counts[status]+=1; file_counts[rid]+=int(agreed[i].any())
                class_counts.update(classes[j] for j in np.flatnonzero(agreed[i]))
                def codes(mask):return ';'.join(classes[j] for j in np.flatnonzero(mask))
                w.writerow(dict(recording=rid,start_s=float(s),status=status,consensus_species=codes(agreed[i]),teacher_only_species=codes(tp[i]&~bp[i]),birdnet_only_species=codes(bp[i]&~tp[i])))
    summary=dict(recordings=len(cache_files),recordings_with_consensus=sum(v>0 for v in file_counts.values()),windows=sum(counts.values()),window_status=dict(counts),positive_counts_by_class=dict(class_counts),mapped_class_count=len(set(mapping.values())),ambiguous_scientific_names=ambiguous,birdnet_rows=stats,unmapped_taxa=unmapped,unmatched_recording_paths=unmatched,source='unverified_two_model_consensus',teacher_threshold=a.teacher_threshold,birdnet_threshold=a.birdnet_threshold,min_overlap_seconds=a.min_overlap,silence_rms=a.silence_rms,classes=classes,teacher_manifest=manifest,birdnet_csv_sha256=digest(a.birdnet_csv),metadata_sha256=digest(a.metadata))
    atomic_json(out/'consensus_report.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('classes','teacher_manifest','unmapped_taxa','unmatched_recording_paths')},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',required=True);p.add_argument('--birdnet-csv',required=True);p.add_argument('--metadata',required=True);p.add_argument('--out',required=True);p.add_argument('--teacher-threshold',type=float,default=.8);p.add_argument('--birdnet-threshold',type=float,default=.8);p.add_argument('--min-overlap',type=float,default=1.5);p.add_argument('--silence-rms',type=float,default=1e-4);a=p.parse_args()
    if not (0<a.teacher_threshold<1 and 0<a.birdnet_threshold<1 and 0<a.min_overlap<=5 and a.silence_rms>=0): p.error('invalid thresholds')
    run(a)
