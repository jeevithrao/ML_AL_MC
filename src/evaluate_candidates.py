"""One final held-out comparison of the four BirdCLEF model checkpoints.
Human-supplied field labels are optional but required for a target-domain accuracy claim.
"""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path, PurePosixPath
import time
import numpy as np
from soundscape_pool import atomic_json, digest
from adapt_soundscapes import focal_data
from distill_adapted import load_model


def masked_metrics(y, scores, known, classes, threshold=.5):
    from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
    y=np.asarray(y);scores=np.asarray(scores);known=np.asarray(known,dtype=bool)
    if y.shape!=scores.shape or y.shape!=known.shape or y.ndim!=2 or y.shape[1]!=len(classes):raise ValueError('metric shape mismatch')
    if not np.isin(y[known],[0,1]).all() or not np.isfinite(scores).all() or np.any((scores<0)|(scores>1)):raise ValueError('invalid labels or probabilities')
    per={}
    for j,c in enumerate(classes):
        mask=known[:,j];truth=y[mask,j];p=scores[mask,j];pos=int(truth.sum());neg=int(len(truth)-pos)
        result={'positive':pos,'negative':neg,'auc':None,'ap':None,'f1':None}
        if pos and neg:
            result.update(auc=float(roc_auc_score(truth,p)),ap=float(average_precision_score(truth,p)),f1=float(f1_score(truth,p>=threshold,zero_division=0)))
        per[c]=result
    valid=[r for r in per.values() if r['auc'] is not None]
    return {'windows':len(y),'known_labels':int(known.sum()),'scored_classes':len(valid),'threshold':threshold,
            'macro_auc':float(np.mean([r['auc'] for r in valid])) if valid else None,
            'macro_ap':float(np.mean([r['ap'] for r in valid])) if valid else None,
            'macro_f1':float(np.mean([r['f1'] for r in valid])) if valid else None,'per_class':per}


def verified_labels(path,classes,used_selections):
    """Explicit positive/negative annotations only. All omitted labels stay unknown."""
    used=set();used_basenames=set()
    for p in used_selections:
        for row in json.loads(Path(p).read_text()):
            name=PurePosixPath(row['recording']).as_posix();used.add(name);used_basenames.add(PurePosixPath(name).name)
    cid={c:i for i,c in enumerate(classes)}; groups={}
    with open(path,newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f)
        required={'recording','start_s','species','label','annotator'}
        if not required<=set(reader.fieldnames or []):raise ValueError('field CSV needs '+', '.join(sorted(required)))
        for row in reader:
            raw=row['recording'].strip().replace('\\','/');rid=PurePosixPath(raw)
            if rid.is_absolute() or '..' in rid.parts or ':' in raw or not rid.parts:raise ValueError('field recording must have a safe relative path')
            name=rid.as_posix()
            if name in used or rid.name in used_basenames:raise ValueError('field evaluation overlaps a training recording: '+name)
            s=float(row['start_s']);label=row['label'].strip();code=row['species'].strip()
            if not np.isfinite(s) or s<0 or not np.isclose(s/5,round(s/5),rtol=0,atol=1e-6) or label not in ('0','1') or code not in cid or not row['annotator'].strip():raise ValueError('invalid or unverified field label')
            key=(name,s);target,known=groups.setdefault(key,(np.zeros(len(classes),np.uint8),np.zeros(len(classes),bool)));j=cid[code]
            if known[j] and target[j]!=int(label):raise ValueError('conflicting verified labels')
            known[j]=True;target[j]=int(label)
    if not groups:raise ValueError('empty field annotation set')
    keys=sorted(groups);return keys,np.stack([groups[k][0] for k in keys]),np.stack([groups[k][1] for k in keys])


def field_mels(root,keys):
    import soundfile as sf, librosa
    from audio_config import SR,CHUNK_SEC,N_FFT,HOP,N_MELS,FMIN,FMAX,TOP_DB
    root=Path(root).resolve();length=SR*CHUNK_SEC;groups=defaultdict(list)
    for i,(rid,start) in enumerate(keys):groups[rid].append((i,start))
    mels=np.empty((len(keys),N_MELS,1+length//HOP),np.float16)
    for rid,items in groups.items():
        path=(root/rid).resolve()
        if not path.is_relative_to(root) or not path.is_file():raise ValueError('invalid field path: '+rid)
        audio,sr=sf.read(path,dtype='float32',always_2d=True);audio=audio.mean(1)
        if sr!=SR:audio=librosa.resample(audio,orig_sr=sr,target_sr=SR)
        for i,start in items:
            offset=int(round(start*SR));w=audio[offset:offset+length]
            if not len(w):raise ValueError('empty annotated window: '+rid)
            w=np.pad(w,(0,length-len(w)));m=librosa.feature.melspectrogram(y=w,sr=SR,n_fft=N_FFT,hop_length=HOP,n_mels=N_MELS,fmin=FMIN,fmax=FMAX,power=2.)
            mels[i]=librosa.power_to_db(m,ref=np.max,top_db=TOP_DB).astype(np.float16)
    return mels


def predict(model,mels,rows,batch,device):
    import torch
    model.eval();p=[]
    with torch.inference_mode():
        for i in range(0,len(rows),batch):
            x=torch.as_tensor(np.array(mels[rows[i:i+batch]],dtype=np.float32),device=device)
            p.append(torch.sigmoid(model(((x+40)/40).unsqueeze(1)).float()).cpu().numpy())
    return np.concatenate(p)


def profile(model,path,threads):
    import torch
    model.cpu().eval();torch.set_num_threads(threads);x=torch.zeros(1,1,128,313)
    with torch.inference_mode():
        for _ in range(10):model(x)
        times=[]
        for _ in range(30):
            t=time.perf_counter();model(x);times.append((time.perf_counter()-t)*1000)
    return {'parameters':sum(p.numel() for p in model.parameters()),'checkpoint_bytes':Path(path).stat().st_size,'cpu_model_forward_ms_median':float(np.median(times)),'cpu_threads':threads,'batch':1,'runs':30,'excludes_audio_preprocessing':True}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--old-teacher',required=True);p.add_argument('--old-student',required=True);p.add_argument('--adapted-teacher',required=True);p.add_argument('--new-student',required=True);p.add_argument('--focal-mels',required=True);p.add_argument('--index',default='results/chunk_index.csv');p.add_argument('--classes',default='results/classes.json');p.add_argument('--out',required=True);p.add_argument('--device',default='cuda');p.add_argument('--batch',type=int,default=8);p.add_argument('--cpu-threads',type=int,default=2);p.add_argument('--field-root');p.add_argument('--field-labels');p.add_argument('--used-selection',action='append',default=[]);a=p.parse_args()
    if min(a.batch,a.cpu_threads)<1:p.error('invalid batch or threads')
    if bool(a.field_root)!=bool(a.field_labels) or (a.field_labels and not a.used_selection):p.error('field evaluation requires root, labels and ALL CP4 selection files')
    import torch
    device=torch.device(a.device);classes=json.loads(Path(a.classes).read_text());mm,y,rows=focal_data(a.index,a.focal_mels,classes)
    field=None
    if a.field_labels:
        keys,fy,fknown=verified_labels(a.field_labels,classes,a.used_selection)
        import pandas as pd
        focal_names={PurePosixPath(str(x).replace('\\','/')).name for x in pd.read_csv(a.index).filename}
        if any(PurePosixPath(rid).name in focal_names for rid,_ in keys):raise ValueError('field evaluation overlaps focal data')
        field=(field_mels(a.field_root,keys),fy,fknown)
    checkpoints={'original_teacher':(a.old_teacher,'efficientnet_b0'),'original_student':(a.old_student,'mobilenetv3_small_100'),'adapted_teacher':(a.adapted_teacher,'efficientnet_b0'),'new_student':(a.new_student,'mobilenetv3_small_100')}
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if (out/'evaluation_report.json').exists():raise ValueError('evaluation output already exists; preserve final test report')
    report={'protocol':'final once-only comparison; do not tune on test','field_annotation_source':'user-supplied explicit human annotations (not independently verified by code)' if field else 'no field labels; no field accuracy claim','field_annotation_sha256':digest(a.field_labels) if field else None,'models':{}}
    # Rare-species subset is defined from training positive-window support, never test frequencies.
    counts=y[rows['train']].sum(0);rare=set(np.array(classes)[counts<=np.quantile(counts,.25)].tolist());report['rare_classes_from_focal_train']=sorted(rare)
    for name,(path,backbone) in checkpoints.items():
        model=load_model(path,backbone,classes,device);r={'checkpoint_sha256':digest(path)}
        for split in ('val','test'):
            yy=y[rows[split]];r['focal_'+split]=masked_metrics(yy,predict(model,mm,rows[split],a.batch,device),np.ones_like(yy,dtype=bool),classes)
        if field:
            fm,fy,fknown=field;r['field']=masked_metrics(fy,predict(model,fm,np.arange(len(fm)),a.batch,device),fknown,classes)
        for split in ('focal_val','focal_test','field'):
            if split in r:
                aucs=[v['auc'] for c,v in r[split]['per_class'].items() if c in rare and v['auc'] is not None];r[split]['rare_macro_auc']=float(np.mean(aucs)) if aucs else None;r[split]['rare_scored_classes']=len(aucs)
        r['efficiency']=profile(model,path,a.cpu_threads);report['models'][name]=r;del model
        print(name,{k: v['macro_auc'] for k,v in r.items() if isinstance(v,dict) and 'macro_auc' in v},flush=True)
    atomic_json(out/'evaluation_report.json',report)
    # Explicitly no automatic promotion; human test validity and acceptable tradeoffs must be checked.
    print('Saved comparison; candidate is NOT automatically promoted.')

if __name__=='__main__':main()
