"""One reproducible teacher-adaptation round with a matched supervised-only control.
Run additional rounds only with new CP1 predictions and CP3 consensus from the chosen teacher.
"""
import argparse
from collections import Counter, defaultdict, deque
import json
from pathlib import Path
import os
import time
import numpy as np
from soundscape_pool import atomic_json, digest


def select_candidates(candidates, budget, max_per_recording=4, strategy='balanced', seed=42):
    """Candidates: (recording, row, positive class indices, minimum positive weight)."""
    if budget<1 or max_per_recording<1 or strategy not in ('balanced','random'): raise ValueError('invalid selection settings')
    rng=np.random.default_rng(seed)
    order=rng.permutation(len(candidates)); values=[candidates[i] for i in order]
    if strategy=='balanced':
        counts=Counter(c for _,_,cs,_ in values for c in cs)
        by_class=defaultdict(list)
        for r in values:
            # Assign multilabel windows to their least common positive class once.
            by_class[min(r[2],key=lambda c:(counts[c],c))].append(r)
        buckets=[deque(sorted(by_class[c],key=lambda r:-r[3])) for c in sorted(by_class,key=lambda c:(counts[c],c))]
        values=[]
        while buckets:
            values.extend(b.popleft() for b in buckets)
            buckets=[b for b in buckets if b]
    chosen=[]; limits=Counter()
    for r in values:
        if limits[r[0]]>=max_per_recording: continue
        chosen.append(r);limits[r[0]]+=1
        if len(chosen)==budget: break
    return chosen


def validate_weak(target, known, weight):
    target,known,weight=np.asarray(target),np.asarray(known),np.asarray(weight)
    if target.ndim!=2 or target.shape!=known.shape or target.shape!=weight.shape: raise ValueError('wrong weak label shape')
    if not np.isin(target,[0,1]).all() or not np.isin(known,[0,1]).all() or not np.isfinite(weight).all(): raise ValueError('invalid weak labels')
    known=known.astype(bool)
    if not np.array_equal(target.astype(bool),known): raise ValueError('CP3 only supports known positives, never inferred negatives')
    if np.any(weight[~known]!=0) or np.any(weight[known]<=0) or np.any(weight>1): raise ValueError('invalid weights')
    return known


def inventory(consensus, classes):
    files={}; candidates=[]
    for p in sorted((Path(consensus)/'labels').glob('*.npz')):
        with np.load(p,allow_pickle=False) as z:
            rid=str(z['relative']); starts=z['start_s']; target=z['target']; mask=validate_weak(target,z['known'],z['weight']); weights=z['weight']
            if target.shape != (len(starts),len(classes)) or not np.isfinite(starts).all() or np.any(starts<0): raise ValueError('invalid class/window shape')
            if rid in files: raise ValueError('duplicate recording in consensus')
            files[rid]=p
            for i in np.flatnonzero(mask.any(1)):
                pos=tuple(np.flatnonzero(mask[i]).tolist()); candidates.append((rid,int(i),pos,float(weights[i,list(pos)].min())))
    return files,candidates


def masked_bce(logits, targets, weights):
    import torch.nn.functional as F
    # Divide by the number of accepted labels, not the sum of confidence: low confidence
    # keeps its lower contribution. Zero-weight entries have exactly zero gradient.
    losses=F.binary_cross_entropy_with_logits(logits.float(),targets.float(),reduction='none')
    return (losses*weights.float()).sum()/(weights>0).sum().clamp_min(1)


def safe_audio_path(root,rid):
    root=Path(root).resolve(); path=(root/rid).resolve()
    if root.name!='unlabeled_soundscapes' or not path.is_relative_to(root) or not path.is_file(): raise ValueError('Invalid unlabeled soundscape: '+rid)
    return path


def materialize(pool, labels, chosen, classes):
    import librosa, soundfile as sf
    from audio_config import SR, CHUNK_SEC, N_FFT, HOP, N_MELS, FMIN, FMAX, TOP_DB
    samples=SR*CHUNK_SEC; frames=1+samples//HOP
    x=np.empty((len(chosen),N_MELS,frames),np.float16); y=np.empty((len(chosen),len(classes)),np.float32); w=np.empty_like(y)
    groups=defaultdict(list); selected=[]
    for i,r in enumerate(chosen): groups[r[0]].append((i,r[1]))
    # Read a recording once, then extract all selected windows exactly as CP1 did.
    for rid,items in groups.items():
        audio,sr=sf.read(safe_audio_path(pool,rid),dtype='float32',always_2d=True); audio=audio.mean(1)
        if sr!=SR: audio=librosa.resample(audio,orig_sr=sr,target_sr=SR)
        with np.load(labels[rid],allow_pickle=False) as z:
            starts=z['start_s']; target=z['target']; weight=z['weight']
            for i,row in items:
                offset=int(round(float(starts[row])*SR)); window=audio[offset:offset+samples]
                if not len(window): raise ValueError('window no longer exists: '+rid)
                window=np.pad(window,(0,samples-len(window)))
                m=librosa.feature.melspectrogram(y=window,sr=SR,n_fft=N_FFT,hop_length=HOP,n_mels=N_MELS,fmin=FMIN,fmax=FMAX,power=2.0)
                x[i]=librosa.power_to_db(m,ref=np.max,top_db=TOP_DB).astype(np.float16);y[i]=target[row];w[i]=weight[row]
                selected.append({'recording':rid,'start_s':float(starts[row]),'species':[classes[j] for j in np.flatnonzero(target[row])]})
    return x,y,w,selected


def focal_data(index, mels, classes):
    import pandas as pd
    from data_utils import build_targets
    idx=pd.read_csv(index); mm=np.load(mels,mmap_mode='r'); y=build_targets(idx,classes)
    if mm.shape!=(len(idx),128,313): raise ValueError('focal mel array does not match committed chunk index and shape')
    if not set(idx.split.unique())<={'train','val','test'}: raise ValueError('unexpected split')
    rows={s:np.flatnonzero(idx.split.values==s) for s in ('train','val','test')}
    if not all(map(len,rows.values())): raise ValueError('empty focal split')
    if idx.groupby('filename').split.nunique().max()!=1: raise ValueError('recording leakage between focal splits')
    return mm,y,rows


def evaluate(model,mm,y,rows,batch,device):
    import torch
    from metrics import macro_auc
    model.eval(); probs=[]
    with torch.inference_mode():
        for i in range(0,len(rows),batch):
            x=torch.as_tensor(np.array(mm[rows[i:i+batch]],dtype=np.float32),device=device)
            logits=model(((x+40)/40).unsqueeze(1));probs.append(torch.sigmoid(logits.float()).cpu().numpy())
    v,n=macro_auc(y[rows],np.concatenate(probs));return {'macro_auc':float(v),'scored_classes':n}


def save_atomic(obj,path):
    import torch
    tmp=Path(path).with_suffix('.tmp');torch.save(obj,tmp);os.replace(tmp,path)


def train_arm(a, name, mm, y, rows, weak, classes, out, config):
    import torch
    import torch.nn.functional as F
    from model import make_model
    device=torch.device(a.device); amp=device.type=='cuda'
    model=make_model('efficientnet_b0',len(classes),pretrained=False)
    state=torch.load(a.checkpoint,map_location='cpu',weights_only=True);model.load_state_dict(state['model'] if 'model' in state else state);model.to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.01); scaler=torch.amp.GradScaler('cuda',enabled=amp)
    last=out/(name+'_last.pt'); best_path=out/(name+'_best.pt'); hist=[]; best=-1.; start=0
    if last.exists():
        if not a.resume: raise ValueError('Existing checkpoint; use --resume or a fresh output directory')
        ck=torch.load(last,map_location=device,weights_only=True)
        if ck['config']!=config: raise ValueError('Resume configuration mismatch')
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);scaler.load_state_dict(ck['scaler']);hist=ck['history'];best=ck['best'];start=ck['epoch']+1
    for epoch in range(start,a.epochs):
        # Deterministic, matched focal order across both arms; separate weak sampler.
        torch.manual_seed(a.seed+epoch);rng=np.random.default_rng(a.seed+epoch);wrng=np.random.default_rng(a.seed+epoch+10000)
        order=rng.permutation(rows['train']);steps=min(a.steps,len(order)//a.batch)
        if steps<1: raise ValueError('focal batch too large')
        model.train();s_total=w_total=0.;t=time.monotonic()
        for step in range(steps):
            ids=order[step*a.batch:(step+1)*a.batch]; x=torch.as_tensor(np.array(mm[ids],dtype=np.float32),device=device);target=torch.as_tensor(y[ids],device=device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp): logits=model(((x+40)/40).unsqueeze(1))
            supervised=F.binary_cross_entropy_with_logits(logits.float(),target);scaler.scale(supervised).backward();s_total+=float(supervised.detach())
            # Separate backward keeps activation memory near one batch, not two.
            if name=='adapted':
                wx,wy,ww=weak; ids=wrng.choice(len(wx),size=a.batch,replace=len(wx)<a.batch)
                xx=torch.as_tensor(wx[ids].astype(np.float32),device=device);yy=torch.as_tensor(wy[ids],device=device);weight=torch.as_tensor(ww[ids],device=device)
                with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp): z=model(((xx+40)/40).unsqueeze(1))
                loss=masked_bce(z,yy,weight);scaler.scale(a.weak_weight*loss).backward();w_total+=float(loss.detach())
            scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),5.0);scaler.step(opt);scaler.update()
        val=evaluate(model,mm,y,rows['val'],a.batch,device);score=val['macro_auc']
        if not np.isfinite(score): raise ValueError('non-finite validation AUC')
        hist.append({'epoch':epoch+1,'supervised_loss':s_total/steps,'weak_loss':w_total/steps if name=='adapted' else None,'validation':val,'seconds':time.monotonic()-t});print(name,hist[-1],flush=True)
        if score>best: best=score;save_atomic(model.state_dict(),best_path)
        save_atomic({'model':model.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'history':hist,'best':best,'epoch':epoch,'config':config},last)
    return {'best_focal_val_auc':best,'history':hist,'checkpoint':best_path.name}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--pool',required=True);p.add_argument('--consensus',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--focal-mels',required=True);p.add_argument('--index',default='results/chunk_index.csv');p.add_argument('--classes',default='results/classes.json');p.add_argument('--out',required=True);p.add_argument('--round',type=int,default=1);p.add_argument('--budget',type=int,default=2048);p.add_argument('--max-per-recording',type=int,default=4);p.add_argument('--strategy',choices=['balanced','random'],default='balanced');p.add_argument('--device',default='cuda');p.add_argument('--batch',type=int,default=8);p.add_argument('--epochs',type=int,default=2);p.add_argument('--steps',type=int,default=300);p.add_argument('--lr',type=float,default=1e-4);p.add_argument('--weak-weight',type=float,default=.2);p.add_argument('--seed',type=int,default=42);p.add_argument('--resume',action='store_true');a=p.parse_args()
    if min(a.batch,a.epochs,a.steps,a.budget,a.max_per_recording,a.round)<1 or not 0<a.weak_weight<=1 or a.lr<=0: p.error('invalid settings')
    import torch
    from model import make_model
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);classes=json.loads(Path(a.classes).read_text());report_path=Path(a.consensus)/'consensus_report.json';report=json.loads(report_path.read_text());teacher_hash=digest(a.checkpoint)
    if report.get('classes')!=classes or report['teacher_manifest']['signature']['checkpoint_sha256']!=teacher_hash: raise ValueError('Consensus was not generated with this exact teacher and class order; regenerate CP1/CP3 for next round')
    if Path(report['teacher_manifest']['pool_root']).resolve()!=Path(a.pool).resolve(): raise ValueError('Consensus pool mismatch')
    device=torch.device(a.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('No CUDA GPU')
    mm,y,rows=focal_data(a.index,a.focal_mels,classes);label_files,candidates=inventory(a.consensus,classes)
    chosen=select_candidates(candidates,a.budget,a.max_per_recording,a.strategy,a.seed)
    if not chosen: raise ValueError('No consensus-positive windows. Do not train with fabricated labels.')
    config={k:v for k,v in vars(a).items() if k!='resume'};config.update({'teacher_sha256':teacher_hash,'consensus_report_sha256':digest(report_path),'focal_index_sha256':digest(a.index)})
    mel_stat=Path(a.focal_mels).stat();config['focal_mels_stamp']=[mel_stat.st_size,mel_stat.st_mtime_ns]
    config['selected_label_hashes']={rid:digest(label_files[rid]) for rid in sorted({r[0] for r in chosen})}
    config['selected_audio_stamps']={}
    for rid in config['selected_label_hashes']:
        st=safe_audio_path(a.pool,rid).stat();config['selected_audio_stamps'][rid]=[st.st_size,st.st_mtime_ns]
    if (out/'config.json').exists() and (not a.resume or json.loads((out/'config.json').read_text())!=config): raise ValueError('Output exists or configuration changed')
    atomic_json(out/'config.json',config);print(f'Materializing {len(chosen)} selected windows',flush=True)
    wx,wy,ww,selection=materialize(a.pool,label_files,chosen,classes);atomic_json(out/'selection.json',selection)
    original=make_model('efficientnet_b0',len(classes),pretrained=False);state=torch.load(a.checkpoint,map_location='cpu',weights_only=True);original.load_state_dict(state['model'] if 'model' in state else state);original.to(device)
    baseline=evaluate(original,mm,y,rows['val'],a.batch,device);del original,state
    control=train_arm(a,'control',mm,y,rows,None,classes,out,config)
    adapted=train_arm(a,'adapted',mm,y,rows,(wx,wy,ww),classes,out,config)
    result={'round':a.round,'baseline_focal_validation':baseline,'matched_control':control,'adapted':adapted,'selected_windows':len(chosen),'selected_recordings':len({r[0] for r in chosen}),'available_consensus_windows':len(candidates),'target_domain_evaluation':'missing; no claims of improvement or automatic promotion','test_split_used':False,'focal_auc_difference_vs_control':adapted['best_focal_val_auc']-control['best_focal_val_auc']}
    atomic_json(out/'adaptation_report.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__': main()
