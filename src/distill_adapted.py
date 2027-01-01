"""Transfer an explicitly selected CP4 teacher into the existing MobileNetV3 student.
Only focal validation is used for checkpoint selection. No ONNX deployment here.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from adapt_soundscapes import focal_data, evaluate, inventory, materialize, masked_bce, save_atomic
from soundscape_pool import digest, atomic_json


def resolve_selection(selection, labels, classes):
    """Reuse only the exact CP4 windows, rather than expanding the training pool."""
    from collections import defaultdict
    grouped=defaultdict(list)
    for r in selection: grouped[r['recording']].append(r)
    result=[];seen=set()
    for rid, items in grouped.items():
        if rid not in labels: raise ValueError('CP4 selection recording is absent in consensus')
        with np.load(labels[rid],allow_pickle=False) as z:
            starts=z['start_s'];target=z['target'];weight=z['weight'];known=z['known']
            for r in items:
                matches=np.flatnonzero(np.isclose(starts,float(r['start_s']),rtol=0,atol=1e-6))
                if len(matches)!=1: raise ValueError('selection window missing/ambiguous')
                i=int(matches[0]);pos=tuple(np.flatnonzero(known[i]).tolist())
                if not pos or set(r['species'])!={classes[j] for j in pos} or not np.array_equal(target[i].astype(bool),known[i].astype(bool)):
                    raise ValueError('selection changed since CP4')
                if (rid,i) in seen: raise ValueError('duplicate selection window')
                seen.add((rid,i));result.append((rid,i,pos,float(weight[i,list(pos)].min())))
    if not result: raise ValueError('empty CP4 selection')
    return result


def kd_loss(student,teacher,y,temperature=2.,alpha=.5):
    import torch
    import torch.nn.functional as F
    hard=F.binary_cross_entropy_with_logits(student.float(),y.float())
    soft=F.binary_cross_entropy_with_logits(student.float()/temperature,torch.sigmoid(teacher.detach().float()/temperature))
    return alpha*hard+(1-alpha)*temperature**2*soft


def load_model(path,name,classes,device):
    import torch
    from model import make_model
    m=make_model(name,len(classes),pretrained=False)
    state=torch.load(path,map_location='cpu',weights_only=True)
    m.load_state_dict(state['model'] if 'model' in state else state)
    return m.to(device)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--adaptation',required=True);p.add_argument('--consensus',required=True);p.add_argument('--pool',required=True);p.add_argument('--old-student',required=True);p.add_argument('--focal-mels',required=True);p.add_argument('--index',default='results/chunk_index.csv');p.add_argument('--classes',default='results/classes.json');p.add_argument('--out',required=True);p.add_argument('--batch',type=int,default=8);p.add_argument('--epochs',type=int,default=2);p.add_argument('--steps',type=int,default=300);p.add_argument('--lr',type=float,default=1e-4);p.add_argument('--temperature',type=float,default=2.);p.add_argument('--alpha',type=float,default=.5);p.add_argument('--weak-weight',type=float,default=.2);p.add_argument('--seed',type=int,default=42);p.add_argument('--device',default='cuda');p.add_argument('--resume',action='store_true');a=p.parse_args()
    if min(a.batch,a.epochs,a.steps)<1 or a.lr<=0 or a.temperature<=0 or not 0<=a.alpha<=1 or not 0<a.weak_weight<=1: p.error('invalid settings')
    import torch
    import torch.nn.functional as F
    torch.manual_seed(a.seed)
    device=torch.device(a.device);amp=device.type=='cuda';out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if amp and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    adapt=Path(a.adaptation); report=json.loads((adapt/'adaptation_report.json').read_text()); old_config=json.loads((adapt/'config.json').read_text()); chosen_file=adapt/'selection.json'; teacher_file=adapt/'adapted_best.pt'
    if report['adapted']['checkpoint']!='adapted_best.pt': raise ValueError('unexpected CP4 candidate path')
    consensus_report=Path(a.consensus)/'consensus_report.json';crep=json.loads(consensus_report.read_text());classes=json.loads(Path(a.classes).read_text())
    if crep['classes']!=classes or old_config['consensus_report_sha256']!=digest(consensus_report) or Path(crep['teacher_manifest']['pool_root']).resolve()!=Path(a.pool).resolve(): raise ValueError('CP4/CP3 input mismatch')
    if old_config['focal_index_sha256']!=digest(a.index): raise ValueError('focal data index changed')
    stat=Path(a.focal_mels).stat()
    if old_config['focal_mels_stamp']!=[stat.st_size,stat.st_mtime_ns]: raise ValueError('focal mel bank differs from CP4; use the original bank')
    labels,_=inventory(a.consensus,classes);chosen=resolve_selection(json.loads(chosen_file.read_text()),labels,classes)
    for rid in {r[0] for r in chosen}:
        if old_config['selected_label_hashes'].get(rid)!=digest(labels[rid]): raise ValueError('selected consensus changed')
        stat=(Path(a.pool)/rid).stat()
        if old_config['selected_audio_stamps'].get(rid)!=[stat.st_size,stat.st_mtime_ns]: raise ValueError('selected audio changed')
    config={k:v for k,v in vars(a).items() if k!='resume'};config.update(teacher_sha256=digest(teacher_file),old_student_sha256=digest(a.old_student),cp4_config_sha256=digest(adapt/'config.json'),selection_sha256=digest(chosen_file),consensus_sha256=digest(consensus_report),classes=classes)
    if (out/'config.json').exists() and (not a.resume or json.loads((out/'config.json').read_text())!=config): raise ValueError('output exists or resume config mismatch')
    atomic_json(out/'config.json',config)
    mm,y,rows=focal_data(a.index,a.focal_mels,classes);wx,wy,ww,_=materialize(a.pool,labels,chosen,classes)
    teacher=load_model(teacher_file,'efficientnet_b0',classes,device).eval();teacher.requires_grad_(False)
    student=load_model(a.old_student,'mobilenetv3_small_100',classes,device)
    opt=torch.optim.AdamW(student.parameters(),lr=a.lr,weight_decay=.01);scaler=torch.amp.GradScaler('cuda',enabled=amp)
    last=out/'student_last.pt';best_path=out/'student_best.pt';best=-1.;hist=[];start=0
    if last.exists():
        ck=torch.load(last,map_location=device,weights_only=True)
        if ck['config']!=config:raise ValueError('checkpoint configuration mismatch')
        student.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);scaler.load_state_dict(ck['scaler']);hist=ck['history'];best=ck['best'];start=ck['epoch']+1
    for epoch in range(start,a.epochs):
        torch.manual_seed(a.seed+epoch);rng=np.random.default_rng(a.seed+epoch);wrng=np.random.default_rng(a.seed+epoch+10000)
        order=rng.permutation(rows['train']);steps=min(a.steps,len(order)//a.batch)
        if steps<1:raise ValueError('batch exceeds available focal data')
        student.train();t=time.monotonic();total=weak_total=0.
        for step in range(steps):
            ids=order[step*a.batch:(step+1)*a.batch];x=torch.as_tensor(np.array(mm[ids],dtype=np.float32),device=device);x=((x+40)/40).unsqueeze(1);target=torch.as_tensor(y[ids],device=device)
            opt.zero_grad(set_to_none=True)
            with torch.no_grad(),torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):zt=teacher(x)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):zs=student(x)
            loss=kd_loss(zs,zt,target,a.temperature,a.alpha);scaler.scale(loss).backward();total+=float(loss.detach())
            ids=wrng.choice(len(wx),a.batch,replace=len(wx)<a.batch);xx=torch.as_tensor(wx[ids].astype(np.float32),device=device);xx=((xx+40)/40).unsqueeze(1);yy=torch.as_tensor(wy[ids],device=device);weight=torch.as_tensor(ww[ids],device=device)
            with torch.no_grad(),torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):zt=teacher(xx)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):zs=student(xx)
            # Only accepted positives contribute on weak windows. Unknown taxa are not negatives.
            hard=masked_bce(zs,yy,weight);soft=masked_bce(zs/a.temperature,torch.sigmoid(zt.float()/a.temperature),weight)
            weak=a.alpha*hard+(1-a.alpha)*a.temperature**2*soft
            scaler.scale(a.weak_weight*weak).backward();weak_total+=float(weak.detach())
            scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(student.parameters(),5.);scaler.step(opt);scaler.update()
        val=evaluate(student,mm,y,rows['val'],a.batch,device);score=val['macro_auc']
        if not np.isfinite(score):raise ValueError('nonfinite validation AUC')
        hist.append({'epoch':epoch+1,'focal_kd_loss':total/steps,'weak_kd_loss':weak_total/steps,'focal_validation':val,'seconds':time.monotonic()-t});print(hist[-1],flush=True)
        if score>best:best=score;save_atomic(student.state_dict(),best_path)
        save_atomic({'model':student.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'history':hist,'best':best,'epoch':epoch,'config':config},last)
    result={'candidate':'student_best.pt','candidate_sha256':digest(best_path),'best_focal_val_auc':best,'history':hist,'selected_windows':len(chosen),'test_used':False,'promotion':'not approved; independent field evaluation required'}
    atomic_json(out/'distillation_report.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
