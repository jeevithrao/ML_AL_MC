"""Export the evaluated candidate into a separate, visibly marked browser staging copy.
Never edits docs/ or deploys. Requires a CP5 student checkpoint and evaluation report.
"""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
import os
import numpy as np
from soundscape_pool import digest, atomic_json


def validate_provenance(distill, evaluation, checkpoint_sha):
    distill=Path(distill);config=json.loads((distill/'config.json').read_text());report=json.loads((distill/'distillation_report.json').read_text());ev=json.loads(Path(evaluation).read_text())
    if report.get('candidate')!='student_best.pt' or report.get('candidate_sha256')!=checkpoint_sha or ev['models']['new_student']['checkpoint_sha256']!=checkpoint_sha:
        raise ValueError('evaluated checkpoint differs from distillation candidate')
    classes=config['classes'];new=ev['models']['new_student']
    if not isinstance(classes,list) or len(classes)!=182 or len(set(classes))!=182:raise ValueError('invalid model class order')
    field=new.get('field',{});field_scored=field.get('macro_auc') is not None and field.get('scored_classes',0)>0
    return classes, {'focal_test_auc':new['focal_test']['macro_auc'],'field_eval_present':field_scored,'field_auc':field.get('macro_auc') if field_scored else None,'promotion':'staging only; human approval required'}


def safe_output(docs,out):
    docs=Path(docs).resolve();out=Path(out).resolve()
    if out==docs or out.is_relative_to(docs) or docs.is_relative_to(out) or out.exists():raise ValueError('choose a fresh output directory outside the live docs folder')
    return docs,out


def read_f32(path,expected):
    p=Path(path)
    if p.stat().st_size!=expected*4:raise ValueError('fixture has wrong byte length: '+str(p))
    arr=np.fromfile(p,dtype='<f4')
    if not np.isfinite(arr).all():raise ValueError('fixture has nonfinite values: '+str(p))
    return arr


def check_contract(docs,classes):
    data=Path(docs)/'data';cfg=json.loads((data/'config.json').read_text());expected={'sr':32000,'nFft':1024,'hop':512,'nMels':128,'nSamples':160000,'nFrames':313,'topDb':80,'padMode':'constant'}
    if any(cfg.get(k)!=v for k,v in expected.items()):raise ValueError('browser DSP configuration mismatch')
    if json.loads((data/'classes.json').read_text())!=classes or len(json.loads((data/'names.json').read_text()))!=len(classes):raise ValueError('browser class ordering differs from candidate')
    read_f32(data/'mel_fb.bin',128*513);read_f32(data/'hann.bin',1024);read_f32(data/'fixture_wave48.bin',240000)
    wave=read_f32(data/'fixture_wave.bin',160000);mel=read_f32(data/'fixture_mel_db.bin',128*313).reshape(128,313)
    return wave,mel


def banner(html):
    marker='<h1>Bird sound detector</h1>'
    if html.count(marker)!=1:raise ValueError('Unexpected application heading; review template before staging')
    return html.replace(marker,marker+'\n  <p class="warn" role="status">Research candidate — staging only; not approved for production. Detections are unverified hints.</p>',1)


def export_model(checkpoint,classes,wave,mel,stage):
    import torch, onnx, onnxruntime as ort, librosa
    from model import make_model
    from audio_config import SR,N_FFT,HOP,N_MELS,FMIN,FMAX,TOP_DB
    m=librosa.feature.melspectrogram(y=wave,sr=SR,n_fft=N_FFT,hop_length=HOP,n_mels=N_MELS,fmin=FMIN,fmax=FMAX,power=2.)
    ref_mel=librosa.power_to_db(m,ref=np.max,top_db=TOP_DB).astype(np.float32)
    mel_error=float(np.max(np.abs(ref_mel-mel)))
    if mel_error>=.05:raise ValueError(f'Existing browser fixture no longer matches Python DSP: {mel_error}')
    model=make_model('mobilenetv3_small_100',len(classes),pretrained=False)
    state=torch.load(checkpoint,map_location='cpu',weights_only=True);model.load_state_dict(state['model'] if 'model' in state else state);model.eval()
    model_file=stage/'model'/'student_fp32.onnx';model_file.parent.mkdir(exist_ok=True)
    sample=torch.from_numpy(((mel+40.)/40.).astype(np.float32)[None,None,:,:])
    torch.onnx.export(model,sample,str(model_file),input_names=['mel'],output_names=['logits'],dynamic_axes={'mel':{0:'batch'},'logits':{0:'batch'}},opset_version=17,dynamo=False)
    onnx.checker.check_model(str(model_file));session=ort.InferenceSession(str(model_file),providers=['CPUExecutionProvider'])
    if [x.name for x in session.get_inputs()]!=['mel'] or [x.name for x in session.get_outputs()]!=['logits']:raise ValueError('ONNX input/output contract mismatch')
    rng=np.random.default_rng(42);inputs=[sample,torch.from_numpy(rng.uniform(-1,1,(3,1,128,313)).astype(np.float32)),torch.full((1,1,128,313),-1.)];errs=[]
    for x in inputs:
        with torch.inference_mode():ref=model(x).numpy()
        actual=session.run(['logits'],{'mel':x.numpy()})[0]
        if actual.shape!=(len(x),len(classes)) or not np.isfinite(actual).all() or not np.isfinite(ref).all():raise ValueError('onnx output invalid')
        err=float(np.abs(actual-ref).max());errs.append(err)
        if err>=.001 or not np.array_equal(actual.argmax(1),ref.argmax(1)):raise ValueError(f'ONNX parity failed: {err}')
    # Browser self-test uses Python reference logits, not the exported ONNX output.
    with torch.inference_mode():logits=model(sample).numpy().astype('<f4')
    logits.tofile(stage/'data'/'fixture_logits.bin')
    return {'onnx_bytes':model_file.stat().st_size,'opset':17,'python_dsp_max_abs_db':mel_error,'onnx_max_abs_logit_error':max(errs),'onnx_parity_inputs':len(inputs),'parameters':sum(p.numel() for p in model.parameters())}


def stage(a):
    docs,out=safe_output(a.docs,a.out);distill=Path(a.distill);checkpoint=distill/'student_best.pt';sha=digest(checkpoint)
    classes,evaluation=validate_provenance(distill,a.evaluation,sha);wave,mel=check_contract(docs,classes)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='staging-',dir=out.parent) as td:
        target=Path(td)/'app';shutil.copytree(docs,target)
        # Remove old ONNX and any external data sidecars before exporting.
        for p in (target/'model').glob('student_fp32.onnx*'):p.unlink()
        stats=export_model(checkpoint,classes,wave,mel,target)
        html=target/'index.html';html.write_text(banner(html.read_text(encoding='utf-8')),encoding='utf-8')
        files=['model/student_fp32.onnx','data/fixture_logits.bin','data/classes.json','data/names.json','data/config.json','data/mel_fb.bin','data/hann.bin','data/fixture_wave.bin','data/fixture_wave48.bin','data/fixture_mel_db.bin','index.html','app.js','dsp.js']
        manifest={'checkpoint_sha256':sha,'evaluation_sha256':digest(a.evaluation),'evaluation':evaluation,'export':stats,'file_sha256':{p:digest(target/p) for p in files},'status':'unapproved_staging_candidate'}
        atomic_json(target/'candidate_manifest.json',manifest)
        os.replace(target,out)
    print(json.dumps(manifest,indent=2));print('Staged at',out,'; live docs unchanged.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--distill',required=True);p.add_argument('--evaluation',required=True);p.add_argument('--docs',default='docs');p.add_argument('--out',required=True);stage(p.parse_args())
