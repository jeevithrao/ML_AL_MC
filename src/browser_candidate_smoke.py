"""Run the staged application's existing browser self-test and audio-file path.
Requires Playwright Chromium, network access to the app's existing ONNX Runtime CDN.
"""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import wave
import numpy as np
from soundscape_pool import digest, atomic_json
from stage_candidate import read_f32


def verify_manifest(root):
    root=Path(root).resolve();m=json.loads((root/'candidate_manifest.json').read_text())
    if m.get('status')!='unapproved_staging_candidate':raise ValueError('not a CP6 staging build')
    required={'model/student_fp32.onnx','data/fixture_logits.bin','index.html','app.js','dsp.js','data/config.json','data/classes.json','data/names.json','data/fixture_wave.bin','data/fixture_wave48.bin','data/fixture_mel_db.bin','data/mel_fb.bin','data/hann.bin'}
    if not required<=set(m.get('file_sha256',{})):raise ValueError('incomplete staging manifest')
    for rel,sha in m['file_sha256'].items():
        p=(root/rel).resolve()
        if not p.is_relative_to(root) or not p.is_file() or digest(p)!=sha:raise ValueError('staging file changed: '+rel)
    return m


def classify_verdicts(lines):
    # A finished status by itself is not success: the page may have printed FAIL or CHECK.
    return len(lines)==4 and all('PASS' in l and 'FAIL' not in l and 'CHECK' not in l for l in lines)


def run(root,report):
    from playwright.sync_api import sync_playwright
    root=Path(root).resolve();manifest=verify_manifest(root)
    server=ThreadingHTTPServer(('127.0.0.1',0),partial(SimpleHTTPRequestHandler,directory=str(root)));thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    result={'checkpoint_sha256':manifest['checkpoint_sha256'],'manifest_sha256':digest(root/'candidate_manifest.json'),'browser':'Chromium headless','self_test_pass':False,'audio_upload_pass':False,'mic_test':'not tested; manually verify on real phone','errors':[]}
    try:
        with tempfile.TemporaryDirectory() as d:
            wav=Path(d)/'fixture.wav';x=read_f32(root/'data'/'fixture_wave.bin',160000)
            with wave.open(str(wav),'wb') as f:f.setnchannels(1);f.setsampwidth(2);f.setframerate(32000);f.writeframes(np.round(np.clip(x,-1,1)*32767).astype('<i2').tobytes())
            with sync_playwright() as p:
                browser=p.chromium.launch(headless=True);page=browser.new_page(viewport={'width':390,'height':844});page.on('pageerror',lambda e:result['errors'].append(str(e)))
                page.goto(f'http://127.0.0.1:{server.server_port}/index.html',wait_until='domcontentloaded',timeout=120000)
                page.wait_for_function("document.querySelector('#status').className === 'ok' || document.querySelector('#status').className === 'err'",timeout=120000)
                if page.locator('#status').get_attribute('class')!='ok':raise RuntimeError(page.locator('#status').inner_text())
                page.locator('details summary').click();page.locator('#btnTest').click()
                page.wait_for_function("document.querySelector('#status').textContent.startsWith('Self-test finished') || document.querySelector('#status').className === 'err'",timeout=120000)
                verdicts=page.locator('#results .verdict').all_inner_texts();result['self_test_lines']=verdicts;result['self_test_pass']=classify_verdicts(verdicts)
                if not result['self_test_pass']:raise RuntimeError('browser parity self-test failed or requires review')
                page.locator('#file').set_input_files(str(wav));page.wait_for_function("document.querySelector('#status').textContent.startsWith('Done:') || document.querySelector('#status').className === 'err'",timeout=120000)
                result['audio_upload_status']=page.locator('#status').inner_text();result['audio_upload_pass']=result['audio_upload_status'].startswith('Done:') and page.locator('#results .card').count()>0
                if not result['audio_upload_pass']:raise RuntimeError('audio-file inference failed')
                browser.close()
    except Exception as e:result['errors'].append(str(e))
    finally:server.shutdown();server.server_close();thread.join(timeout=5)
    result['pass']=result['self_test_pass'] and result['audio_upload_pass'] and not result['errors'];atomic_json(report,result);print(json.dumps(result,indent=2))
    if not result['pass']:raise SystemExit(1)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',required=True);p.add_argument('--report',required=True);a=p.parse_args();run(a.stage,a.report)
