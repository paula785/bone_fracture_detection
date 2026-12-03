"""Local notebook integrity and runner orchestration; not a remote GPU test."""
import base64,hashlib,io,json,sys,types,zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import nbformat
from training.dataset_prep import canonical_hash
from training.generate_notebook import build
from training.run_segmentation import train_experiment

ROOT=Path(__file__).resolve().parents[1]

def test_notebook_is_self_contained_and_reproducible(tmp_path):
    notebook,bundle=build();first=bundle.read_bytes()
    build();assert first==bundle.read_bytes()
    nb=json.loads(notebook.read_text(encoding='utf-8'))
    nbformat.validate(nbformat.from_dict(nb))
    assert nb['nbformat']==4 and len(nb['cells'])>=15
    assert all(c['metadata'].get('cellView')=='form' for c in nb['cells'] if c['cell_type']=='code')
    code_cells=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
    for index,code in enumerate(code_cells):compile(code,f'cell_{index}','exec')
    setup=next(code for code in code_cells if 'EMBEDDED_BUNDLE =' in code)
    encoded=setup.split("EMBEDDED_BUNDLE = '",1)[1].split("'",1)[0]
    restored=base64.b64decode(encoded,validate=True)
    assert restored==first
    assert hashlib.sha256(first).hexdigest() in setup
    with zipfile.ZipFile(io.BytesIO(restored)) as z:
        index=json.loads(z.read('bundle_manifest.json'))
        for name,digest in index['files'].items():
            assert hashlib.sha256(z.read(name)).hexdigest()==digest
            if name.endswith('.py'):compile(z.read(name),name,'exec')
        data=json.loads(z.read('datasets/fracatlas_v2/manifest.json'))
        expected=data.pop('manifest_sha256');assert canonical_hash(data)==expected
    assert any('RUN_FULL_TRAINING = False' in c for c in code_cells)
    assert any("checkpoint_state['epoch'] >= 1" in c for c in code_cells)
    assert all('D:\\' not in c and 'C:\\' not in c for c in code_cells)

def test_runner_persists_and_resumes_with_mock_trainer(tmp_path,monkeypatch):
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(torch.cuda,'get_device_name',lambda n:'MOCK GPU, no GPU training performed')
    source=tmp_path/'source';source.mkdir();records=[]
    for i,(partition,fractured) in enumerate([('train',True),('train',False),('model_val',True),('model_val',False)]):
        f=source/f'image{i}.png';Image.fromarray(np.random.default_rng(i).integers(0,255,(32,32,3),dtype=np.uint8)).save(f)
        records.append({'image_id':f.name,'source_path':f.name,'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),
            'partition':partition,'is_fractured':fractured,'width':32,'height':32,
            'instances':[{'polygons':[[[3,3],[15,3],[15,15],[3,15]]]}] if fractured else []})
    manifest={'records':records};manifest['manifest_sha256']=canonical_hash(manifest)
    path=tmp_path/'manifest.json';path.write_text(json.dumps(manifest))
    epochs=[]
    class MockYOLO:
        def __init__(self,checkpoint):
            self.ckpt_path=Path(checkpoint);self.task='segment';self.names={i:str(i) for i in range(80)}
            if not self.ckpt_path.exists():self.ckpt_path.write_bytes(b'generic initial checkpoint fixture')
            self.callbacks={}
        def add_callback(self,name,callback):self.callbacks[name]=callback
        def train(self,**kwargs):
            start=0
            if kwargs.get('resume'):
                start=torch.load(kwargs['resume'],weights_only=False)['epoch']+1
            folder=Path(kwargs['project'])/kwargs['name'];folder.mkdir(parents=True,exist_ok=True)
            last=folder/'last.pt';csv=folder/'results.csv';csv.write_text('epoch,mask_map\n')
            for epoch in range(start,kwargs['epochs']):
                epochs.append(epoch)
                torch.save({'epoch':epoch,'optimizer':{'state':{}}},last)
                trainer=types.SimpleNamespace(epoch=epoch,metrics={'metrics/mAP50-95(M)':.1+epoch/10},last=last,csv=csv,stop=False)
                if 'on_model_save' in self.callbacks:self.callbacks['on_model_save'](trainer)
                if 'on_fit_epoch_end' in self.callbacks:self.callbacks['on_fit_epoch_end'](trainer)
                if trainer.stop:break
            # Real Ultralytics strips optimizer state, increments the callback
            # epoch, then emits on_fit_epoch_end again during final evaluation.
            torch.save({'epoch':-1,'optimizer':None},last)
            trainer.epoch+=1
            if 'on_fit_epoch_end' in self.callbacks:self.callbacks['on_fit_epoch_end'](trainer)
    monkeypatch.setitem(sys.modules,'ultralytics',types.SimpleNamespace(YOLO=MockYOLO))
    args=(path,source,tmp_path/'work',tmp_path/'drive','test_run')
    partial=train_experiment(*args,smoke=True,resume=True,stop_after_epoch=1)
    assert partial['status']=='checkpoint_saved' and epochs==[0]
    saved=torch.load(tmp_path/'drive/test_run/smoke/seed_42/last.pt',weights_only=False)
    assert saved['epoch']==0 and saved['optimizer'] is not None
    complete=train_experiment(*args,smoke=True,resume=True)
    assert complete['status']=='complete' and epochs==[0,1]
    with zipfile.ZipFile(complete['export']) as z:
        metadata=json.loads(z.read('training_manifest.json'))
        assert metadata['smoke'] and metadata['selected_seed']==42
        assert metadata['config']['epochs']==2 and metadata['config']['initial_weights_sha256']
        assert hashlib.sha256(z.read('fracatlas_yolov8s_seg.pt')).hexdigest()==metadata['checkpoint_sha256']
    assert train_experiment(*args,smoke=True,resume=True)['status']=='complete'
    assert epochs==[0,1], 'Completed runs must not train again'
