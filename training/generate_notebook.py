# Generate a verified portable training bundle and VS Code/Colab notebook.
import base64,hashlib,json,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def build():
    out=ROOT/'training/exports';out.mkdir(parents=True,exist_ok=True)
    bundle=out/'bonescan_training_bundle.zip'
    files=list((ROOT/'training').glob('*.py'))+list((ROOT/'backend/pipeline').glob('*.py'))
    if (ROOT/'backend/__init__.py').exists():files.append(ROOT/'backend/__init__.py')
    files += [ROOT/'datasets/fracatlas_v2/manifest.json',ROOT/'training/requirements-colab.txt']
    members={p.relative_to(ROOT).as_posix():p for p in files}
    hashes={name:hashlib.sha256(p.read_bytes()).hexdigest() for name,p in sorted(members.items())}
    with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as z:
        for name,p in sorted(members.items()):
            info=zipfile.ZipInfo(name,date_time=(2026,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,p.read_bytes())
        info=zipfile.ZipInfo('bundle_manifest.json',date_time=(2026,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
        z.writestr(info,json.dumps({'schema_version':'bonescan.code-bundle.v1','files':hashes},sort_keys=True,indent=2))
    digest=hashlib.sha256(bundle.read_bytes()).hexdigest()
    embedded=base64.b64encode(bundle.read_bytes()).decode('ascii')
    def md(s):return {'cell_type':'markdown','metadata':{},'source':s.splitlines(keepends=True)}
    def code(s):return {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':s.splitlines(keepends=True)}
    cells=[md('''# BoneScan AI · Fracture segmentation training
**Upload this notebook to [Google Colab](https://colab.research.google.com/). No VS Code connection or separate code upload is needed.**

### Before you start
1. In Colab choose **Runtime → Change runtime type → T4 GPU** (or another available GPU), then connect.
2. Run the cells in order. Approve the Google Drive mount when prompted.
3. Complete the small interrupted/resumed smoke test. Full training is disabled until you enable it below.

The verified training code and frozen dataset manifest are embedded in this file. Images and generic pretrained weights download from their public sources. Checkpoints and logs persist in **My Drive / BoneScan / runs**.

This is a research experiment. It never replaces local model weights or evaluates the locked test partition. Colab GPU allocation and session duration are not guaranteed.

**After a disconnection:** reconnect to a GPU, rerun setup and Drive mounting, keep the same run ID, and run the resume cells. Do not delete the persistent run folder.'''),
    md('## 1 · Confirm your remote GPU\nRun this first. If no GPU is listed, change the runtime type before downloading data.'),
    code('''# @title Check GPU
import subprocess, shutil
assert shutil.which('nvidia-smi'), 'No GPU runtime. Choose Runtime > Change runtime type > GPU, then connect.'
gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], capture_output=True, text=True)
assert gpu.returncode == 0, 'No GPU found. Choose Runtime > Change runtime type > GPU, then reconnect.'
print('Allocated GPU:', gpu.stdout.strip())
'''),
    md('## 2 · Install training dependencies\nThe runtime supplies PyTorch and CUDA; their actual versions are recorded with the results. If Colab requests a session restart after installation, restart and rerun from here.'),
    code('''# @title Install training dependencies
import sys, subprocess
subprocess.run([sys.executable, '-m', 'pip', 'install', 'ultralytics==8.4.183', 'numpy==2.2.6', 'pillow==12.3.0', 'scikit-learn==1.7.2'], check=True)
import torch
assert torch.cuda.is_available(), 'Select a Colab GPU kernel before continuing.'
print('GPU:', torch.cuda.get_device_name(0), 'CUDA:', torch.version.cuda)
import numpy, importlib.metadata
assert numpy.__version__ == importlib.metadata.version('numpy'), 'Restart the Colab session after installation, then rerun setup.'
'''),
    md('## 3 · Restore and verify the included project\nThis cell contains the compressed training package. Run it as supplied; no local Windows paths or credentials are required.'),
    code(f'''# @title Restore the included project (no editing needed)
from pathlib import Path
import base64, hashlib, zipfile, json, sys
BUNDLE = Path('/content/bonescan_training_bundle.zip')
# Embedded code and frozen manifest; integrity checked before extraction.
EMBEDDED_BUNDLE = '{embedded}'
BUNDLE.write_bytes(base64.b64decode(EMBEDDED_BUNDLE, validate=True))
EXPECTED_SHA256 = '{digest}'
assert hashlib.sha256(BUNDLE.read_bytes()).hexdigest() == EXPECTED_SHA256, 'Bundle mismatch. Use notebook and ZIP from the same export.'
CODE_ROOT = Path('/content/bonescan_code')
CODE_ROOT.mkdir(exist_ok=True)
with zipfile.ZipFile(BUNDLE) as z:
    for item in z.infolist():
        assert (CODE_ROOT/item.filename).resolve().is_relative_to(CODE_ROOT.resolve()), 'Unsafe archive path'
    z.extractall(CODE_ROOT)
index = json.loads((CODE_ROOT/'bundle_manifest.json').read_text())
for name, digest in index['files'].items():
    assert hashlib.sha256((CODE_ROOT/name).read_bytes()).hexdigest() == digest, name
sys.path.insert(0, str(CODE_ROOT))
print('Verified code and frozen manifests:', CODE_ROOT)
manifest = json.loads((CODE_ROOT/'datasets/fracatlas_v2/manifest.json').read_text())
from collections import Counter
print('Frozen partitions:', dict(Counter(r['partition'] for r in manifest['records'])))
print('Manifest SHA256:', manifest['manifest_sha256'])
'''),
    md('## 4 · Connect persistent storage\nMount your Google Drive using the normal authorization prompt. Keep tokens and passwords out of notebook cells. Use a new run ID for a new experiment; retain the same ID to resume.'),
    code('''# @title Connect Google Drive and choose the run ID
from google.colab import drive
drive.mount('/content/drive')
ARTIFACT_ROOT = Path('/content/drive/MyDrive/BoneScan/runs')
assert Path('/content/drive/MyDrive').is_dir(), 'Mount Drive before training.'
ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
# New ID for a new experiment. Keep unchanged when resuming after disconnection.
RUN_ID = 'fracatlas_v2_run_02' # @param {type:"string"}
WORKDIR = Path('/content/bonescan_work')
MANIFEST = CODE_ROOT/'datasets/fracatlas_v2/manifest.json'
print('Persistent run:', ARTIFACT_ROOT/RUN_ID)
'''),
    md('## 5 · Small smoke test: save a checkpoint\nThe first call downloads and verifies FracAtlas. The smoke run uses 32 training and 16 model-validation images only. It stops after epoch 1 of 2 and saves a checkpoint to Drive. Calibration and test images stay excluded. Rerunning this cell resumes an existing smoke run.'),
    code('''# @title Start the small checkpoint test
from training.run_segmentation import train_experiment
smoke = train_experiment(MANIFEST, None, WORKDIR, ARTIFACT_ROOT, RUN_ID, smoke=True, resume=True, stop_after_epoch=1)
print(smoke)
'''),
    md('## 6 · Resume and verify the checkpoint\nThis call must finish epoch 2 from the persisted epoch-1 checkpoint. A successful result confirms training and persistent resume on this runtime.'),
    code('''# @title Resume the checkpoint test
smoke_resumed = train_experiment(MANIFEST, None, WORKDIR, ARTIFACT_ROOT, RUN_ID, smoke=True, resume=True)
print(smoke_resumed)
assert smoke_resumed['status'] == 'complete'
import torch
smoke_checkpoint = ARTIFACT_ROOT/RUN_ID/'smoke/seed_42/last.pt'
checkpoint_state = torch.load(smoke_checkpoint, map_location='cpu', weights_only=False)
assert checkpoint_state['epoch'] >= 1 and checkpoint_state.get('optimizer') is not None, 'Expected an epoch-2 resumable checkpoint.'
del checkpoint_state
print('Smoke test passed: checkpoint persisted and resumed. Full training may now be enabled.')
'''),
    md('## 7 · Full candidate training (enable after the smoke test)\nSet `RUN_FULL_TRAINING` to `True` when ready. Budget: seeds 42 and 43, maximum 30 epochs each, image size 640, patience 8, batch 16 with retry at 8 after GPU memory exhaustion. Checkpoint selection uses model-validation mask mAP50–95. Existing completed seeds are skipped; interrupted seeds resume.'),
    code('''# @title Full training (enable only after the checkpoint test passes)
RUN_FULL_TRAINING = False # @param {type:"boolean"}
full = None
if RUN_FULL_TRAINING:
    assert smoke_resumed['status'] == 'complete', 'Finish the smoke test first.'
    full = train_experiment(MANIFEST, None, WORKDIR, ARTIFACT_ROOT, RUN_ID, resume=True)
    print(full)
else:
    print('Full training is disabled. Enable RUN_FULL_TRAINING after the smoke test passes.')
'''),
    md('''## 8 · Download the result
The final `training_result.zip` appears at the printed path in Google Drive. Download it, then run locally:

```powershell
.\\venv\\Scripts\\python.exe -m training.import_result --archive "PATH_TO_TRAINING_RESULT.zip"
```

Import validates the checkpoint and manifest and stores a candidate in staging. It never overwrites active weights. Return the ZIP for local calibration and evaluation before considering activation.

The smoke ZIP is only a workflow check and cannot qualify as the trained release. Scores on the model-validation partition are used for checkpoint selection; they are not final test results.'''),
    code('''# @title Download the completed training result
from google.colab import files
if full and full.get('status') == 'complete':
    files.download(full['export'])
else:
    print('No completed full-training export yet. Persistent smoke results:', ARTIFACT_ROOT/RUN_ID/'smoke')
'''),
    md('''## Troubleshooting
- **No GPU:** select a GPU runtime and reconnect. Installing the VS Code extension alone does not allocate a GPU.
- **Drive authorization:** complete the Google prompt, then rerun the storage cell.
- **Disconnected:** reconnect, rerun setup, retain RUN_ID, and resume. Drive checkpoints survive runtime resets.
- **Out of memory:** the runner retries fresh training at batch 8. If batch 8 fails, stop and return the error rather than changing the experiment silently.
- **Dataset or manifest mismatch:** stop and return the error; do not bypass hash checks.
- **Quota/session limit:** wait for a runtime to become available and resume later. No keepalive or authentication workarounds are used.''')]
    nb={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'},'colab':{'name':'BoneScan AI - fracture segmentation training','provenance':[],'accelerator':'GPU'},'accelerator':'GPU'},'cells':cells}
    for i,cell in enumerate(cells):
        cell['id']=f'bonescan-{i:02}'
        if cell['cell_type']=='code':
            cell['metadata']={'cellView':'form','jupyter':{'source_hidden':True}}
    path=ROOT/'training/BoneScan_Colab_Training_v2.ipynb';path.write_text(json.dumps(nb,indent=2),encoding='utf-8')
    (ROOT/'training/Train_FracAtlas_YOLOv8_Seg_Colab.ipynb').write_text(json.dumps(nb,indent=2),encoding='utf-8')
    (out/'bundle_sha256.txt').write_text(digest+'  '+bundle.name+'\n',encoding='utf-8')
    print(json.dumps({'notebook':str(path),'bundle':str(bundle),'bundle_sha256':digest,'members':len(members)},indent=2))
    return path,bundle
if __name__=='__main__':build()
