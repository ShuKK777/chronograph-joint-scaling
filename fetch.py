from pathlib import Path
import os,sys,hashlib
root=Path(os.environ['JOINT_V5'])
paths=[s.split() for s in Path('INPUTS.sha256').read_text().splitlines()]
if not all((root/p).is_file() for _,p in paths):
    repo=os.environ.get('HF_DATASET','')
    if not repo:
        sys.exit('Missing inputs. Set DATA_DIR or HF_DATASET (owner/repo).')
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=repo,repo_type='dataset',local_dir=str(root),
                      revision=os.environ.get('HF_REVISION') or None,allow_patterns=[p for _,p in paths])
for digest,name in paths:
    h=hashlib.sha256()
    with (root/name).open('rb') as f:
        for buf in iter(lambda:f.read(4<<20),b''):
            h.update(buf)
    if digest!=h.hexdigest():
        sys.exit('Input hash mismatch: '+name)
print('Verified',len(paths),'frozen input files')
