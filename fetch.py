"""Fetch only data authorized by the private manifest. Work offline on workers."""
from pathlib import Path
import os, hashlib, re

MANIFEST='INPUTS.sha256'


def entries(root):
    paths={}
    for line in (root/MANIFEST).read_text().splitlines():
        digest,name=line.split()
        path=Path(name)
        if not re.fullmatch('[0-9a-f]{64}',digest) or not re.fullmatch(r'[a-zA-Z0-9_./-]+',name):
            raise ValueError('Invalid digest or filename')
        if path.is_absolute() or '..' in path.parts or name!=path.as_posix() or name in paths or name==MANIFEST:
            raise ValueError('Invalid relative path or duplicate')
        if not (root/path).resolve().is_relative_to(root.resolve()):
            raise ValueError('Input escapes data directory')
        paths[name]=digest
    if len(paths)!=109 or not all(any(p.startswith(b+'/') for p in paths) for b in ('csi1000','sp1000')):
        raise ValueError('Expected the complete index release')
    return paths


def fetch(root):
    repo=os.environ.get('HF_DATASET','')
    if repo:
        from huggingface_hub import HfApi,hf_hub_download,snapshot_download
        info=HfApi().dataset_info(repo,revision=os.environ.get('HF_REVISION') or None)
        if info.private is not True:
            raise ValueError('Expected a private input repository')
        args=dict(repo_id=repo,repo_type='dataset',revision=info.sha)
        src=Path(hf_hub_download(filename=MANIFEST,**args))
        root.mkdir(parents=True,exist_ok=True)
        dest=root/MANIFEST
        if dest.exists() and dest.read_bytes()!=src.read_bytes():
            raise ValueError('Different input release. Use a fresh DATA_DIR')
        if not dest.exists():
            dest.write_bytes(src.read_bytes())
    elif not (root/MANIFEST).is_file():
        raise RuntimeError('Set HF_DATASET or include the private INPUTS.sha256 in DATA_DIR')
    paths=entries(root)
    if repo and not all((root/p).is_file() for p in paths):
        snapshot_download(**args,local_dir=str(root),allow_patterns=list(paths))
    for name,digest in paths.items():
        h=hashlib.sha256()
        with (root/name).open('rb') as f:
            for buf in iter(lambda:f.read(4<<20),b''):
                h.update(buf)
        if digest!=h.hexdigest():
            raise ValueError('Input hash mismatch: '+name)
    print('Verified',len(paths),'frozen input files')


if __name__=='__main__':
    fetch(Path(os.environ['JOINT_V5']))
