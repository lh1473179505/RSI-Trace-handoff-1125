"""Build-time check of copied image payloads; no downloads or model loads."""
import hashlib,json,os,sys
from pathlib import Path
for spec in json.load(open(sys.argv[1])):
    root=Path(spec['mount'])
    if not root.is_dir() or not any(root.iterdir()):
        raise SystemExit('Missing image asset: '+spec['alias'])
    for f in spec['files']:
        rel=Path(f['name'])
        if rel.is_absolute() or '..' in rel.parts:raise ValueError('Unsafe manifest path')
        p=root/rel
        if not p.is_file() or p.stat().st_size!=f['size_bytes']:
            raise SystemExit('Image file missing/wrong size: '+str(p))
        if f.get('verify_digest'):
            algo=f['algorithm']
            if algo not in ('sha256','git-sha1'):raise ValueError(algo)
            h=hashlib.sha256() if algo=='sha256' else hashlib.sha1()
            if algo=='git-sha1':h.update(('blob '+str(p.stat().st_size)+'\0').encode())
            with p.open('rb') as stream:
                for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
            if h.hexdigest()!=f['digest']:raise SystemExit('Image digest mismatch: '+str(p))
    for base,dirs,files in os.walk(root):
        os.chmod(base,0o555)
        for name in files:
            p=Path(base)/name
            if p.is_symlink() or p.stat().st_uid != 0 or p.stat().st_mode & 0o222:
                raise SystemExit('Image asset must be root-owned, non-symlink and read-only: '+str(p))
print('Copied image assets verified; task tier/runtime validation still required')
