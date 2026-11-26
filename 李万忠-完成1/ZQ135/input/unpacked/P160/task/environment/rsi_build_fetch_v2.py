"""Download and verify an original data archive in an isolated Docker build stage.
The source URL is deliberately never printed or copied to the final image.
"""
import argparse, hashlib, json, os, shutil, sys, tarfile, tempfile, time
from pathlib import Path, PurePosixPath
from urllib.request import urlopen

def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def unpack(proof,archive,output):
 if archive.stat().st_size!=proof['archive_bytes'] or digest(archive)!=proof['archive_sha256']:raise ValueError('archive identity mismatch')
 expected=proof['original_members_reverified']; names=[m['name'] for m in expected]
 if not names or len(names)!=len(set(names)):raise ValueError('duplicate or empty manifest')
 for n in names:
  p=PurePosixPath(n)
  if p.is_absolute() or '..' in p.parts or str(p)!=n or not p.parts:raise ValueError('unsafe member name')
 if output.exists():raise FileExistsError('output exists')
 output.mkdir(parents=True)
 with tarfile.open(archive,'r:*') as tf:
  actual=tf.getmembers()
  if len(actual)!=len(names) or {m.name for m in actual}!=set(names):raise ValueError('archive member set mismatch')
  for s in expected:
   m=tf.getmember(s['name'])
   if not m.isfile() or m.size!=s['size']:raise ValueError('member type or size mismatch')
   target=output/s['name'];target.parent.mkdir(parents=True,exist_ok=True);h=hashlib.sha256();size=0
   with tf.extractfile(m) as src,target.open('xb') as dst:
    for b in iter(lambda:src.read(1024*1024),b''):
     size+=len(b);h.update(b);dst.write(b)
   if size!=s['size'] or h.hexdigest()!=s['sha256']:raise ValueError('member content mismatch')
   target.chmod(0o444)
 for p in sorted(output.rglob('*'),reverse=True):
  if p.is_dir():p.chmod(0o555)
 output.chmod(0o555)

def fetch(spec,output):
 proof=spec['proof']
 if proof['roles'] not in (['environment','tests'],['tests'],['environment']):raise ValueError('invalid roles')
 if spec.get('build_role') not in proof['roles']:raise ValueError('role mismatch')
 if not proof['alias'].startswith('data/') or any(x in proof['alias'] for x in ('..','\\')):raise ValueError('invalid alias')
 if 'final' in proof['alias'] and proof['roles'] != ['tests']:raise ValueError('final data is verifier-only')
 if not spec['url'].startswith('https://'):raise ValueError('HTTPS required')
 with tempfile.TemporaryDirectory(prefix='rsi-download-') as temp:
  arc=Path(temp)/'archive'; last=None
  for attempt in range(4):
   try:
    size=0
    with urlopen(spec['url'],timeout=120) as src,arc.open('wb') as dst:
     for b in iter(lambda:src.read(1024*1024),b''):
      size+=len(b)
      if size>proof['archive_bytes']:raise ValueError('download exceeded expected length')
      dst.write(b)
    if size!=proof['archive_bytes'] or digest(arc)!=proof['archive_sha256']:raise ValueError('download identity mismatch')
    last=None;break
   except Exception as exc:
    last=type(exc).__name__
    if attempt<3:time.sleep(2**attempt)
  if last:raise RuntimeError('download failed: '+last)
  unpack(proof,arc,output)
 return {'task_id':proof['task_id'],'alias':proof['alias'],'archive_sha256':proof['archive_sha256'],'files_verified':len(proof['original_members_reverified']),'bytes_verified':sum(x['size'] for x in proof['original_members_reverified'])}

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--spec',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 try:print(json.dumps(fetch(json.loads(Path(a.spec).read_text()),Path(a.output)),sort_keys=True))
 except Exception as exc:
  print('verified data fetch failed: '+type(exc).__name__,file=sys.stderr);sys.exit(1)

