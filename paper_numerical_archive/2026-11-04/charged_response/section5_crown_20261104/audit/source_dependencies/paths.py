"""Local dependency configuration for unchanged original physical setup code."""
from pathlib import Path
import os,sys,json,hashlib,datetime
ROOT=Path(__file__).resolve().parent
OLD=ROOT
BASELINE=ROOT
VENDOR=ROOT.parents[2]/'section5_finite_neural_20261104/inputs/vendor'
assert (VENDOR/'nnwzw/affine/compression.py').is_file(),VENDOR
sys.path[:0]=[str(VENDOR),str(OLD/'scripts')]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(path,obj):
    import numpy as np
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else (x.item() if isinstance(x,np.generic) else str(x)))+'\n')
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
