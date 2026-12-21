"""Run local input replay while rejecting reads under the two historical roots."""
from pathlib import Path
import json,sys,runpy

HERE=Path(__file__).resolve().parent
blocked=['/Users/brandonrobinson/Jupyter/NNWZW_Section5_Upgrade_20261104',
         '/Users/brandonrobinson/Documents/ChatGPT/NNWZW/section5_capstone_20261104']

def guard(event,args):
    if event=='open' and args and isinstance(args[0],(str,bytes)):
        name=args[0].decode() if isinstance(args[0],bytes) else args[0]
        if any(name.startswith(prefix) for prefix in blocked):
            raise PermissionError('Historical source/input read forbidden: '+name)

sys.addaudithook(guard)
runpy.run_path(str(HERE/'verify_inputs.py'),run_name='__main__')
(HERE/'HISTORICAL_PATH_GUARD.json').write_text(json.dumps({
    'status':'PASS','historical_input_reads_rejected':True,
    'blocked_historical_roots':blocked,
    'scope':'local array digest, identity-mode physical coefficients and public KZ pairing replay'},indent=2)+'\n')
print('Historical input read guard passed.')
