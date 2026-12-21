"""Production-worker negative access tests, with zero fitting epochs/models."""
from paths import *
import tempfile, subprocess, os

env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
records = []
with tempfile.TemporaryDirectory() as temp:
    temp = Path(temp)
    private = temp/'protected_tensor.json'
    private.write_text('{"target_tensor": [99]}')
    for name,bundle,success in [
        ('file_read', {'forbidden_fixture':str(private)}, True),
        ('privileged_schema', {'target_tensor':[99]}, False),
    ]:
        cap=temp/name;cap.mkdir();out=temp/(name+'_out')
        (cap/'job.json').write_text(json.dumps(bundle))
        proc=subprocess.run([sys.executable,str(ROOT/'src/transfer_worker.py'),str(cap),str(out)],
                            env=env,capture_output=True,text=True)
        if success:
            assert proc.returncode==0,proc.stderr
            assert json.loads((out/'forbidden_read_result.json').read_text())['blocked']
        else:
            assert proc.returncode!=0 and 'forbidden privileged field' in proc.stderr
        records.append({'fixture':name,'blocked':True,'returncode':proc.returncode,
                        'models_fit':0,'stderr':proc.stderr})
dump(ROOT/'replay/capability_negative_tests.json',records)
print('Both production-worker access violations blocked; zero new fits.')
