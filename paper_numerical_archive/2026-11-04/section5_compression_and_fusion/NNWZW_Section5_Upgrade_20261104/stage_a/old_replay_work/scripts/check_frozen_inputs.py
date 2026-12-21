from common import *
p=json.loads((BASE/'new_grouped/prospective_protocol.json').read_text());r=[]
for rel,h in p['dependencies_sha256'].items():r.append({'path':rel,'sha256_matches':sha(BASE/rel)==h})
r.append({'path':'scripts/run_grouped_correction.py','sha256_matches':sha(BASE/'scripts/run_grouped_correction.py')==p['runner_sha256']});r.append({'path':'corrected/partition_assertions.json','sha256_matches':sha(BASE/'corrected/partition_assertions.json')==p['partition_file_sha256']})
for name,h in p['access_isolation_amendment']['public_metadata_sha256'].items():r.append({'path':'new_grouped/'+name,'sha256_matches':sha(BASE/'new_grouped'/name)==h})
for q in [3,5]:
 m=json.loads((BASE/f'new_grouped/public_metadata_q{q}.json').read_text());assert set(m)=={'label','L','R','Q','theta','target_parts','target_orbits','allowed_information'}
assert all(x['sha256_matches'] for x in r);write(BASE/'new_grouped/frozen_input_checks.json',r);print('Frozen input hashes verified',len(r))
