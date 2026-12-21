"""Supplementary verification of the actual cached production reduction path.
Added after scoring; no training, target, model selection or outcomes changed.
"""
from compression_v2 import *
rows=[]
for name,mm,mp in CONFIGS:
 r=ReducedTask(name,mm,mp);q0,pairs=flag_chart(r.task);z=np.random.default_rng(71711).normal(size=len(pairs));z*=.2/np.linalg.norm(z);q=frame(torch.tensor(z,dtype=DT),q0,pairs,r.m)
 with torch.no_grad():
  before=r.coefficients(q);label=next(iter(r.reduced_cache));saved=r.reduced_cache[label][0];L,c,d,W=saved;r.reduced_cache[label][0]=(torch.zeros_like(L),c,d,W);after=r.coefficients(q);r.reduced_cache[label][0]=saved
 difference=max(float(abs(before[l]-after[l]).max()) for l in before);assert difference>1e-8
 rows.append({'configuration':f'{name}_m{mm}+{mp}','actual_default_cache_rank_zero_corruption_difference':difference,'production_path_reacts_to_destroyed_physical_space':True,'pure_basis_gauge_expected_invariant':'separately verified, not a corruption test'})
dump(ROOT/'replay/active_reduction.json',{'performed_after_unblinding':True,'algorithm_modified':False,'conditions':rows,'interpretation':'fixed production cache contains the applied lift and covectors; metadata-only mutation is not the mutable production API'})
