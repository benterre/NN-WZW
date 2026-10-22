"""Targeted final audit before deleting the regenerated raw arrays.

This checks executed data and manuscript provenance; it performs no new sweep.
"""
import hashlib
import json
import argparse
from pathlib import Path
import re
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from stress_decomposition import ROOT,REGULATORS,configuration,rms,sha,write

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--visual-reviewed',action='store_true',help='Record a completed manual review of the rendered affected pages.')
    args=parser.parse_args()
    g=json.loads((HERE/'gaussian_summary.json').read_text())
    grid=json.loads((HERE/'grid_summary.json').read_text())
    recipe=json.loads((ROOT/'cleanup-20261022-v1/regeneration_recipe.json').read_text())
    bank=configuration()[1]
    hashes={k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in bank.items()}
    assert hashes['disk_primary']==recipe['array_sha256']['disk_primary']
    assert hashes['disk_validation']==recipe['array_sha256']['disk_validation']
    unchanged={p:sha(ROOT/p)==h for p,h in g['source_sha256'].items()}
    assert all(unchanged.values())
    checks={};minimum_width_ratio=min(v['width_RMS']/v['reg_RMS'] for v in grid['finite_bias'])
    assert minimum_width_ratio>1
    relative_identity_residual=max(abs(v['sum_of_squares_residual'])/max(1.,v['total_RMS']**2,v['width_RMS']**2) for v in grid['finite_bias'])
    assert relative_identity_residual<1e-12
    for reg in REGULATORS:
        c=grid['comparisons'][reg]
        assert c['matched_positive']==90601 and c['matched_negative']==c['exact_ties']==c['unresolved']==0
        assert c['optimized_positive']==301
        gauss=np.load(HERE/'raw'/f'gaussian_{reg}.npz')['production']
        per={}
        for name,j in (('W',0),('C',5)):
            d=np.load(HERE/'raw'/f'grid_{name}_{reg}.npz')
            q=d['Q_coefficients'];alpha=d['alpha'];widths=d['L']
            assert d['E'].shape==(301,301) and np.all(np.isfinite(d['E']))
            assert np.all(d['unique_resolved'])
            assert np.all(np.equal(widths,np.floor(widths)))
            spread=float(np.max(abs(q[0]-q[0,0])))
            discrepancy=float(np.max(abs(q[0,0]-gauss[j,:64]/.9)))
            assert discrepancy<1e-6
            assert spread<1e-9
            stars=d['alpha_star']
            if name=='W':assert np.max(abs(stars-7/15))<1e-12
            else:
                lower=2/5 if reg=='symmetric' else 13/30
                assert abs(stars.min()-lower)<1e-12 and abs(stars.max()-.5)<1e-12
            per[name]=dict(Gaussian_alpha_spread=spread,Gaussian_intercept_maximum_change=discrepancy,
                tested_intercept_tolerance=1e-6,minimum_sensitivity_ratio=float(np.min(d['E']/np.maximum(d['sensitivity'],np.finfo(float).tiny))))
        checks[reg]=per
        v=g['regulators'][reg]
        assert abs(v['share_sum']-1)<1e-10
        assert max(v['reconstruction_RMS'],v['regrouping_residual_RMS'],v['PD_DP_RMS'],v['quotient_mixed_identity_RMS'])<1e-9
        # Check the requested relative-error factorization without mixing
        # absolute amplitudes or replacing the parent by the target theory.
        s=g['regulators'][reg]['statistics']
        factor=(s['PP']['relative_RMS']/s['WW']['relative_RMS'])*(2.5/.9)*(s['CC']['absolute_RMS']/s['PP']['absolute_RMS'])
        assert abs(factor-s['CC']['relative_RMS']/s['WW']['relative_RMS'])<1e-12
    installed=json.loads((HERE/'manuscript_installation.json').read_text())
    draft=Path(installed['draft']);backup=Path(installed['backup'])
    assert sha(draft)==installed['after_sha256'] and sha(backup)==installed['before_sha256']
    text=draft.read_text();old=backup.read_text();fragment=(HERE/'SECTION4_MECHANISM.tex').read_text()
    assert re.findall(r'\\author.*',text)==re.findall(r'\\author.*',old)
    required='Two neural presentations can reproduce the same limiting physical current theory while having different finite approximation spaces, conditioning, higher-moment fluctuations, and computational costs. Those differences depend on the regulator, width, spectral law, calibration metric, and estimator.'
    assert fragment.rstrip().endswith(required) and fragment.count(required)==1
    build=HERE/'build';a=(build/'draft.log').read_text(errors='replace');b=(build/'baseline/baseline.log').read_text(errors='replace')
    patterns={'duplicate_labels':r"Label\s+`([^']+)'\s+multiply",
              'undefined_references':r"Reference\s+`([^']*)'",
              'undefined_citations':r"Citation\s+`([^']+)'"}
    warnings={k:dict(current=sorted(set(re.findall(v,a))),baseline=sorted(set(re.findall(v,b))),
        introduced=sorted(set(re.findall(v,a))-set(re.findall(v,b)))) for k,v in patterns.items()}
    assert all(not v['introduced'] for v in warnings.values())
    labels=('fig:stress_mechanism','app:stress_mechanism','app:stress_comparison_scope',
            'eq:stress_mechanism_decomposition','eq:stress_absolute_relative','eq:stress_first_order','eq:stress_mixed_defect')
    aux=(build/'draft.aux').read_text()
    assert all('newlabel{'+k+'}' in aux for k in labels)
    for k in labels:assert k not in warnings['undefined_references']['current']
    record=dict(scientific_checks=checks,bank_array_sha256=hashes,bank_matches_precleanup_primary_and_reserved=True,
        frozen_sources_unchanged=unchanged,minimum_finite_width_to_regulator_RMS_ratio=minimum_width_ratio,
        maximum_relative_bias_sum_of_squares_residual=relative_identity_residual,
        required_final_paragraph_exact=True,authors_unchanged=True,
        full_manuscript_build=dict(pdf=str(build/'draft.pdf'),sha256=sha(build/'draft.pdf'),
            pages=int(re.findall(r'\((\d+) pages',a)[-1]),engine=a.splitlines()[0],
            bibliography='MiKTeX BibTeX on the actual current bibliography; pre-existing missing entries retained',
            warning_comparison=warnings,new_labels_resolved=list(labels)),
        visual_inspection=dict(PDF_pages=[33,34,35,36,70,71,72],
            initial_render_reviewed=True,final_changed_pages_require_review=not args.visual_reviewed,
            final_changed_pages_reviewed=args.visual_reviewed),
        scope='New exact and numerical stress/grid checks; broader findings reused. Raw arrays still present until the separately recorded cleanup.')
    write(HERE/'DELIVERY_VERIFICATION.json',record)
    print(json.dumps(dict(verified=True,pages=record['full_manuscript_build']['pages'],minimum_width_ratio=minimum_width_ratio)))

if __name__=='__main__':main()
