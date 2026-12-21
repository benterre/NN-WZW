"""Raw-sourced field-pair WZ response, with joint block errors.

The plotted data are recomputed by literal within-chain block deletion.
No production statistics helper, CFT formula or central-charge value is used.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

import numpy as np

RUNS=('su2_hmc_validation_k32_n8','su2_hmc_validation_k32_n8_q5',
      'su2_hmc_refinement_k32_n16_q5','su2_hmc_pilot_k128_n24')


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def radial_data(directory,block_size=32):
    directory=Path(directory)
    protocol_bytes=(directory/'protocol.json').read_bytes()
    protocol=json.loads(protocol_bytes)
    summary=json.loads((directory/'summary.json').read_text())
    if hashlib.sha256(protocol_bytes).hexdigest()!=summary['protocol_sha256']:
        raise ValueError('saved field-correlator protocol bytes do not match summary')
    for name,digest in protocol['source_manifest'].items():
        if file_hash(directory/'source'/name)!=digest:
            raise ValueError('saved field evaluator source mismatch: '+name)
    audit_dir=directory.parent/'field_correlators_stats_v2'
    audit_protocol=json.loads((audit_dir/'protocol.json').read_text())
    audit_summary=json.loads((audit_dir/'summary.json').read_text())
    if not audit_summary['pass'] or file_hash(audit_dir/'protocol.json')!=audit_summary['protocol_sha256']:
        raise ValueError('independent field-correlator audit is absent or failed')
    if audit_protocol['original_protocol_sha256']!=summary['protocol_sha256'] or audit_protocol['source_observables_sha256']!=file_hash(directory/'observables.npz'):
        raise ValueError('independent audit does not describe these plotted data')
    for name,digest in audit_protocol['source_manifest'].items():
        if file_hash(audit_dir/'source'/name)!=digest:
            raise ValueError('independent audit source snapshot mismatch: '+name)
    saved_summary=summary['block_results'][str(block_size)]
    if not saved_summary['valid']:
        raise ValueError('field-correlator denominator/ratio was not accepted')
    with np.load(directory/'observables.npz',allow_pickle=False) as raw:
        radial=raw['radial'];phase=raw['phase']
        count=raw['pair'].shape[-1]+raw['angular'].shape[-1]+radial.shape[-1]
    if radial.shape[:2]!=phase.shape or radial.shape[-1]!=len(protocol['separations']):
        raise ValueError('radial/phase axes do not match the frozen protocol')
    if not np.isfinite(radial).all() or not np.isfinite(phase).all() or not np.allclose(abs(phase),1.):
        raise ValueError('finite bounded observables and unit phases are required')
    if phase.shape[1]%block_size or phase.shape[0]<2:
        raise ValueError('use equal within-chain blocks on at least two chains')
    cosine=phase.real
    def direct(mask):
        denominator=cosine[mask].mean()
        if abs(denominator)<8*np.finfo(float).eps:
            raise ValueError('unresolved signed denominator')
        full=np.mean(radial[mask]*cosine[mask,None],axis=0)/denominator
        removed=np.mean(radial[mask],axis=0)
        return np.concatenate((full,removed,full-removed))
    mask=np.ones(phase.shape,dtype=bool)
    estimate=direct(mask)
    replicas=[]
    for chain in range(phase.shape[0]):
        for first in range(0,phase.shape[1],block_size):
            mask[:]=True;mask[chain,first:first+block_size]=False
            replicas.append(direct(mask))
    replicas=np.asarray(replicas)
    centered=replicas-replicas.mean(axis=0)
    covariance=(len(replicas)-1)/len(replicas)*centered.T@centered
    nr=radial.shape[-1]
    indices=np.arange(count-nr,count)
    selected=np.concatenate((indices,count+indices,2*count+indices))
    with np.load(directory/f'block{block_size}.npz',allow_pickle=False) as saved:
        saved_estimate=saved['estimate'][selected]
        saved_covariance=saved['covariance'][np.ix_(selected,selected)]
        np.testing.assert_allclose(estimate,saved_estimate,atol=2e-13,rtol=2e-12)
        np.testing.assert_allclose(covariance,saved_covariance,atol=2e-16,rtol=2e-10)
        replay={'estimate_max_error':float(np.max(abs(estimate-saved_estimate))),
                'covariance_max_error':float(np.max(abs(covariance-saved_covariance)))}
    error=np.sqrt(np.maximum(np.diag(covariance),0))
    paths=[directory/'protocol.json',directory/'summary.json',directory/'observables.npz',directory/f'block{block_size}.npz',audit_dir/'protocol.json',audit_dir/'summary.json']
    return {'run':directory.parent.name,'directory':str(directory),'config':protocol['config'],
            'sampling_seed':protocol['sampling_seed'],'sample_count':int(phase.size),
            'block_size':block_size,'block_count':len(replicas),'separations':protocol['separations'],
            'full_WZ':estimate[:nr].tolist(),'WZ_removed':estimate[nr:2*nr].tolist(),
            'difference':estimate[2*nr:].tolist(),'paired_standard_error':error[2*nr:].tolist(),
            'paired_standard_error_ratios':(abs(estimate[2*nr:])/error[2*nr:]).tolist(),
            'joint_covariance_order':'full radial, removed radial, paired difference radial',
            'joint_covariance':covariance.tolist(),'protocol_sha256':summary['protocol_sha256'],
            'signed_denominator_snr':saved_summary['signed_denominator_snr'],
            'independent_field_audit':str(audit_dir/'summary.json'),'independent_replay':replay,'source_file_hashes':{str(p):file_hash(p) for p in paths}}


def run(base,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    base=Path(base);output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    rows=[radial_data(base/name/'field_correlators_v1') for name in RUNS]
    fig,axes=plt.subplots(1,3,figsize=(12.8,4.15),sharex=True)
    fig.subplots_adjust(left=.07,right=.99,bottom=.19,top=.82,wspace=.31)
    colours=['#687887','#1864a0','#1864a0','#9b5b18']
    for row,colour in zip(rows,colours):
        index={8:0,16:1,24:2}[row['config']['n']]
        ax=axes[index];order=row['config']['triangle_order']
        label=f"order {order}, seed {row['sampling_seed']}"
        ax.errorbar(row['separations'],1000*np.asarray(row['difference']),
                    yerr=1000*np.asarray(row['paired_standard_error']),
                    fmt='s--' if index==0 and order==3 else 'o-',
                    color=colour,lw=1.3,ms=4,capsize=3,label=label)
    for index,(ax,n,k) in enumerate(zip(axes,(8,16,24),(32,32,128))):
        ax.axhline(0,color='#555555',lw=.85)
        ax.set_title(fr'$n={n},\quad k={k}$',fontsize=11)
        ax.set_xlabel('Separation r');ax.set_xticks([.75,1.,1.5]);ax.set_xlim(.67,1.58)
        ax.set_ylabel(r'$10^3\,[G_{\mathrm{WZ}}(r)-G_{\mathrm{removed}}(r)]$')
        ax.grid(axis='y',alpha=.2)
        ax.legend(loc='best',fontsize=7.1,frameon=False)
        # Each panel retains its own y range so uncertainty is visible.
        ax.margins(y=.18)
    fig.suptitle('Direct matrix-field response to the Wess-Zumino term',fontsize=13)
    fig.text(.5,.025,'Paired block-jackknife errors (block 32); fixed finite square L=8.  The k=128 panel is a separate level.',
             ha='center',fontsize=8)
    for suffix in ('.png','.pdf'):
        fig.savefig(output.with_suffix(suffix),dpi=170)
    fig.savefig(output.with_name(output.name+'_preview').with_suffix('.png'),dpi=100)
    plt.close(fig)
    record={'scope':'Finite direct matrix-field WZ response; no primary identification, continuum limit or central-charge extraction.',
            'generated_utc':datetime.now(timezone.utc).isoformat(),
            'script_sha256':file_hash(__file__),'method':'Independent boolean-mask block deletion from saved radial observations and phases; signed cosines retained and paired differences formed in every replicate.',
            'plot_units':'1000 times the full-WZ minus WZ-removed radial matrix-pair correlation',
            'axes':'Independent y limits; same measured separations; no displacement/jitter',
            'cases':rows,'figures':{suffix:file_hash(output.with_suffix(suffix)) for suffix in ('.png','.pdf')}}
    output.with_name(output.name+'_data').with_suffix('.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps([{'run':r['run'],'difference':r['difference'],'error':r['paired_standard_error'],'sigma':r['paired_standard_error_ratios'],'replay':r['independent_replay']} for r in rows],indent=2))
    return record


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,default=Path('output/direct_wzw_followup'))
    parser.add_argument('--output',type=Path,default=Path('output/direct_wzw_followup/field_wz_response'))
    args=parser.parse_args();run(args.base,args.output)
