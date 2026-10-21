"""Measured CPU forward costs and scoped raw/conditional Monte Carlo checks.

Every raw draw samples Gaussian amplitudes and evaluates the saved polynomial
readouts. The two cosets use the SAME parent jets. Conditional J3J3 integrates
amplitudes on those exact same frequencies/phases; it is not a raw network
sample. Observed variance and tail diagnostics do not certify full-bank MSE.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time

# Apply CPU thread bounds before importing NumPy/SciPy in the runnable script.
# Importing the reusable functions does not alter a caller's process settings.
if __name__=='__main__':
    for variable in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[variable]='1'

import numpy as np
from scipy.optimize import nnls

from models import ROOT, build_models, content_hash
from probe_bank import POSITIONS
from direct_wzw_progress import progress_run, configuration_presence

sys.path.insert(0,str(ROOT/'width-alpha-analysis'))
from spectral import SpectralLaw
from shared_coefficients import independent_reference


class ReadoutProgram:
    """Sparse polynomial multiplication with reusable monomial prefixes."""
    def __init__(self, models):
        self.models=models
        self.operators=[]
        self.labels=[]
        self.output_slices={}
        for model in models:
            start=len(self.operators)
            operators=[*model['currents'],model['stress']]
            scales=[*model['current_scales'],1.]
            for label,poly,factor in zip([*model['current_labels'],'T'],operators,scales):
                self.labels.append(model['id']+':'+label)
                self.operators.append({mon:factor*complex(float(c[0]),float(c[1])) for mon,c in poly.items()})
            self.output_slices[model['id']]=slice(start,len(self.operators))
        monomials=set().union(*(set(poly) for poly in self.operators))
        self.monomials=sorted(set(prefix for mon in monomials for length in range(1,len(mon)+1)
                                  for prefix in [mon[:length]]),key=lambda mon:(len(mon),mon))
        self.needed=set(atom for mon in self.monomials for atom in mon)

    def evaluate(self,jets):
        shape=next(iter(jets.values())).shape
        cache={():np.ones(shape,complex)}
        for mon in self.monomials:
            cache[mon]=cache[mon[:-1]]*jets[mon[-1]]
        outputs=[]
        for operator in self.operators:
            value=np.zeros(shape,complex)
            for mon,coefficient in operator.items():
                value+=coefficient*cache[mon]
            outputs.append(value)
        return np.stack(outputs,axis=-1)


def draw_fields(model,needed,law,width,samples,positions,rng,*,conditional=True):
    """Literal finite sums; xi=-i sqrt(lambda) dphi, p=-beta, q=-gamma."""
    radius=law.draw_radii(rng,(samples,width))
    theta=rng.uniform(0,2*np.pi,radius.shape)
    frequency=radius*np.exp(1j*theta)
    eta=rng.uniform(0,2*np.pi,radius.shape)
    argument=2*np.real(frequency[:,:,None]*np.asarray(positions)[None,None,:])
    scalar_orders=sorted({d for kind,_,d in needed if kind=='s'})
    ghost_orders=sorted({d for kind,_,d in needed if kind!='s'})
    scalar_basis={d:-2j*np.sqrt(law.L/width)*radius[:,:,None]**(-law.alpha)*
                  frequency[:,:,None]**(d+1)*np.cos(argument+eta[:,:,None]+(d+1)*np.pi/2)
                  for d in scalar_orders}
    prefactor=np.sqrt(2*law.L/width)*radius**(.5-law.alpha)*np.exp(.5j*theta)
    cosine={d:prefactor[:,:,None]*frequency[:,:,None]**d*np.cos(argument+d*np.pi/2)
            for d in ghost_orders}
    sine={d:prefactor[:,:,None]*frequency[:,:,None]**d*np.sin(argument+d*np.pi/2)
          for d in ghost_orders}
    jets={}
    for kind,species in model['fields']:
        if kind=='s':
            amplitude=rng.normal(size=radius.shape)
            for d in scalar_orders:
                key=('s',species,d)
                if key in needed:
                    jets[key]=np.sqrt(float(model['lambdas'][species]))*np.einsum('sm,smp->sp',amplitude,scalar_basis[d])
        else:
            b=rng.normal(size=radius.shape);c=rng.normal(size=radius.shape)
            for d in ghost_orders:
                pkey,qkey=('p',species,d),('q',species,d)
                if pkey in needed:
                    jets[pkey]=np.einsum('sm,smp->sp',b,sine[d])+1j*np.einsum('sm,smp->sp',c,cosine[d])
                if qkey in needed:
                    jets[qkey]=-np.einsum('sm,smp->sp',b,cosine[d])-1j*np.einsum('sm,smp->sp',c,sine[d])
    if not conditional:
        return jets,None,None
    # Independent amplitude species have zero cross conditional covariance.
    # Common W gives one ghost covariance shared in value by all pairs.
    scalar_pair=np.sum(scalar_basis[0][:,:,0]*scalar_basis[0][:,:,1],axis=1)
    pp=np.sum(sine[0][:,:,0]*sine[0][:,:,1]-cosine[0][:,:,0]*cosine[0][:,:,1],axis=1)
    pq=np.sum(-sine[0][:,:,0]*cosine[0][:,:,1]+cosine[0][:,:,0]*sine[0][:,:,1],axis=1)
    return jets,scalar_pair,-pp*pp-pq*pq


def cartan_conditional(model,scalar_pair,ghost_pair):
    current=model['currents'][2]
    scalar_coefficient=0j;ghost_coefficient=0j
    for mon,c in current.items():
        coefficient=complex(float(c[0]),float(c[1]))*model['current_scales'][2]
        if len(mon)==1 and mon[0][0]=='s' and mon[0][2]==0:
            scalar_coefficient+=coefficient**2*float(model['lambdas'][mon[0][1]])
        elif len(mon)==2 and mon[0][0]=='p' and mon[1][0]=='q' and mon[0][1]==mon[1][1] and mon[0][2]==mon[1][2]==0:
            ghost_coefficient+=coefficient**2
        else:
            raise ValueError('Conditional audit deliberately supports a Cartan linear/quadratic current only.')
    return scalar_coefficient*scalar_pair+ghost_coefficient*ghost_pair


def summary(draws):
    draws=np.asarray(draws,complex);n=len(draws)
    chunks=np.array_split(draws,4)
    return {'samples':n,'mean':[float(draws.real.mean()),float(draws.imag.mean())],
            'se_real':float(draws.real.std(ddof=1)/np.sqrt(n)),
            'se_imag':float(draws.imag.std(ddof=1)/np.sqrt(n)),
            'complex_variance':float(np.var(draws,ddof=1)),
            'maximum_absolute_draw':float(np.max(abs(draws))),
            'top_one_percent_absolute_mass_fraction':float(np.sum(np.sort(abs(draws))[-max(1,int(np.ceil(.01*n))):])/max(np.sum(abs(draws)),np.finfo(float).tiny)),
            'quarter_means':[[float(v.real.mean()),float(v.imag.mean())] for v in chunks]}


def measured_timing(provider,program,individual,law,width,repeats,batch,seed):
    rng=np.random.default_rng(seed)
    jets,_,_=draw_fields(provider,program.needed,law,width,batch,POSITIONS[0],rng,conditional=False)
    program.evaluate(jets)  # One declared warm-up, excluded from timed repeats.
    rows=[]
    for _ in range(repeats):
        before=time.perf_counter()
        jets,_,_=draw_fields(provider,program.needed,law,width,batch,POSITIONS[0],rng,conditional=False)
        fields=time.perf_counter()-before
        timings={}
        for name,readout in individual.items():
            before=time.perf_counter();readout.evaluate(jets)
            timings[name]=time.perf_counter()-before
        before=time.perf_counter();program.evaluate(jets)
        joint=time.perf_counter()-before
        rows.append({'fields_seconds':fields,'individual_readout_seconds':timings,'joint_readout_seconds':joint})
    result={'width':width,'networks_per_repeat':batch,'repeats':rows,'summary':{}}
    for name in individual:
        values=np.array([row['fields_seconds']+row['individual_readout_seconds'][name] for row in rows])/batch
        result['summary'][name]={'median_seconds_per_network':float(np.median(values)),
                                 'q25':float(np.quantile(values,.25)),'q75':float(np.quantile(values,.75)),
                                 'median_fields_seconds_per_network':float(np.median([row['fields_seconds'] for row in rows])/batch),
                                 'median_readout_seconds_per_network':float(np.median([row['individual_readout_seconds'][name] for row in rows])/batch)}
    if len(individual)>1:
        values=np.array([row['fields_seconds']+row['joint_readout_seconds'] for row in rows])/batch
        result['summary']['B23+B32_joint']={'median_seconds_per_network':float(np.median(values)),
                                           'q25':float(np.quantile(values,.25)),'q75':float(np.quantile(values,.75))}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--widths',type=int,nargs='+',default=[64,256,1024,4096])
    parser.add_argument('--pilot-samples',type=int,default=128)
    parser.add_argument('--validation-samples',type=int,default=512)
    parser.add_argument('--batch',type=int,default=16)
    parser.add_argument('--repeats',type=int,default=7)
    parser.add_argument('--require-relay',action='store_true')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    models=build_models();law=SpectralLaw(0.,.15,.03,20.,'smooth-ir',order=32)
    providers=[('A23',[models['A23']]),('A32',[models['A32']]),('parent',[models['B23'],models['B32']])]
    protocol={'law':asdict(law),'positions':[[z.real,z.imag] for z in POSITIONS[0]],'widths':args.widths,
              'pilot_samples':args.pilot_samples,'validation_samples':args.validation_samples,'batch':args.batch,
              'timing_repeats':args.repeats,'pilot_seed':2026101401,'validation_seed':2026101402,
              'timing_seed':2026101403,'ghosts':'draft asymmetric','sharing':'all W shared within each provider; scalar phase common',
              'across_model_coupling':'A23,A32,parent independent; B23/B32 exact same parent draws',
              'across_width_coupling':'independent spawned streams, no unequal-width sharing assumption',
              'readout_hashes':{name:model['readout_hash'] for name,model in models.items()},
              'timing_scope':'RNG+exact radial rejection+all needed elementary jets; full polynomial readouts separately; construction/compile excluded',
              'conditional_estimator_excluded_from_forward_timing':True,
              'intra_process_blas_threads':1,'source_hashes':{path.name:hashlib.sha256(path.read_bytes()).hexdigest()
                 for path in [Path(__file__),Path(__file__).with_name('models.py'),ROOT/'width-alpha-analysis'/'spectral.py']}}
    protocol['protocol_hash']=content_hash(protocol)
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n',encoding='utf-8')
    result={'protocol_hash':protocol['protocol_hash'],'configuration_present':configuration_presence(),
            'timings':{},'sampling':{},'scope':'Observed raw and conditional J3J3 sampling only; no full-bank MSE or rare-event resolution claim.'}
    arrays={};start=time.perf_counter()
    def save():
        (args.output/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        np.savez_compressed(args.output/'raw_and_conditional.npz',**arrays)
    with progress_run('Reciprocal cosets: actual forward cost',
             'CPU raw network readouts, independent validation and same-feature conditional checks',
             require_connected=args.require_relay,close_timeout=5) as progress:
        result['relay_connected']=progress.wait_connected(timeout=10)
        result['blas_thread_bounds_configured_before_import']=all(os.environ.get(name)=='1' for name in
             ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'))
        coefficient_bank={}
        with progress.task('Independent J3 finite references',total=4,unit='models') as task:
            for name,model in models.items():
                coefficient_bank[name]=independent_reference([model['currents'][2]]*2,model['lambdas'],POSITIONS[0][:2],law)*model['current_scales'][2]**2
                arrays[name+'_J3_coefficients']=coefficient_bank[name];task.advance()
        with progress.task('Measured forward cells',total=len(providers)*len(args.widths),unit='cells') as task:
            for provider_index,(provider_name,group) in enumerate(providers):
                program=ReadoutProgram(group);individual={m['id']:ReadoutProgram([m]) for m in group}
                result['timings'][provider_name]=[]
                for width_index,width in enumerate(args.widths):
                    cell=100*provider_index+width_index
                    timing=measured_timing(group[0],program,individual,law,width,args.repeats,args.batch,
                                            np.random.SeedSequence([protocol['timing_seed'],cell]))
                    result['timings'][provider_name].append(timing)
                    for split,count in [('pilot',args.pilot_samples),('validation',args.validation_samples)]:
                        rng=np.random.default_rng(np.random.SeedSequence([protocol[split+'_seed'],cell]))
                        outputs=[];conditional={m['id']:[] for m in group}
                        for offset in range(0,count,args.batch):
                            samples=min(args.batch,count-offset)
                            jets,scalar_pair,ghost_pair=draw_fields(group[0],program.needed,law,width,samples,POSITIONS[0],rng)
                            outputs.append(program.evaluate(jets))
                            for model in group:
                                conditional[model['id']].append(cartan_conditional(model,scalar_pair,ghost_pair))
                        output=np.concatenate(outputs)
                        for model in group:
                            name=model['id'];local=output[:,:,program.output_slices[name]]
                            values=local[:,0,2]*local[:,1,2]
                            estimate=np.concatenate(conditional[name])
                            exact=np.polynomial.polynomial.polyval(1/width,coefficient_bank[name])
                            key=f'{name}_m{width}_{split}'
                            arrays[key+'_readouts']=local;arrays[key+'_conditional_J3J3']=estimate
                            row={'raw':summary(values),'conditional_amplitudes':summary(estimate),
                                 'paired_raw_minus_conditional':summary(values-estimate),
                                 'finite_reference':[float(exact.real),float(exact.imag)],
                                 'observed_variance_ratio_raw_over_conditional':float(np.var(values,ddof=1)/max(np.var(estimate,ddof=1),np.finfo(float).tiny))}
                            result['sampling'][key]=row
                    task.advance();save()
        result['cost_fits']={}
        for name in [*models,'B23+B32_joint']:
            data=[(cell['width'],cell['summary'][name]['median_seconds_per_network'])
                  for rows in result['timings'].values() for cell in rows if name in cell['summary']]
            x=np.array([row[0] for row in data]);y=np.array([row[1] for row in data])
            fit,residual=nnls(np.column_stack([np.ones(len(x)),x]),y)
            result['cost_fits'][name]={'form':'seconds=a+b*m, nonnegative least squares of observed medians',
                                      'a':float(fit[0]),'b':float(fit[1]),'residual_norm':float(residual),
                                      'valid_width_range':[int(x.min()),int(x.max())],
                                      'scope':'descriptive interpolation of this implementation/batch/law; no extrapolated learning-speed claim'}
        save()
    result['relay_flush_ok']=progress.flush_ok;result['relay_shutdown_timeout']=progress.shutdown_timeout_used
    result['seconds']=time.perf_counter()-start;save()
    print(json.dumps({'seconds':result['seconds'],'relay_connected':result['relay_connected'],
                      'relay_flush_ok':result['relay_flush_ok'],'protocol_hash':protocol['protocol_hash']}))


if __name__=='__main__':
    main()
