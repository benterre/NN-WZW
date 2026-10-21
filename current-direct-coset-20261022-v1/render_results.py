"""Publication panels through the current Figure Studio export pipeline."""
import os
for _k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[_k]="1"
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from ensemble_adapter import HERE,sha
from run_study import DATA,jwrite
from figure_studio.rendering import RenderedFigure,export_figure
from figure_studio.specification import FigureSpec
from direct_wzw_progress import progress_run

COLORS={"W":"#0072b2","C":"#d55e00"}


def read(name):return json.loads((DATA/name).read_text())


def figure(columns=1,width=6.4,height=2.8):
    f=Figure(figsize=(width,height),layout="constrained");FigureCanvasAgg(f)
    axes=np.atleast_1d(f.subplots(1,columns))
    for ax in axes:ax.tick_params(direction="in");ax.spines[['top','right']].set_visible(False)
    return f,axes


def save(fig,axes,name,sources,caption):
    # Labels, captions, legends and panel lettering are supplied by LaTeX.
    assert not any(ax.get_title() or ax.get_legend() for ax in axes)
    provenance=dict(source_sha256={str(p.relative_to(HERE)):sha(p) for p in sources},
        renderer_sha256=sha(__file__),colors=COLORS,caption=caption,
        title_subtitle_legend_panel_letters=False,method="fresh study arrays; six saved alpha points joined for readability, no new optimization")
    rendered=RenderedFigure(fig,provenance,list(axes),[],[])
    for suffix in ("pdf","png"):export_figure(rendered,HERE/"figures"/f"{name}.{suffix}",dpi=300,overwrite=True)
    return dict(file=name,**provenance)


def main():
    spec=FigureSpec();mpl.rcParams.update({'font.family':spec.font_family,'mathtext.fontset':spec.math_font,
        'font.size':10,'axes.labelsize':11,'xtick.direction':'in','ytick.direction':'in','text.usetex':False})
    records=[]
    with progress_run("Current W/C: final figure exports",
        "Figure Studio PDF/PNG export; labels and interpretation supplied outside graphics",close_timeout=5) as reporter:
        connected=reporter.wait_connected(timeout=10)
        with reporter.task("Scientific figure panels",total=7,unit="figures") as task:
            geometry=read("geometry/results.json")
            fig,axes=figure(3,9.0)
            for ax,case in zip(axes,["continuum","symmetric_Gaussian","symmetric_L256_a0"]):
                row=next(x for x in geometry if x['case']==case)
                for n in ("W","C"):
                    s=np.array(row['models'][n]['singular_values']);ax.semilogy(np.arange(1,len(s)+1),s,'o-',ms=3,color=COLORS[n])
                    ax.axhline(row['models'][n]['rank_threshold'],color=COLORS[n],lw=.7,ls=':')
                ax.set(xlabel='Response mode',ylabel='Singular value of $A_X$',xlim=(.5,20.5),ylim=(1e-17,1e7))
                ax.set_xticks([1,5,10,15,20])
            records.append(save(fig,axes,'response_spectra',[DATA/'geometry/results.json'],
                'Left to right: continuum, R3 Gaussian, R3 L=256 alpha=0. Blue W; orange C. Dotted lines are the corresponding rank thresholds; identical axes.'))
            task.advance()
            tt=read('tt_diagnostic/results.json');bias=read('bias/results.json')
            fig,axes=figure(3,9.0)
            for n in ('W','C'):
                t=sorted([x for x in tt if x['name']==n and x['regulator']=='symmetric' and x['L']==256],key=lambda x:x['alpha'])
                b=sorted([x for x in bias if x['name']==n and x['regulator']=='symmetric'],key=lambda x:x['alpha'])
                axes[0].semilogy([x['alpha'] for x in t],[x['primary_E_TT'] for x in t],'o-',color=COLORS[n],ms=3)
                axes[0].semilogy([x['alpha'] for x in t],[x['validation_E_TT'] for x in t],'s--',color=COLORS[n],ms=3)
                for j,key in ((1,'width_correction_RMS'),(2,'total_residual_RMS')):
                    axes[j].semilogy([x['alpha'] for x in b],[next(v[key] for v in x['settings'] if v['L']==256) for x in b],'o-',color=COLORS[n],ms=3)
            for ax,ylabel in zip(axes,['$E_{TT}$','Width correction RMS','Continuum residual RMS']):
                ax.set(xlabel=r'$\alpha$',ylabel=ylabel,xlim=(0,1));ax.set_xticks([0,.5,1])
            records.append(save(fig,axes,'alpha_objectives',[DATA/'tt_diagnostic/results.json',DATA/'bias/results.json'],
                'R3 L=256. Blue W; orange C. TT solid circles: 64 primary pairs; dashed squares: reserved 16. Other panels use the distinct 104-real-coordinate metric. Six frozen alpha points only.'))
            task.advance()
            arrays=np.load(DATA/'geometry/arrays.npz');row=next(x for x in geometry if x['case']=='symmetric_L256_a0')
            direction=arrays['symmetric_L256_a0_extra_C_observable_direction'];u=arrays['symmetric_L256_a0_W_U']
            fig,axes=figure(2,8.2)
            axes[0].plot(np.arange(104),direction,color=COLORS['C'],lw=1)
            axes[0].plot(np.arange(104),u@(u.T@direction),color=COLORS['W'],lw=.8)
            axes[0].set(xlabel='Real observable coordinate',ylabel='Unit displacement')
            for n in ('W','C'):
                mass=row['models'][n]['target_mass'];axes[1].semilogy(np.arange(1,len(mass)+1),np.maximum(mass,1e-30),'o-',color=COLORS[n],ms=3)
            axes[1].set(xlabel='Resolved response mode',ylabel='Fraction of target squared norm')
            records.append(save(fig,axes,'accessibility',[DATA/'geometry/arrays.npz',DATA/'geometry/results.json'],
                'R3 L=256 alpha=0. Left: unit C response displacement (orange) and its W projection (blue), in the declared observable metric. Right: continuum-target weight in ordered resolved response modes.'))
            task.advance()
            controls=read('calibration/local_controls.json');traces=np.load(DATA/'calibration/trajectories.npz')
            fig,axes=figure(2,8.2)
            for n in ('W','C'):
                for amplitude,style in ((.01,'-'),(.001,'--'),(.0001,':')):
                    tr=traces[f'{n}_symmetric_L256_local{amplitude:g}_trace']
                    axes[0].semilogy(tr[:,0],tr[:,3]/max(tr[0,1],1e-300),style,color=COLORS[n])
                    axes[1].semilogy(tr[:,0],np.maximum(tr[:,4],1e-16),style,color=COLORS[n])
            axes[0].set(xlabel='Gradient step',ylabel='Linear prediction error / initial RMS')
            axes[1].set(xlabel='Gradient step',ylabel='Relative response-kernel drift')
            records.append(save(fig,axes,'local_dynamics',[DATA/'calibration/trajectories.npz',DATA/'calibration/local_controls.json'],
                'Centered own-output R3 L=256 tests. Blue W; orange C. Initial tangent parameter amplitudes 0.01 solid, 0.001 dashed, 0.0001 dotted; 40 steps. These are not common-continuum fits.'))
            task.advance()
            sampling=read('sampling/results.json');noise=read('conditional_noise/results.json')
            fig,axes=figure(2,8.2)
            for n in ('W','C'):
                for estimator,style in (('literal network products','--'),('amplitude-conditional shared-bank','-')):
                    cells=sorted([x for x in sampling if x['name']==n and x['regulator']=='symmetric' and x['L']==256 and x['estimator']==estimator],key=lambda x:x['alpha'])
                    axes[0].semilogy([x['alpha'] for x in cells],[x['RMS_sampling_SE'] for x in cells],'o'+style,color=COLORS[n],ms=3)
                alphas=sorted({x['alpha'] for x in noise});med=[];lo=[];hi=[]
                for alpha in alphas:
                    v=[np.sqrt(x['variance_complex']/(2*4096)) for x in noise if x['name']==n and x['regulator']=='symmetric' and x['L']==256 and x['alpha']==alpha and x['power']==18]
                    med.append(np.median(v));lo.append(min(v));hi.append(max(v))
                axes[1].semilogy(alphas,med,'o-',color=COLORS[n],ms=3)
                axes[1].fill_between(alphas,lo,hi,color=COLORS[n],alpha=.15)
            for ax in axes:ax.set(xlabel=r'$\alpha$',ylabel='RMS SE for 4096 estimates',xlim=(0,1));ax.set_xticks([0,.5,1])
            records.append(save(fig,axes,'cartan_fluctuations',[DATA/'sampling/results.json',DATA/'conditional_noise/results.json'],
                'R3 L=256, normalized Cartan product. Left: empirical SE, raw dashed and amplitude-conditional solid. Right: conditional Hoeffding variance prediction, with spread across four independent one-neuron moment integrations (not a confidence interval). Blue W; orange C.'))
            task.advance()
            radial=read('radial_sampling/variances.json');audit=read('sampling/precision_audit.json')['rows']
            fig,axes=figure(2,8.4)
            for n in ('W','C'):
                raw=next(x for x in sampling if x['name']==n and x['regulator']=='symmetric' and x['L']==4096 and x['alpha']==.5 and x['estimator']=='literal network products')
                amp=next(x for x in audit if x['name']==n and x['regulator']=='symmetric' and x['L']==4096 and x['alpha']==.5)
                values=[raw['RMS_sampling_SE'],amp['predicted_RMS_SE_for_executed_samples']]
                for estimator in ('radius-conditional','residual radial'):
                    v=next(x for x in radial if x['name']==n and x['regulator']=='symmetric' and x['L']==4096 and x['alpha']==.5 and x['order']==56 and x['estimator']==estimator)
                    values.append(np.sqrt(v['variance_complex']/8192))
                axes[0].semilogy(range(4),values,'o-',color=COLORS[n],ms=4)
                for L,style in ((256,'-'),(4096,'--')):
                    cells=sorted([x for x in radial if x['name']==n and x['regulator']=='symmetric' and x['L']==L and x['order']==56 and x['estimator']=='residual radial'],key=lambda x:x['alpha'])
                    axes[1].semilogy([x['alpha'] for x in cells],[np.sqrt(x['variance_complex']/8192) for x in cells],'o'+style,color=COLORS[n],ms=3)
            axes[0].set_xticks(range(4),['Literal','Amp.','Radius','Residual'])
            axes[0].set(xlabel='Estimator',ylabel='RMS SE for 4096 estimates')
            axes[1].set(xlabel=r'$\alpha$',ylabel='RMS SE for 4096 estimates',xlim=(0,1));axes[1].set_xticks([0,.5,1])
            for ax in axes:ax.axhline(.03,color='.5',ls=':',lw=.8)
            records.append(save(fig,axes,'estimator_variance',[DATA/'sampling/results.json',DATA/'sampling/precision_audit.json',DATA/'radial_sampling/variances.json'],
                'Blue W; orange C. Left: R3 L=4096 alpha=0.5, literal-network empirical SE, followed by integrated-variance amplitude-, radius-, and residual-radial estimator SEs. The literal variance is not tail certified. Right: residual-radial SE versus the six frozen alpha points, L=256 solid and L=4096 dashed. Dotted grey is the 0.03 finite-law uncertainty gate. All estimates target each presentation\'s unchanged finite mean; deterministic integration error is not a network fluctuation.'))
            task.advance()
            timings=read('benchmark/results.json');fig,axes=figure(1,8.2,3.0)
            keys=['current_construction','denominator_affine_preprocessing','finite_moment_and_gain_compilation',
                'radial_setup_and_population_coefficients','1000_warm_population_banks',
                '200_warm_population_Jacobians','all_optimizer_work','fresh_position_integration_and_evaluation']
            labels=['Fields','Affine','Compile','Radial','1000 y','200 D','Fit','Fresh']
            for offset,n in ((-.18,'W'),(.18,'C')):
                a=np.array([[x['phase_seconds'][k] for k in keys] for x in timings if x['name']==n])
                if n=='W':a[:,1]=np.nan  # No denominator-affine workload in W.
                axes[0].bar(np.arange(len(keys))+offset,np.median(a,axis=0),width=.34,color=COLORS[n])
                axes[0].vlines(np.arange(len(keys))+offset,a.min(axis=0),a.max(axis=0),color='black',lw=.6)
            axes[0].set(yscale='log',ylabel='Elapsed seconds');axes[0].set_xticks(range(len(keys)),labels)
            records.append(save(fig,axes,'workload_times',[DATA/'benchmark/results.json'],
                'R3 L=256 alpha=0, fresh sequential single-thread CPU workers. Blue W; orange C. Median and observed range of three repeats; exact phase definitions and failed accuracy gates are in the report. Warm phases are already compiled population evaluations.'))
            task.advance()
    jwrite(HERE/'figures/manifest.json',records)
    jwrite(DATA/'figure_lifecycle.json',dict(relay_connected=connected,relay_flush_ok=reporter.flush_ok))


if __name__=='__main__':main()
