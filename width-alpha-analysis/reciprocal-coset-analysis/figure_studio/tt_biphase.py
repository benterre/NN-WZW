"""TT coefficient fits and two-presentation maps, computed entirely in RAM.

Uses the audited Gaussian evaluator, finite-feature quadrature and complex
least-squares fitter. It changes no field, regulator, or normal-ordering law.
Only a small reproducibility recipe is persistent; per-point arrays are not.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "section4_full_exp_sweep_20261019_v1"
OUTPUT = ROOT / "tt_coefficient_biphase_20261020"
REGULATORS = ("exponential", "smooth-ir", "symmetric")
MODES = ("shared", "independent-pairs")
MODELS = ("A23", "B23")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def configuration():
    protocol = json.loads((CAMPAIGN / "protocol.json").read_text())
    if (CAMPAIGN / "grids.npz").exists():
        with np.load(CAMPAIGN / "grids.npz", allow_pickle=False) as data:
            arrays = {key: data[key] for key in ("alpha", "width", "disk_primary", "disk_validation")}
    else:
        arrays = regenerate_grids(protocol)
    return protocol, arrays


def regenerate_grids(protocol):
    """Reproduce the frozen design in RAM, without retaining a numerical dataset.

    This is the original campaign's seeded design and integer-grid algorithm;
    cleanup checked every value against the saved arrays before removing them.
    """
    from grid_tools import width_grid, alpha_grid
    widths = {int(v) for v in width_grid(153, 65536) if v >= 4}
    mandatory = {2**j for j in range(2, 17)}
    while len(widths) > 150:
        ordered = sorted(widths)
        choices = [(np.log(ordered[i+1]/ordered[i-1]), ordered[i])
                   for i in range(1, len(ordered)-1) if ordered[i] not in mandatory]
        widths.remove(min(choices)[1])
    while len(widths) < 150:
        ordered = np.array(sorted(widths))
        gaps = np.where(np.diff(ordered)>1, np.log(ordered[1:]/ordered[:-1]), -1)
        i = int(np.argmax(gaps))
        widths.add(max(int(ordered[i])+1, min(int(ordered[i+1])-1,
            round(float(np.sqrt(ordered[i]*ordered[i+1]))))))
    alphas = alpha_grid(-.25, 1.25, 61)
    if protocol['version'] == 2:
        alphas = np.r_[np.arange(-5., -.25, .125),
                       np.asarray(protocol['previous_alpha']), np.arange(1.375, 5.001, .125)]
    if protocol['version'] not in (1, 2):
        raise ValueError('No regeneration recipe for this campaign version')
    assert len(alphas) == protocol['alpha_count']
    assert len(widths) == protocol['width_count']
    rng = np.random.default_rng(protocol['seed'])
    pairs = np.sqrt(rng.random((80, 2))) * np.exp(2j*np.pi*rng.random((80, 2)))
    return dict(alpha=alphas, width=np.array(sorted(widths), dtype=np.int64),
                disk_primary=pairs[:64], disk_validation=pairs[64:])


def regenerate_tt(model, mode):
    """Compile the unchanged current stress readout, without an on-disk cache."""
    from models import build_models
    from shared_coefficients import compile_observable
    current = build_models()[model]
    expression = compile_observable([current['stress']]*2, current['lambdas'],
        sharing=mode, ghost_convention='draft',
        scalar_phases='shared' if mode == 'shared' else 'independent')
    degree = max((sum(map(len, groups))//2-1 for groups in expression.expression), default=0)
    return expression, 1., degree


@lru_cache(maxsize=4)
def compiled_tt(mode):
    protocol, _ = configuration()
    result = []
    for model in MODELS:
        spec = next(s for s in protocol["compiled"]
                    if s["model"] == model and s["observable"] == "TT" and s["sharing"] == mode)
        if not Path(spec['path']).exists():
            result.append(regenerate_tt(model, mode))
            continue
        if sha(spec["path"]) != spec["sha256"]:
            raise ValueError("Frozen TT readout cache changed")
        expression, factor = pickle.loads(Path(spec["path"]).read_bytes())
        result.append((expression, factor, spec["degree"]))
    return result


def continuum_tt(positions):
    """Comparison reference only; never supplies numerical neural moments."""
    z, w = np.asarray(positions).T
    return .9 / (z-w)**4


def log_rms(values, axis=-1):
    """Complex RMS in base-ten logs, without squaring huge coefficients."""
    with np.errstate(divide="ignore"):
        logs = 2*np.log(abs(values))
    return (logsumexp(logs, axis=axis)-np.log(values.shape[axis]))/(2*np.log(10.))


def evaluate(coefficient, widths):
    """Original Horner ordering; axes degree, alpha, position -> alpha,L,position."""
    widths=np.asarray(widths)
    result = np.zeros((coefficient.shape[1], len(widths), coefficient.shape[2]), complex)
    for row in coefficient[::-1]:
        result = result / widths[None,:,None] + row[:,None,:]
    return result


def gaussian_bank(regulator, epsilon, positions, order=40):
    from gaussian_paths import GaussianReadoutEvaluator
    expressions = compiled_tt("shared")
    answer = np.empty((2, len(positions)), complex)
    for i, pair in enumerate(positions):
        evaluator = GaussianReadoutEvaluator(pair, ir=.01, uv=1000., epsilon=epsilon,
                                            regulator=regulator, order=order)
        for mi, (expression, factor, _) in enumerate(expressions):
            answer[mi,i] = evaluator.evaluate(expression)*factor
    return answer


def optimize_epsilon(job):
    """One common epsilon for A/B and both pool laws, fixed before width fits.

    Minimize the average squared *complex* Gaussian error over both readouts
    and the 64 fixed pairs. Search all coarse local basins, not one assumed
    monotone path. Epsilon=0 is checked as a finite-annulus boundary control.
    """
    regulator, count, nodes = job
    _, grid = configuration()
    positions = grid["disk_primary"][:count]
    target = continuum_tt(positions)
    cache = {}
    def objective(epsilon):
        key = float(epsilon)
        if key not in cache:
            mean = gaussian_bank(regulator, key, positions)
            difference = mean-target[None,:]
            cache[key] = float(2*log_rms(difference.reshape(-1)))
        return cache[key]
    log_axis = np.linspace(np.log(1e-7), np.log(2.), nodes)
    scores = np.array([objective(np.exp(x)) for x in log_axis])
    candidates = [(objective(0.), 0.)]
    candidates.extend((float(f), float(np.exp(x))) for x,f in zip(log_axis,scores))
    basins = [i for i in range(1,len(scores)-1) if scores[i]<=scores[i-1] and scores[i]<=scores[i+1]]
    for i in basins:
        result = minimize_scalar(lambda x:objective(np.exp(x)), method="bounded",
                                 bounds=(log_axis[i-1],log_axis[i+1]),
                                 options={"xatol":2e-5, "maxiter":50})
        if not result.success:
            raise RuntimeError(f"Epsilon search failed: {regulator}")
        candidates.append((float(result.fun),float(np.exp(result.x))))
    best, epsilon = min(candidates)
    fine = gaussian_bank(regulator, epsilon, positions, order=56)
    coarse = gaussian_bank(regulator, epsilon, positions, order=40)
    order_difference = float(np.max(abs(fine-coarse)/np.maximum(1.,abs(fine))))
    # Independent positions are evaluation only; they do not retune epsilon.
    validation = grid["disk_validation"]
    held = gaussian_bank(regulator, epsilon, validation, order=56)
    return dict(regulator=regulator, epsilon=epsilon, objective_log10_M=best,
        objective="mean over presentations A23/B23 and 64 fixed pairs of |mu_infinity-target|^2",
        primary_pairs=count, positive_search=[1e-7,2.], coarse_nodes=nodes,
        boundary_zero_checked=True, zero_log10_M=objective(0.),
        local_basins_refined=len(basins), objective_calls=len(cache),
        positive_search_boundary=bool(epsilon in (float(np.exp(log_axis[0])),float(np.exp(log_axis[-1])))),
        per_model_log10_M=(2*log_rms(fine-target[None,:])).tolist(),
        validation_per_model_log10_M=(2*log_rms(held-continuum_tt(validation)[None,:])).tolist(),
        maximum_scaled_order40_56_change=order_difference,
        pool_rule="Gaussian limit independent of frequency sharing; same epsilon in both columns",
        optimizer_scope="Numerical searched-range minimum, not a proof of global optimality")


def choose_epsilons(progress, workers=3, count=64, nodes=49):
    with progress.task("Choose matched epsilon from the Gaussian TT error",total=3,unit="regulators") as task:
        with ProcessPoolExecutor(max_workers=min(workers,3)) as pool:
            futures={pool.submit(optimize_epsilon,(r,count,nodes)):r for r in REGULATORS}
            results={}
            for future in as_completed(futures):
                result=future.result(); results[result["regulator"]]=result; task.advance()
    return results


def coefficient_pair(job):
    """Compute all alpha nodes, both models and both sharing modes at one pair."""
    regulator, epsilon, index, alphas, orders = job
    from radial_cache import CachedRadialEvaluator
    _, grid = configuration()
    pair = grid["disk_primary"][index]
    result = np.zeros((2,2,2,6,len(alphas)),complex)
    arithmetic = np.zeros_like(result.real)
    for qi,order in enumerate(orders):
        evaluator = CachedRadialEvaluator(alphas,pair,ir=.01,uv=1000.,epsilon=epsilon,
            regulator=regulator,order=order,max_cache_bytes=128*1024**2)
        for mode_index,mode in enumerate(MODES):
            for mi,(expression,factor,_) in enumerate(compiled_tt(mode)):
                values, detail = evaluator.coefficients(expression)
                result[qi,mode_index,mi,:len(values)] = values*factor
                arithmetic[qi,mode_index,mi,:len(values)] = detail["roundoff_indicator"]*abs(factor)
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite TT coefficient integral")
    return regulator,index,result,arithmetic


def a23_pair(job):
    """Fast regeneration of the displayed direct readout, without hidden B work."""
    regulator,epsilon,index,alpha,orders=job
    from radial_cache import CachedRadialEvaluator
    pair=configuration()[1]["disk_primary"][index]
    values=np.zeros((2,2,6,len(alpha)),complex)
    for qi,order in enumerate(orders):
        evaluator=CachedRadialEvaluator(alpha,pair,ir=.01,uv=1000.,epsilon=epsilon,
            regulator=regulator,order=order,max_cache_bytes=128*1024**2)
        for mi,mode in enumerate(MODES):
            expression,factor,_=compiled_tt(mode)[0]
            coefficient,_=evaluator.coefficients(expression)
            values[qi,mi,:len(coefficient)]=coefficient*factor
    return regulator,index,values


def generate_a23_maps(epsilons,progress,workers=8,regulators=REGULATORS,modes=MODES):
    """Regenerate only A23 after the complete A/B comparison found no B winner."""
    sys.path.insert(0,str(CAMPAIGN))
    from fit_coefficients import fixed_intercept_fit
    grid=configuration()[1];alpha,widths=grid["alpha"],grid["width"]
    records={r:np.zeros((2,2,6,len(alpha),64),complex) for r in regulators}
    jobs=[(r,epsilons[r]["epsilon"],i,alpha,(24,40)) for r in regulators for i in range(64)]
    with progress.task("Regenerate displayed A23 TT only",total=len(jobs),unit="pairs") as task:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for future in as_completed([pool.submit(a23_pair,job) for job in jobs]):
                r,i,value=future.result();records[r][...,i]=value;task.advance()
    maps={}
    for r in regulators:
        for mode in modes:
            mi=MODES.index(mode)
            c=records[r][1,mi];mu=evaluate(c,widths)
            fit=fixed_intercept_fit(mu,c[0],widths,1)
            fitted=np.zeros_like(c);fitted[1]=fit["coefficients"][0]
            correction=evaluate(fitted,widths)
            maps[r,mode]=dict(alpha=alpha,widths=widths,log_rms=log_rms(correction)[None,...],
                winner=np.zeros((len(alpha),len(widths)),np.uint8),
                ambiguous=np.zeros((len(alpha),len(widths)),bool),epsilon=epsilons[r]["epsilon"],
                diagnostics=[dict(model="A23",degree=1,
                    maximum_scaled_refinement=float(np.max(abs(c-records[r][0,mi])/np.maximum(1.,abs(c)))),
                    fit_max_scaled=float(fit["train_max"].max()/max(1.,float(abs(mu).max()))))])
    return maps


def generate_maps(epsilons, progress, workers=8, count=64, alphas=None, widths=None, cancel=None,
                  regulators=REGULATORS, modes=MODES):
    """Integrate, refit and reduce in RAM; no per-point result files are written."""
    sys.path.insert(0,str(CAMPAIGN))
    from fit_coefficients import fixed_intercept_fit
    _,grid=configuration()
    alphas=grid["alpha"] if alphas is None else np.asarray(alphas)
    widths=grid["width"] if widths is None else np.asarray(widths)
    orders=(24,40)
    records={r:np.zeros((2,2,2,6,len(alphas),count),complex) for r in regulators}
    floors={r:np.zeros_like(value.real) for r,value in records.items()}
    jobs=[(r,epsilons[r]["epsilon"],i,alphas,orders) for r in regulators for i in range(count)]
    with progress.task("TT coefficients at the fixed random pairs",total=len(jobs),unit="pairs") as task:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(coefficient_pair,job) for job in jobs]
            for future in as_completed(futures):
                if cancel is not None and cancel.is_set():
                    for queued in futures:queued.cancel()
                    raise InterruptedError("TT generation cancelled")
                regulator,index,value,arithmetic=future.result()
                records[regulator][...,index]=value; floors[regulator][...,index]=arithmetic
                task.advance()
    maps={}
    with progress.task("Refit complex coefficients and form RMS corrections",total=len(regulators)*len(modes),unit="panels") as task:
        for r in regulators:
            for mode in modes:
                mode_index=MODES.index(mode)
                log_errors=[]; log_floors=[]; coefficient_sizes=[]; diagnostics=[]
                for mi,(_,_,degree) in enumerate(compiled_tt(mode)):
                    c=records[r][1,mode_index,mi]; low=records[r][0,mode_index,mi]
                    mu=evaluate(c,widths); gaussian=c[0]
                    fit=fixed_intercept_fit(mu,gaussian,widths,degree)
                    fitted=np.zeros_like(c); fitted[1:degree+1]=fit["coefficients"]
                    delta=evaluate(fitted,widths)  # c0=0: preserve cross terms before RMS
                    low_delta=low.copy();low_delta[0]=0
                    high_delta=c.copy();high_delta[0]=0
                    forward_delta=evaluate(high_delta,widths)
                    refinement=abs(forward_delta-evaluate(low_delta,widths))
                    # A small global regression residual can conceal large
                    # relative tail errors in unresolved lower coefficients.
                    # Include pixelwise fit reconstruction and range sensitivity.
                    alternate=fixed_intercept_fit(mu,gaussian,widths,degree,lower=8)
                    alternate_c=np.zeros_like(c);alternate_c[1:degree+1]=alternate["coefficients"]
                    fit_indicator=abs(delta-forward_delta)+abs(delta-evaluate(alternate_c,widths))
                    ar=floors[r][1,mode_index,mi].copy(); ar[0]=0
                    indicator=refinement+abs(evaluate(ar,widths))+fit_indicator
                    log_errors.append(log_rms(delta));log_floors.append(log_rms(indicator))
                    coefficient_sizes.append(log_rms(fitted[1:]))
                    magnitude=max(1.,float(abs(mu).max()))
                    diagnostics.append(dict(model=MODELS[mi],degree=degree,
                        fit_max_scaled=float(fit["train_max"].max()/magnitude),
                        held_max_scaled=float(fit["held_max"].max()/magnitude),
                        gaussian_alpha_spread=float(abs(gaussian-gaussian[:1]).max()),
                        maximum_scaled_fit_reconstruction=float(np.max(abs(delta-forward_delta)/np.maximum(1.,abs(forward_delta)))),
                        uncertainty="order24/40 refinement + arithmetic + pixelwise fit reconstruction/range change"))
                errors=np.array(log_errors);numerical=np.array(log_floors)
                with np.errstate(invalid="ignore"):
                    difference=errors[0]-errors[1]
                winner=np.where(difference<0,0,1).astype(np.uint8)
                exact_zero=np.isneginf(errors).all(axis=0)
                winner[(difference==0)|exact_zero]=2
                # Compare positive RMS values after local scaling, without overflow.
                scale=np.maximum(errors[0],errors[1])
                scale=np.where(exact_zero,0.,scale)
                gap=abs(10.**(errors[0]-scale)-10.**(errors[1]-scale))
                noise=10.**(numerical[0]-scale)+10.**(numerical[1]-scale)
                maps[(r,mode)]=dict(alpha=alphas,widths=widths,log_rms=errors,
                    winner=winner,ambiguous=gap<=noise,coefficient_log_rms=np.array(coefficient_sizes),
                    epsilon=epsilons[r]["epsilon"],diagnostics=diagnostics)
                task.advance()
    # Large per-position tensors fall out of scope here. Only plotting grids
    # and coefficient-size reductions remain in the caller, then are discarded.
    return maps


def render(maps, destination, *, dpi=400, title=None, cmaps=("Blues", "Oranges")):
    """Two gradients share the same log-RMS magnitude scale in every panel."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    from matplotlib.patches import Patch
    from grid_tools import cell_edges
    plt.rcParams.update({"font.family":"STIXGeneral", "mathtext.fontset":"cm",
        "font.size":10, "axes.labelsize":11, "axes.titlesize":11,
        "pdf.fonttype":42, "ps.fonttype":42})
    active=[i for i in range(2) if any(np.any(row["winner"]==i) for row in maps.values())]
    only_a=active==[0]
    finite=np.concatenate([np.min(row["log_rms"],axis=0).ravel() for row in maps.values()])
    finite=finite[np.isfinite(finite)]
    norm=Normalize(float(np.floor(finite.min())),float(np.ceil(finite.max())))
    figure=plt.figure(figsize=(15.5,10.7))
    grid=figure.add_gridspec(2,3,left=.055,right=.865,bottom=.16,top=.88,wspace=.27,hspace=.39)
    for ri,regulator in enumerate(REGULATORS):
        for ci,mode in enumerate(MODES):
            row=maps[(regulator,mode)]
            ax=figure.add_subplot(grid[ci,ri])
            x=np.log2(row["widths"]);y=row["alpha"]
            values=np.min(row["log_rms"],axis=0)
            for model in active:
                cmap=cmaps[model]
                data=np.ma.array(values,mask=(row["winner"]!=model)|~np.isfinite(values))
                ax.pcolormesh(cell_edges(x),cell_edges(y),data,cmap=cmap,norm=norm,
                    shading="flat",rasterized=True)
            ties=np.ma.masked_where(row["winner"]!=2,np.zeros_like(values))
            from matplotlib.colors import ListedColormap
            ax.pcolormesh(cell_edges(x),cell_edges(y),ties,cmap=ListedColormap(["#bcbcbc"]),
                shading="flat",rasterized=True)
            if not only_a and np.any(row["ambiguous"] & (row["winner"]!=2)):
                ax.contourf(x,y,row["ambiguous"].astype(float),levels=[.5,1.5],
                    colors="none",hatches=["...."],alpha=.25)
            if np.any(row["winner"]==0) and np.any(row["winner"]==1):
                ax.contour(x,y,row["winner"]==1,levels=[.5],colors="#555555",linewidths=.55)
            ax.axhline(0,color="#666666",ls=":",lw=.7)
            ax.set_box_aspect(1)
            ax.set(xlim=(x[0],x[-1]),ylim=(y[0],y[-1]),
                xlabel=r"Sampled feature width $\log_2 L$",ylabel=r"Spectral exponent $\alpha$")
            labels={"exponential":r"$e^{-\epsilon p}$",
                    "smooth-ir":r"$(1-e^{-p/\epsilon})e^{-\epsilon p}$",
                    "symmetric":r"$e^{-\epsilon(p+1/p)}$"}
            pool="Common frequency pool" if mode=="shared" else "Independent species pools"
            ax.set_title(labels[regulator]+f"; $\\epsilon={row['epsilon']:.5g}$\n"+pool)
    for i in active:
        model,cmap=MODELS[i],cmaps[i]
        cax=figure.add_axes([.90,.27 if only_a else .565 if i==0 else .19,.015,.49 if only_a else .27])
        bar=figure.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=cax)
        bar.set_label(model+r": $\log_{10}R_{\rm FW}$")
    figure.suptitle(title or (r"TT finite-width RMS: direct $SU(2)_3$ (A23)" if only_a else
        r"TT finite-width correction: smaller of direct A23 and coset B23"),fontsize=15)
    definition=(r"$R_{{\rm FW},A23}=\sqrt{\langle|\mu_{L,A23}-\mu_{\infty,A23}|^2\rangle_{64}}$" if only_a else
        r"$R_{{\rm FW},X}=\sqrt{\langle|\mu_{L,X}-\mu_{\infty,X}|^2\rangle_{64}}$; colors show $\min(R_A,R_B)$.")
    caption=("" if only_a else "\nGray: exact tie. Dots: comparison unresolved by integration/fit sensitivity.")
    figure.text(.49,.045,definition
        +"\n"+r"$p_-=0.01$, $p_+=1000$; 64 fixed unit-disk pairs, no separation cut."
        +caption+"\n"+r"The matched $\epsilon$ selection is unchanged in each regulator column.",
        fontsize=10,ha="center",va="center")
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    for suffix in (".pdf",".png"):
        figure.savefig(destination.with_suffix(suffix),dpi=dpi,bbox_inches="tight")
    plt.close(figure)
    return {"vmin":norm.vmin,"vmax":norm.vmax,"cmaps":list(cmaps)}
