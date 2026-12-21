"""Readable TT pool comparison: focused error maps and complex-mean curves.

Direct readouts appear once. Coset readouts retain both sharing laws. Figure
and subfigure numbering is performed only by LaTeX. Numerical data are read
from compressed aggregate summaries; this command performs no integrations.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, ListedColormap
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]))
from wzw_progress import progress_run
from grid_tools import cell_edges
from run_tt_gaussian_relative_table import json_write
from run_tt_coset_pool_comparison import OUTPUT, DIRECT, REGULATORS

LATEX=Path.home()/"AppData/Local/Programs/MiKTeX/miktex/bin/x64/pdflatex.exe"
STYLE={"font.family":"STIXGeneral","mathtext.fontset":"cm","font.size":10,
       "axes.labelsize":11,"xtick.labelsize":10,"ytick.labelsize":10,"pdf.fonttype":42,"ps.fonttype":42,
       "hatch.linewidth":.4,"hatch.color":"#222222"}


def load(model,regulator):
    directory=DIRECT if model.startswith("A") else OUTPUT
    with np.load(directory/f"{model}_{regulator}_summary.npz",allow_pickle=False) as archive:
        data={k:archive[k] for k in archive.files}
    if not model.startswith("A"):
        return data
    # The direct summaries have an exact quadratic squared-error polynomial.
    c=data["mse_coefficients"][0]
    width=data["widths"]
    squared=np.zeros((len(data["alpha"]),len(width)))
    for row in c[::-1]:
        squared=squared/width[None,:]+row[:,None]
    if (squared<0).any():
        raise ArithmeticError("Negative reconstructed direct mean-square error")
    with np.errstate(divide="ignore"):
        data["log_relative_rms"]=(.5*np.log10(squared))[None,...]
    u=data["mean_sensitivity_coefficients"][0]
    # sqrt(mean u^2) <= sqrt(64)*mean u for nonnegative per-position indicators.
    bound=8*(u[0,:,None]+u[1,:,None]/width[None,:])
    with np.errstate(divide="ignore"):
        data["log_numerical_sensitivity"]=np.log10(bound)[None,...]
    data["valid"]=(data["log_numerical_sensitivity"] < data["log_relative_rms"]-2)
    return data


def optimum(data,mode):
    errors=data["log_relative_rms"][mode]
    good=data["valid"][mode]&np.isfinite(errors)
    safe=np.where(good,errors,np.inf)
    indices=np.argmin(safe,axis=0)
    minimum=safe[indices,np.arange(safe.shape[1])]
    near=good&(safe<=minimum[None,:]+np.log10(1.05))
    curve=np.where(np.isfinite(minimum),data["alpha"][indices],np.nan)
    lower=np.array([data["alpha"][near[:,j]].min() if near[:,j].any() else np.nan for j in range(safe.shape[1])])
    upper=np.array([data["alpha"][near[:,j]].max() if near[:,j].any() else np.nan for j in range(safe.shape[1])])
    return curve,lower,upper,near


def focused_limits(bank):
    limits=[-.5,1.5]
    for data in bank.values():
        for mi in range(len(data["log_relative_rms"])):
            curve,lower,upper,_=optimum(data,mi)
            chosen=np.r_[curve,lower,upper]
            chosen=chosen[np.isfinite(chosen)]
            if len(chosen):
                limits[0]=min(limits[0],float(np.floor(chosen.min()*4)/4-.25))
                limits[1]=max(limits[1],float(np.ceil(chosen.max()*4)/4+.25))
    return max(-5.,limits[0]),min(5.,limits[1])


def map_panel(data,mode,path,limits,color_limits,compare=True):
    plt.rcParams.update(STYLE|{"font.size":12,"axes.labelsize":13,"xtick.labelsize":12,"ytick.labelsize":12})
    x=np.log2(data["widths"]);y=data["alpha"]
    values=data["log_relative_rms"][mode]
    good=data["valid"][mode]
    fig,ax=plt.subplots(figsize=(3.7,3.35))
    fig.subplots_adjust(left=.16,right=.77,bottom=.17,top=.97)
    mesh=ax.pcolormesh(cell_edges(x),cell_edges(y),np.ma.array(values,mask=~good),
        cmap="viridis",norm=Normalize(*color_limits),shading="flat",rasterized=True)
    ax.set_facecolor("#d4d4d4")
    levels=[v for v in (-1.,0.,1.,2.,3.) if np.any(good) and values[good].min()<v<values[good].max()]
    if levels:
        contours=ax.contour(x,y,np.ma.array(values,mask=~good),levels=levels,colors="white",linewidths=.45,alpha=.65)
        ax.clabel(contours,fontsize=7,fmt=lambda v:f"$10^{{{v:g}}}$",inline=True)
    curve,lower,upper,near=optimum(data,mode)
    ax.pcolormesh(cell_edges(x),cell_edges(y),np.ma.masked_where(~near,np.ones_like(values)),
        cmap=ListedColormap(["white"]),alpha=.16,shading="flat",rasterized=True)
    ax.plot(x,curve,color="#FFB000",lw=1.0,ls="--")
    if compare:
        visible=(y>=limits[0])&(y<=limits[1])
        win=data["winner"]
        resolved=win[visible][win[visible]!=2]
        # If one law wins all resolved displayed cells, say so in the caption.
        if 0 in resolved and 1 in resolved:
            mask=(win==mode)&data["valid"].all(axis=0)
            ax.contourf(x,y,mask.astype(float),levels=[.5,1.5],colors="none",hatches=["///"])
            boundary=np.ma.masked_where(win==2,win.astype(float))
            ax.contour(x,y,boundary,levels=[.5],colors="black",linewidths=.7)
    ax.axhline(0,color="white",lw=.6,ls=":",alpha=.8)
    ax.set_box_aspect(1)
    ax.set(xlim=(x[0],x[-1]),ylim=limits,xlabel=r"Feature width $\log_2 L$",ylabel=r"Spectral exponent $\alpha$")
    ax.set_xticks([0,6,12,18])
    cax=fig.add_axes([.82,.21,.033,.66])
    bar=fig.colorbar(mesh,cax=cax,extend="both")
    bar.set_label(r"$\log_{10} E_{\mathrm{CFT}}$")
    fig.savefig(path,dpi=400,bbox_inches="tight",pad_inches=.025)
    plt.close(fig)


def mean_values(data,mode,alpha_index):
    c=data["mean_coefficients"][mode,:,alpha_index]
    result=np.zeros(len(data["widths"]),complex)
    for coefficient in c[::-1]:
        result=result/data["widths"]+coefficient
    return result


def curve_panel(direct,coset,model,part,path,alpha_value=.5):
    plt.rcParams.update(STYLE)
    fig,ax=plt.subplots(figsize=(4.0,3.35))
    fig.subplots_adjust(left=.17,right=.97,bottom=.18,top=.97)
    ai=int(np.argmin(abs(direct["alpha"]-alpha_value)))
    selected=float(direct["alpha"][ai])
    if not np.isclose(selected,alpha_value):
        raise ValueError("Curve alpha must be an actually evaluated node")
    styles=((direct,0,model,"#0072B2","-"),(coset,0,"B"+model[1:]+" shared","#009E73","--"),
            (coset,1,"B"+model[1:]+" independent","#D55E00","-."))
    for data,mi,label,color,ls in styles:
        q=mean_values(data,mi,ai)
        visible=data["widths"]>=16
        component=q.real if part=="real" else q.imag
        uncertainty=np.zeros(len(data["widths"]))
        for coefficient in data["mean_sensitivity_coefficients"][mi,:,ai][::-1]:
            uncertainty=uncertainty/data["widths"]+coefficient
        ax.plot(np.log2(data["widths"][visible]),component[visible],
                label=label,color=color,ls=ls,lw=1.6)
        ax.fill_between(np.log2(data["widths"][visible]),(component-uncertainty)[visible],
            (component+uncertainty)[visible],color=color,alpha=.10,lw=0)
    ax.axhline(1. if part=="real" else 0.,color="black",ls=":",lw=.85,label="Continuum")
    ax.set_yscale("symlog",linthresh=1.,linscale=.6)
    ax.set(xlim=(4,18),xlabel=r"Feature width $\log_2 L$",
        ylabel=r"$\operatorname{"+("Re" if part=="real" else "Im")+r"}\overline{Q}$")
    ax.set_xticks([4,8,12,16,18])
    ax.grid(alpha=.15)
    ax.legend(fontsize=8,loc="best",frameon=False)
    fig.savefig(path,dpi=400,bbox_inches="tight",pad_inches=.025)
    plt.close(fig)


def winner_description(data,limits):
    visible=(data["alpha"]>=limits[0])&(data["alpha"]<=limits[1])
    w=data["winner"][visible]
    counts=[int((w==i).sum()) for i in range(3)]
    if counts[0] and counts[1]:
        text="Both laws win in different regions; hatching marks where the displayed law is closer."
    elif counts[0]:
        text="Shared is closer at every resolved displayed cell."
    elif counts[1]:
        text="Independent is closer at every resolved displayed cell."
    else:
        text="No shared/independent ranking is numerically resolved in this view."
    return text,counts


def map_tex(regulator,bank,limits,full=False):
    suffix="full" if full else "focus"
    lines=[r"\begin{figure}[p]\centering"]
    for pair in ("23","24"):
        for model,mode in (("A"+pair,0),("B"+pair,0),("B"+pair,1)):
            label=model+(", direct" if model.startswith("A") else ", "+("shared" if mode==0 else "independent"))
            file=f"{model}_{regulator}_{mode}_{suffix}.pdf"
            lines.extend([r"\begin{subfigure}[t]{0.323\linewidth}\centering",
                r"\includegraphics[width=\linewidth]{\TTpoolfigurepath/"+file+"}",
                r"\caption{"+label+".}",r"\label{fig:tt-new-"+regulator+"-"+model+str(mode)+"-"+suffix+"}",
                r"\end{subfigure}",r"\hfill" if not (model.startswith("B") and mode==1) else r"\par\medskip"])
    forms={"exponential":r"e^{-\epsilon_Bp}","smooth-ir":r"(1-e^{-p/\epsilon_B})e^{-\epsilon_Bp}",
           "symmetric":r"e^{-\epsilon_B(p+1/p)}"}
    protocol=json.loads((OUTPUT/"protocol.json").read_text())
    eps=protocol["epsilons"]
    caption=(r"TT comparison for $R="+forms[regulator]+r"$, $p_-=0.01$, $p_+=1000$, and 64 fixed unit-disk pairs. "
        +r"A23 is direct $\mathrm{SU}(2)_3$, B23 is $\mathrm{SU}(6)_1/\mathrm{SU}(3)_2$; "
        +r"A24 is direct $\mathrm{SU}(2)_4$, B24 is $\mathrm{SU}(8)_1/\mathrm{SU}(4)_2$. "
        +f"The saved matched epsilon values are ${eps['B23'][regulator]:.9g}$ (23) and ${eps['B24'][regulator]:.9g}$ (24). "
        +r"Colors show $\log_{10}E_{\mathrm{CFT}}$, where $E_{\mathrm{CFT}}=[64^{-1}\sum_s|\mu_{L,s}^{TT}/\mu_{\mathrm{CFT},s}^{TT}-1|^2]^{1/2}$. "
        +r"The references are $0.9/(z-w)^4$ for target 23 and $1/(z-w)^4$ for target 24. "
        +r"The direct law is plotted once because its shared/independent TT means coincide. "
        +r"Orange dashed curves minimize each panel's own error at fixed $L$; pale bands mark its 5\% set. "
        +r"White contours indicate fixed relative errors; gray cells have numerical sensitivity exceeding 1\%. ")
    if full:
        caption+=r"This atlas retains the entire evaluated $-5\leq\alpha\leq5$ interval; the focused view and fixed-alpha curves reveal the convergence region. "
    else:
        caption+=f"This is a display zoom to ${limits[0]:g}\\leq\\alpha\\leq{limits[1]:g}$; all alpha nodes were evaluated on $[-5,5]$. "
        caption+=r"Color limits are $10^{-2}\leq E_{\mathrm{CFT}}\leq10^4$; triangles explicitly mark saturation. "
    for pair in ("23","24"):
        caption+="B"+pair+": "+winner_description(bank["B"+pair,regulator],limits)[0]+" "
    caption+=r"All 301 distinct integer widths $1\leq L\leq2^{18}$ and 301 alpha nodes were evaluated without interpolation. Numerical indicators are not Monte Carlo confidence intervals."
    lines.extend([r"\caption{"+caption+"}",r"\label{fig:tt-new-"+regulator+"-"+suffix+"}",r"\end{figure}\clearpage"])
    return "\n".join(lines)+"\n"


def curves_tex(regulator):
    lines=[r"\begin{figure}[p]\centering"]
    for model in ("A23","A24"):
        for part in ("real","imag"):
            name="Real" if part=="real" else "Imaginary"
            lines.extend([r"\begin{subfigure}[t]{0.485\linewidth}\centering",
                r"\includegraphics[width=\linewidth]{\TTpoolfigurepath/"+f"{model}_{regulator}_{part}_curves.pdf"+"}",
                r"\caption{"+name+" part, target $\\mathrm{SU}(2)_{"+("3" if model=="A23" else "4")+"}$.}",
                r"\label{fig:tt-new-"+regulator+"-"+model+"-"+part+"-curves}",r"\end{subfigure}",
                r"\hfill" if part=="real" else r"\par\medskip"])
    caption=(r"Fixed-$\alpha$ TT width dependence for the "+regulator.replace("-"," ")+r" regulator, at $\alpha=0.5$ and the same epsilon values as the heatmaps. "
        +r"These curves show the complex population average itself: $\overline Q=64^{-1}\sum_s\mu_{L,s}^{TT}/\mu_{\mathrm{CFT},s}^{TT}$, "
        +r"with continuum reference $1+0i$. Every inverse-width power is retained. The direct curve applies to both sharing laws; "
        +r"the two coset curves use the same-parent denominator stress under their respective sharing laws. "
        +r"The horizontal coordinate is $\log_2 L$, $16\leq L\leq2^{18}$. The vertical axis is symmetric logarithmic with "
        +r"a linear interval $[-1,1]$, allowing both convergence and large or negative finite-width values to remain visible. "
        +r"Faint envelopes show deterministic integration/arithmetic sensitivity, not statistical confidence intervals. "
        +r"The shared/independent ranking uses the per-position complex RMS in the heatmaps, which is distinct from the error of this averaged value.")
    lines.extend([r"\caption{"+caption+"}",r"\label{fig:tt-new-"+regulator+"-curves}",r"\end{figure}\clearpage"])
    return "\n".join(lines)+"\n"


def render(progress):
    bank={(model,r):load(model,r) for model in ("A23","B23","A24","B24") for r in REGULATORS}
    focus=focused_limits(bank)
    panels=OUTPUT/"panels";panels.mkdir(exist_ok=True)
    all_values=np.concatenate([d["log_relative_rms"][d["valid"]] for d in bank.values()])
    atlas_limits=(-2.,max(4.,float(np.ceil(all_values.max()))))
    with progress.task("Render focused maps and full-range atlas",total=36,unit="panels") as task:
        for regulator in REGULATORS:
            for model in ("A23","B23","A24","B24"):
                for mode in range(1 if model.startswith("A") else 2):
                    for full in (False,True):
                        suffix="full" if full else "focus"
                        map_panel(bank[model,regulator],mode,panels/f"{model}_{regulator}_{mode}_{suffix}.pdf",
                            (-5.,5.) if full else focus,atlas_limits if full else (-2.,4.),model.startswith("B"))
                        task.advance()
    with progress.task("Render fixed-alpha complex TT curves",total=12,unit="panels") as task:
        for regulator in REGULATORS:
            for model in ("A23","A24"):
                for part in ("real","imag"):
                    curve_panel(bank[model,regulator],bank["B"+model[1:],regulator],model,part,
                        panels/f"{model}_{regulator}_{part}_curves.pdf")
                    task.advance()
    preamble=r"""\documentclass[10pt]{article}
\usepackage[a4paper,margin=13mm]{geometry}
\usepackage{amsmath,amssymb,graphicx,subcaption}
\usepackage[colorlinks=true]{hyperref}
\captionsetup{font=small}
\newcommand{\TTpoolfigurepath}{panels}
\pagestyle{empty}
\begin{document}
"""
    combined=[]
    with progress.task("Compose LaTeX figure bundles and PNG previews",total=3,unit="regulators") as task:
        for regulator in REGULATORS:
            main=map_tex(regulator,bank,focus)
            curves=curves_tex(regulator)
            full=map_tex(regulator,bank,(-5.,5.),full=True)
            combined.extend([main,curves])
            source=OUTPUT/f"figure_{regulator}.tex"
            source.write_text(preamble+main+curves+full+r"\end{document}"+"\n",encoding="utf-8")
            for _ in range(2):
                result=subprocess.run([str(LATEX),"--disable-installer","-interaction=nonstopmode","-halt-on-error",source.name],
                    cwd=OUTPUT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=60)
                (OUTPUT/f"figure_{regulator}.compiler.log").write_text(result.stdout,encoding="utf-8")
                if result.returncode:
                    raise RuntimeError("LaTeX figure compilation failed; see compiler log")
            subprocess.run([shutil.which("pdftoppm"),"-scale-to","1800","-png",str(OUTPUT/f"figure_{regulator}.pdf"),
                str(OUTPUT/f"preview_{regulator}")],check=True,timeout=60,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            task.advance()
    (OUTPUT/"figures.tex").write_text("\n".join(combined),encoding="utf-8")
    descriptions={model+"_"+r:dict(zip(("description","counts"),winner_description(bank[model,r],focus)))
                  for model in ("B23","B24") for r in REGULATORS}
    json_write(OUTPUT/"render_status.json",dict(completed=True,focus_alpha_limits=focus,
        focused_log_error_color_limits=[-2,4],full_log_error_color_limits=atlas_limits,
        winner_summaries=descriptions,latex_labels=True,matplotlib_panel_labels=False))
    html=["<!doctype html><meta charset='utf-8'><title>TT direct/coset comparison</title>",
        "<style>body{font:16px system-ui;max-width:1100px;margin:2em auto}img{width:100%;height:auto}details{margin-bottom:2em}</style>",
        "<h1>TT: direct models once; coset sharing comparisons</h1><p>Saved epsilon optima, 64 fixed unit-disk pairs. "
        "Focused error maps expose width dependence; companion curves show the complex normalized TT average. "
        "Gray means numerical sensitivity exceeds 1%; saturation is explicit. All panel labels are composed by LaTeX.</p>"]
    for regulator in REGULATORS:
        html.append(f"<h2>{regulator}</h2><a href='figure_{regulator}.pdf'>Three-page vector PDF</a>")
        for page,label in ((1,"Focused error maps"),(2,"Complex mean at fixed alpha"),(3,"Full alpha atlas")):
            html.append(f"<details {'open' if page==1 else ''}><summary>{label}</summary><img src='preview_{regulator}-{page}.png'></details>")
    (OUTPUT/"gallery.html").write_text("\n".join(html),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    args=parser.parse_args()
    with progress_run("TT coset figures","Focused convergence maps, winner areas and complex-mean width slices") as progress:
        render(progress)
    json_write(OUTPUT/"render_progress.json",dict())
    print(json.dumps(dict(output=str(OUTPUT))))


if __name__=="__main__":
    main()
