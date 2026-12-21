"""Scalar summaries and manuscript tables for the new255-width set only."""
from pathlib import Path
import hashlib
import json
import numpy as np
HERE=Path(__file__).resolve().parent
def dump(name,value):(HERE/name).write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
def num(v):
    if abs(v)>=1e5 or (v!=0 and abs(v)<1e-3):
        a,e=f'{v:.4e}'.split('e');return a+r'\times10^{'+str(int(e))+'}'
    return f'{v:.6g}'
def main():
    rows=json.loads((HERE/'RESULTS.json').read_text());p=json.loads((HERE/'PROTOCOL.json').read_text())
    assert len(rows)==510 and len(p['widths'])==255
    statistics=[];endpoints=[];lines=['| X | L | Set | Before RMS | After RMS | After/before |',
        '|---|---:|---|---:|---:|---:|']
    for n in ('W','C'):
        selected=sorted([r for r in rows if r['name']==n],key=lambda r:r['L'])
        assert [r['L'] for r in selected]==p['widths']
        for label in ('F','H','V'):
            ratios=np.array([r['metrics'][label]['ratio'] for r in selected])
            tolerance=np.array([1e-9+10*r['radial_order_sensitivity'][label]['ratio_change'] for r in selected])
            worse=np.flatnonzero(ratios>1+tolerance);better=np.flatnonzero(ratios<1-tolerance)
            mn=int(np.argmin(ratios));mx=int(np.argmax(ratios))
            statistics.append(dict(name=n,set=label,evaluated_widths=255,min_ratio=float(ratios[mn]),min_width=selected[mn]['L'],
                max_ratio=float(ratios[mx]),max_width=selected[mx]['L'],improved_resolved=len(better),
                deteriorated_resolved=len(worse),unresolved_or_unchanged=255-len(better)-len(worse),
                worse_sampled_widths=[selected[i]['L'] for i in worse],raw_count_greater_than_one=int(np.sum(ratios>1)),
                classification='Improvement/deterioration outside 1e-9+10*order24/40 ratio change; reporting only, never fitting or selection',
                first=selected[0]['metrics'][label],last=selected[-1]['metrics'][label]))
        for r in selected:
            for label in ('F','H','V'):
                m=r['metrics'][label]
                lines.append(f"| {n} | {r['L']} | {label} ({m['real_coordinates']}) | {m['before']:.15g} | {m['after']:.15g} | {m['ratio']:.15g} |")
                if r['L'] in (1,1000000):endpoints.append(dict(name=n,L=r['L'],set=label,**m))
    summary=dict(unique_widths=255,new_fits=510,old_results_used=False,extra_anchors=False,statistics=statistics,
        endpoints=endpoints,max_ratio_order_change=max(r['radial_order_sensitivity'][s]['ratio_change'] for r in rows for s in ('F','H','V')),
        stopping_counts={n:{status:sum(r['status']==status for r in rows if r['name']==n) for status in sorted({r['status'] for r in rows})} for n in ('W','C')},
        final_W_validation_smaller_than_C_widths=sum(next(r for r in rows if r['name']=='W' and r['L']==L)['metrics']['V']['after']<
            next(r for r in rows if r['name']=='C' and r['L']==L)['metrics']['V']['after'] for L in p['widths']))
    dump('SUMMARY.json',summary)
    (HERE/'ALL_WIDTH_VALUES.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    table=[r'\begin{table}[t]',r'\centering\small\setlength{\tabcolsep}{4pt}',
        r'\begin{tabular}{llrrrrrr}',r'\toprule',
        r'$X$ & Set & $\min\rho$ & $L_{\min}$ & $\max\rho$ & $L_{\max}$ & Improved & Worsened\\',r'\midrule']
    for s in statistics:
        table.append(r'$\mathrm '+s['name']+'$ & $'+s['set']+'$ & '+
            f"{s['min_ratio']:.6f} & {s['min_width']} & {s['max_ratio']:.6f} & {s['max_width']} & {s['improved_resolved']} & {s['deteriorated_resolved']}"+r'\\')
    table += [r'\bottomrule\end{tabular}',
        r'\caption{Calibration on the new set of $255$ distinct integer widths only: the rounded unique values of $10^{j/50}$, $j=0,\ldots,300$.',
        r'Each presentation is newly fitted independently from $\theta=0$ at every width, with fixed $R^3$, $\epsilon_B^\star$, $\alpha=0$ and unchanged protocol.',
        r'Here $\rho=R^{\rm after}/R^{\rm before}$. Improved/worsened counts use deviations from one exceeding $10^{-9}$ plus ten times the order-$24/40$ ratio change; other cases are unresolved at this reporting tolerance.',
        r'$F,H,V$ retain their $40,64,104$ real-coordinate RMS definitions. No earlier fit values or additional width anchors enter the curves or this table.}',
        r'\label{tab:app_local_calibration_results}',r'\end{table}']
    table += [r'\begin{table}[t]',r'\centering\small\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{lrlrrr}',
        r'\toprule',r'$X$ & $L$ & Set & Before RMS & After RMS & After/before\\',r'\midrule']
    for e in endpoints:
        table.append(r'$\mathrm '+e['name']+'$ & '+str(e['L'])+' & $'+e['set']+'$ & $'+num(e['before'])+'$ & $'+num(e['after'])+'$ & '+f"{e['ratio']:.6f}"+r'\\')
    table += [r'\bottomrule\end{tabular}',r'\caption{Endpoint RMS values from the new log-grid calculations. All interior-width before/after values and ratios are retained in the machine-readable result records. Ratios use unrounded values. These are engineering-scaled correlation errors, not percentages or disk-pair relative $TT$ errors.}',
        r'\label{tab:calibration_loggrid_endpoints}',r'\end{table}']
    (HERE/'APPENDIX_TABLES.tex').write_text('\n'.join(table)+'\n',encoding='utf-8')
    print(json.dumps(dict(new_fits=510,widths=255,summary=[{k:s[k] for k in ('name','set','max_ratio','max_width','deteriorated_resolved')} for s in statistics])))

if __name__=='__main__':main()
