"""Export compact scalar results, with earlier compatible points labelled as reused."""
from pathlib import Path
import hashlib
import json
import math
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(name,v):(HERE/name).write_text(json.dumps(v,indent=2)+'\n',encoding='utf-8')
def number(v):
    if abs(v)>=1e5 or (v!=0 and abs(v)<1e-3):
        a,e=f'{v:.5e}'.split('e')
        return a+r'\times10^{'+str(int(e))+'}'
    return f'{v:.6g}'

def main():
    rows=json.loads((HERE/'RESULTS.json').read_text());combined=[]
    for r in rows:combined.append(dict(name=r['name'],L=r['L'],metrics=r['metrics'],provenance='new independent zero-start fit'))
    old_path=ROOT/'section4-local-calibration-20261023-v1/calibration_summary.json'
    for r in json.loads(old_path.read_text()):
        metrics={}
        for label,key,count in [('F','fit',40),('H','held',64),('V','validation',104)]:
            before=r['initial_'+key+'_RMS'];after=r[key+'_RMS']
            metrics[label]=dict(before=before,after=after,ratio=after/before,real_coordinates=count)
        combined.append(dict(name=r['name'],L=r['L'],metrics=metrics,
            provenance='reused original canonical-start fit; evaluator cross-checked at its saved gains',
            source=old_path.relative_to(ROOT).as_posix(),source_sha256=sha(old_path)))
    combined.sort(key=lambda r:(0 if r['name']=='W' else 1,r['L']))
    dump('COMBINED_SUMMARY.json',combined)
    dump('PLOT_PROTOCOL.json',dict(new_widths=[1,10,100,1000,10000,100000,1000000],
        reused_widths=[256,4096],widths=sorted({r['L'] for r in combined}),
        reason='Extend the existing curve while retaining both original canonical-start anchors; no additional training or outcome-selected cells',
        horizontal_axis='logarithmic',vertical_axis='linear',sets=['F','V'],reference=1,
        new_results_sha256=sha(HERE/'RESULTS.json'),old_results_sha256=sha(old_path)))
    lines=['| X | L | Source | Set | Before RMS | After RMS | After/before |','|---|---:|---|---|---:|---:|---:|']
    tex=[r'\begin{table}[p]',r' \centering\footnotesize',
        r' \renewcommand{\arraystretch}{0.85}\setlength{\tabcolsep}{5pt}',
        r' \begin{tabular}{lrlrrr}',r' \toprule',
        r' $X$ & $L$ & Set & Before RMS & After RMS & After/before\\',r' \midrule']
    for r in combined:
        for j,label in enumerate(('F','H','V')):
            m=r['metrics'][label];new=r['L'] not in (256,4096)
            lines.append(f"| {r['name']} | {r['L']} | {'new' if new else 'reused'} | {label} ({m['real_coordinates']}) | {m['before']:.12g} | {m['after']:.12g} | {m['ratio']:.12g} |")
            lead=(r'$\mathrm '+r['name']+'$ & $'+str(r['L'])+'$') if j==0 else ' & '
            tex.append(lead+' & $'+label+'_{'+str(m['real_coordinates'])+'}$ & $'+number(m['before'])+
                '$ & $'+number(m['after'])+'$ & '+f"{m['ratio']:.6f}"+r'\\')
    tex += [r' \bottomrule',r' \end{tabular}',r' \caption{',
        r'Calibration at $R^3$, $\epsilon_B^\star$, $\alpha=0$. New widths $L=10^j$, $j=0,\ldots,6$, use independent zero starts and the frozen protocol.',
        r'Rows at $256,4096$ reuse earlier fits, checked at their saved gains.',
        r'Subscripts give RMS denominators: $F,H$ use original coordinates and $V$ the frozen fresh positions; the loss retains denominator $104$.',
        r'Each endpoint uses the same gains across all three sets. New values were verified from residuals; ratios use unrounded summaries.}',
        r' \label{tab:app_local_calibration_results}',r'\end{table}']
    (HERE/'WIDTH_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (HERE/'APPENDIX_WIDTH_TABLE.tex').write_text('\n'.join(tex)+'\n',encoding='utf-8')
    trend=dict(new_cells=len(rows),all_new_FHV_improve=all(r['metrics'][s]['ratio']<1 for r in rows for s in ('F','H','V')),
        all_new_W_validation_absolute_smaller_than_C=all(
            next(r for r in rows if r['name']=='W' and r['L']==L)['metrics']['V']['after']<
            next(r for r in rows if r['name']=='C' and r['L']==L)['metrics']['V']['after'] for L in (1,10,100,1000,10000,100000,1000000)),
        new_order_ratio_max_change=max(r['radial_order_sensitivity'][s]['ratio_change'] for r in rows for s in ('F','H','V')),
        stops=[dict(name=r['name'],L=r['L'],iterations=r['iterations'],status=r['status']) for r in rows],
        interpretation='Ratios are not monotone in width; old C4096 deterioration remains between sampled decades. Relative reduction does not compare absolute accuracy or certify continuum symmetry.')
    dump('TREND_SUMMARY.json',trend)
    print(json.dumps(dict(new_fits=14,reused_fits=4,table_endpoint_values=108,new_ratio_max_order_change=trend['new_order_ratio_max_change'])))

if __name__=='__main__':main()
