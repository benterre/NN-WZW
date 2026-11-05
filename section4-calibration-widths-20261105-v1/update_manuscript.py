"""Scoped update of the current inline manuscript, preserving its pasted alternatives."""
from pathlib import Path
import difflib
import hashlib
import json
import re
import shutil
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
NOTES=ROOT.parent/'WZW-project-notes'
BASELINE='59f38b7de25907018018c393804721009ca6b57181f4ea5733b3b6fbc71c7b93'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def replace_once(text,old,new):
    assert text.count(old)==1,(old[:70],text.count(old))
    return text.replace(old,new,1)

def main():
    draft=NOTES/'draft.tex';backup=NOTES/'draft.before_calibration_widths_20261105_v1.tex'
    previous_record=HERE/'manuscript_installation.json'
    if not backup.exists():
        assert sha(draft)==BASELINE,'Inspect any later manuscript edits before installation.'
        shutil.copy2(draft,backup)
    assert sha(backup)==BASELINE
    if sha(draft)!=BASELINE:
        assert previous_record.exists() and sha(draft)==json.loads(previous_record.read_text())['after_sha256']
    original=backup.read_bytes().decode('utf-8')
    nl='\r\n' if '\r\n' in original else '\n'
    text=original.replace('\r\n','\n')
    start=text.index(r'\subsection{Local calibration and computational dependence}')
    end=text.index(r'\BS{PASTED}',start)
    main=text[start:end]
    main=replace_once(main,r'The four reported fits start from $\theta=0$ and use the same continuum target.',
        r'The extension performs fourteen new fits, at $L=10^j$, $j=0,\ldots,6$, for both presentations. Every fit starts independently from $\theta=0$ and uses the same continuum target; no fitted amplitudes are carried between widths.')
    main=replace_once(main,'for these four runs.','for these fourteen new runs.')
    main=replace_once(main,
        r'Twenty-four bounded local least-squares steps use $|\theta_i|\leq0.3$, coordinate step limits of $0.02$, and acceptance based on the actual loss.',
        r'The budget allows up to twenty-four bounded local least-squares steps, with $|\theta_i|\leq0.3$, coordinate step limits of $0.02$, the original gradient stopping tolerance, and acceptance based on the actual loss.')
    main=replace_once(main,
        r'The fitted RMS decreases for both presentations at $L=256$ and $L=4096$. The held and fresh-position errors also decrease in three of the four cases. The exception is $\mathrm C$ at $L=4096$, for which',
        r'Fitted, held, and fresh-position RMS all decrease at the seven new widths, but their after/before ratios are not monotone in $L$. The two original widths are retained in Figure~\ref{fig:local_calibration}. They show why improvement at the sampled decades does not imply improvement at every width: the earlier $\mathrm C$ fit at $L=4096$ has')
    main=replace_once(main,
        'Thus a lower fitting error accompanies deterioration both on the held original coordinates and at the fresh positions.',
        r'Thus a lower fitting error can accompany deterioration both on the held original coordinates and at fresh positions. This earlier point lies between the new $L=10^3$ and $10^4$ evaluations.')
    insertion=r'''At $L=10^5$, the direct fitted and validation ratios are $0.9764$ and $0.9754$, giving little improvement. At $L=10^6$, the fitted ratios are similar, $0.4586$ for $\mathrm W$ and $0.4702$ for $\mathrm C$, but the validation ratios are $0.9211$ and $0.2579$. A larger relative reduction does not by itself give a smaller absolute error: the final validation RMS values there are $2.10865$ and $2.45236$, respectively. The direct presentation has smaller absolute validation RMS at all seven new widths in this comparison. These observations concern the fixed law, observable metric and bounded routine, not a universal ordering or a continuum-accuracy certification.

'''
    main=main.replace('Aggregate improvement also need not improve every observable.',insertion+'Earlier checks also show that aggregate improvement need not improve every observable.',1)
    text=text[:start]+main+text[end:]
    # Both uncommented pasted main-text versions use the same figure asset.
    # Update their captions together while preserving the alternate prose.
    caption=r'''Local response and calibration at $R^3$, $\epsilon_B^\star$, and $\alpha=0$. Blue circles denote $\mathrm W$ and vermillion diamonds denote $\mathrm C$. Left: the unchanged response spectrum at $L=256$, with the original numerical rank thresholds. Right: widths are logarithmic; filled solid curves show fitted $F_{40}$ RMS after/before and hollow dashed curves show fresh-position $V_{104}$ RMS after/before. The seven new widths $L=10^j$, $j=0,\ldots,6$, each use independent zero starts. The earlier $L=256,4096$ fits are retained as compatible reused points, not rerun fits. The held-coordinate ratios are not plotted. The gray dotted reference is one. Lines join evaluated points. Ratios use each presentation's own initial error; complete $F,H,V$ values and provenance are given in Table~\ref{tab:app_local_calibration_results}. These are engineering-scaled RMS values, not percentages or disk-pair $TT$ errors.'''
    changed_figures=0
    def figure_update(match):
        nonlocal changed_figures
        block=match.group(0)
        if 'figures/coset-calibration/calibration_ratios.pdf' not in block:return block
        at=block.rindex(r'\caption{');body=at+len(r'\caption{')
        depth=1;j=body
        while depth:
            if block[j]=='{':depth+=1
            elif block[j]=='}':depth-=1
            j+=1
        changed_figures+=1
        return block[:body]+'\n    '+caption+'\n    '+block[j-1:]
    text=re.sub(r'\\begin\{figure\}.*?\\end\{figure\}',figure_update,text,flags=re.S)
    assert changed_figures==2
    # The first appendix is the current reconciled version, with the unique
    # complete F/H/V table label. Older pasted alternatives remain intact.
    changed_tables=0
    def table_update(match):
        nonlocal changed_tables
        block=match.group(0)
        if r'\label{tab:app_local_calibration_results}' not in block:return block
        changed_tables+=1;return (HERE/'APPENDIX_WIDTH_TABLE.tex').read_text().rstrip()
    text=re.sub(r'\\begin\{table\}.*?\\end\{table\}',table_update,text,flags=re.S)
    assert changed_tables==1
    text=replace_once(text,r'The four reported fits start from $\theta=0$, with the same continuum target for both presentations. Their loss is',
        r'The fourteen new fits at $L=10^j$, $j=0,\ldots,6$, start independently from $\theta=0$, with the same continuum target for both presentations. The four earlier fits at $L=256,4096$ are also retained in the table. The unchanged loss is')
    text=replace_once(text,'for these four runs. Separate matched-start controls','for these canonical-start runs. Separate matched-start controls')
    text=text.replace('Each fit uses twenty-four bounded local least-squares steps, with',
        'Each fit allows up to twenty-four bounded local least-squares steps, with',1)
    text=replace_once(text,
        r'Fitted RMS decreases in every case. Held and fresh-position RMS also decrease in three cases, but both increase for $\mathrm C$ at $L=4096$. The held increase is approximately $23.7\%$, while the fresh-position increase is approximately $43.3\%$. The difference reflects their distinct observable entries and insertion points.',
        r'All fourteen new fits reduce $F,H,V$ RMS. The ratios vary non-monotonically with width. In the retained earlier $\mathrm C$ fit at $L=4096$, held and fresh-position RMS still increase by approximately $23.7\%$ and $43.3\%$. This isolated failure between sampled decades is not removed by the extension. At $L=10^5,10^6$, $\mathrm W$ reaches the original gradient stopping tolerance after seven and five iterations; the other twelve new fits use the full twenty-four-iteration budget. No stopping rule was changed.')
    text=replace_once(text,
        r'The original residual arrays had been removed during an earlier cleanup. The endpoint RMS values in Table~\ref{tab:app_local_calibration_results} are therefore retained numerical results, not new residual-level recomputations. Checks performed before that cleanup record agreement of the final validation values; the later consistency checks use scalar summaries and do not replace an independent evaluation of the missing residual vectors.',
        r'The earlier reporting audit used retained scalar summaries after the original arrays were deleted. For the present width extension, the same finite-width evaluator and integrated coefficients were regenerated without changing the numerical law. All $84$ new endpoint RMS values and $42$ new ratios were checked directly against saved residual vectors before cleanup, with relative agreement within $4.5\times10^{-16}$. At fixed fitted gains, changing quadrature order from $24$ to $40$ changes the new ratios by at most $1.71\times10^{-10}$. This is an integration-sensitivity check, not a bound on all numerical error. The four reused fits were checked at their saved gains, without rerunning their optimization.')
    text=replace_once(text,
        r'The final parameter vectors, protocol, and scalar summaries remain available. No training, integration, or parameter selection was repeated during the reporting check. Its clarification changes the definitions and presentation of the error summaries, not the fitted parameters or the reported conclusions.',
        r'The new frozen protocol, scalar summaries, residual-verification records, plot source and cleanup manifest are in \texttt{section4-calibration-widths-20261105-v1}. The original reporting check did not rerun training; the present extension newly executes only the fourteen requested fits. The validation configurations and all experimental settings are unchanged. The older pasted appendix versions retain their two-width records.')
    # Qualify one older alternate sentence whose referenced curves now extend
    # further; retain its original numerical records and editorial notes.
    text=replace_once(text,
        r'The fitted and held-coordinate errors from the original split are given in Table~\ref{tab:app_local_fit_held}. The four-configuration validation evaluation is reported separately in Table~\ref{tab:app_local_validation}. Its before/after ratios are those shown in Figure~\ref{fig:local_calibration}.',
        r'Tables~\ref{tab:app_local_fit_held} and \ref{tab:app_local_validation} retain the earlier $L=256,4096$ results. The seven-width extension and all three error sets are reported in Table~\ref{tab:app_local_calibration_results}; its fitted and fresh-position ratios extend Figure~\ref{fig:local_calibration}.')
    assert re.findall(r'\\author.*',text)==re.findall(r'\\author.*',original.replace('\r\n','\n'))
    # Preserve the original line endings of every unchanged line, including
    # this draft's mixed-ending pasted material.
    old_lines=original.splitlines(True)
    old_normalized=original.replace('\r\n','\n').splitlines(True)
    new_lines=text.splitlines(True);parts=[]
    for tag,i,j,a,b in difflib.SequenceMatcher(None,old_normalized,new_lines,autojunk=False).get_opcodes():
        parts.append(''.join(old_lines[i:j]) if tag=='equal' else ''.join(new_lines[a:b]).replace('\n',nl))
    draft.write_bytes(''.join(parts).encode('utf-8'))
    patch=''.join(difflib.unified_diff(original.splitlines(True),draft.read_bytes().decode('utf-8').splitlines(True),
        fromfile='a/draft.tex',tofile='b/draft.tex'))
    (HERE/'manuscript.patch').write_bytes(patch.encode('utf-8'))
    target=NOTES/'figures/coset-calibration'
    spectrum=target/'response_spectrum.pdf';spectrum_hash=sha(spectrum)
    assert spectrum_hash==json.loads((HERE/'PROTOCOL.json').read_text())['response_spectrum_sha256']
    figure_records={}
    for suffix in ('.pdf','.png'):
        dest=target/('calibration_ratios'+suffix)
        saved=target/('calibration_ratios.before_width_extension_20261105_v1'+suffix)
        if not saved.exists():shutil.copy2(dest,saved)
        shutil.copy2(HERE/'figures'/('calibration_ratios'+suffix),dest)
        figure_records[dest.name]=dict(before_sha256=sha(saved),after_sha256=sha(dest),backup=str(saved))
    assert sha(spectrum)==spectrum_hash
    record=dict(draft=str(draft),backup=str(backup),before_sha256=BASELINE,after_sha256=sha(draft),
        response_spectrum_unchanged=True,response_spectrum_sha256=spectrum_hash,figures=figure_records,
        changed_ratio_captions=changed_figures,changed_primary_tables=changed_tables,authors_unchanged=True,
        preserved='Existing duplicated pasted versions/labels, unrelated sections, authors, stress and estimator/cost figures')
    previous_record.write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(installed=True,response_spectrum_unchanged=True,captions=changed_figures,tables=changed_tables)))

if __name__=='__main__':main()
