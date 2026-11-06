"""Install the 255-width results in the actual draft, preserving unrelated edits."""
from pathlib import Path
import difflib
import hashlib
import json
import re
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NOTES = ROOT.parent / 'WZW-project-notes'
BASELINE = '514707b455210bd4564f0c665d298bf6d8d0554d161037310ccd4ded1dc935e6'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def replace_once(text, old, new):
    assert text.count(old) == 1, (old[:80], text.count(old))
    return text.replace(old, new, 1)

MAIN = r'''\paragraph{Bounded calibration.}

For each presentation, we newly fit the $255$ distinct integer widths in
\begin{align*}
    \mathcal G_L=\{\operatorname{round}(10^{j/50}):j=0,\ldots,300\}.
\end{align*}
Rounding removes duplicate widths; no additional points are inserted. All $510$ fits start independently from $\theta=0$ and use the same continuum target. No fitted amplitudes are carried between widths, and no earlier fit values are appended. The loss remains
\begin{align}
    \mathcal L_{X,L}^{\mathrm{fit}}(\theta)
    =
    \frac{1}{2\cdot104}
    \left\|y_{X,F}(\theta;L)-y_{\mathrm{ref},F}\right\|_2^2
    +\frac{10^{-6}}{2}\|\theta\|^2.
    \label{eq:local_calibration_loss}
\end{align}
Its data term retains the denominator $104$, whereas the displayed fitted RMS uses $40$. Every fit allows up to twenty-four bounded local least-squares steps, with $|\theta_i|\leq0.3$, coordinate step limits $|\Delta\theta_i|\leq0.02$, the original gradient stopping tolerance, and actual-loss backtracking. The bounds, penalty, stopping rules and observable weights are unchanged.

The held coordinates are excluded from the loss, gradient, bounded solve, step acceptance and stopping test. Validation is evaluated only after fitting. Neither set selects the starting amplitudes or fitting parameters. These are the previously inspected fixed validation configurations, not a new independent sample.

Fitted RMS decreases at all $255$ widths for both presentations. This does not guarantee transfer to the other probes. Held RMS worsens at $35$ widths for $\mathrm W$ and $30$ for $\mathrm C$; validation worsens at $29$ and $35$, respectively. The largest validation after/before ratios are $1.04034$ for $\mathrm W$ at $L=218776$ and $1.55480$ for $\mathrm C$ at $L=2188$. Figure~\ref{fig:local_calibration} shows the fitted and validation ratios on this new grid alone. Their nonmonotone dependence on width is resolved without adding the earlier benchmark widths.

At $L=10^6$, validation ratios are $0.921068$ and $0.257934$, but the corresponding final absolute RMS values are $2.10865$ and $2.45236$ for $\mathrm W$ and $\mathrm C$. A larger fractional reduction therefore need not give smaller absolute error. The direct presentation has smaller final validation RMS at every sampled width in this fixed comparison. These results concern the stated finite law, metric and bounded calibration routine, not a universal architecture ranking or a certification of continuum accuracy. Table~\ref{tab:app_local_calibration_results} summarizes $F,H,V$ across the grid; Table~\ref{tab:calibration_loggrid_endpoints} gives absolute endpoint errors.

'''

CAPTION = r'''Local response and bounded calibration at $R^3$, $\epsilon_B^\star$, and $\alpha=0$. Blue denotes $\mathrm W$ and vermillion denotes $\mathrm C$. Left: the unchanged response spectrum at $L=256$, including its original numerical rank thresholds. Right: solid curves show fitted $F_{40}$ RMS after/before, and dashed curves show fresh-position $V_{104}$ RMS after/before. All $255$ distinct rounded log-grid widths from $1$ to $10^6$ are newly fitted from zero; no earlier fit values or extra width anchors enter this panel. The logarithmic horizontal axis and gray dotted reference at one are shared by all four curves. Lines join all evaluated points, without markers. Held-coordinate ratios are not plotted. Each ratio uses that presentation's own initial error. Tables~\ref{tab:app_local_calibration_results} and \ref{tab:calibration_loggrid_endpoints} give the three-set summary and absolute endpoint errors. These are engineering-scaled RMS values, not percentages or disk-pair relative $TT$ errors.'''

APPENDIX = r'''The new comparison contains $510$ freshly executed canonical-start fits, one per presentation at each of the $255$ distinct integer widths in $\mathcal G_L=\{\operatorname{round}(10^{j/50}):j=0,\ldots,300\}$. Duplicate rounded widths are removed, without filling the gaps. No old fit values or additional $L=256,4096$ anchors are imported. Each fit starts independently from $\theta=0$ and retains the same continuum target, finite-width evaluator and fixed $R^3$, $\epsilon_B^\star$, $\alpha=0$ law. The unchanged objective is
\begin{align}
    \mathcal L_X^{\mathrm{fit}}(\theta)
    =\frac{1}{2\cdot104}\sum_{i\in F}
       \bigl(\delta_{X,i}^{h}(\theta)\bigr)^2
      +\frac{10^{-6}}{2}\|\theta\|^2.
    \label{eq:app_local_fit_loss}
\end{align}
The data term is $40R_{X,F}^2/(2\cdot104)$, rather than one half of the displayed fitted RMS squared. Subset RMS denominators remain $40$, $64$ and $104$ for $F,H,V$. The original coordinate factors, ordering, realification, training mask and four validation configurations are unchanged.

Every fit allows at most twenty-four bounded local least-squares steps, with $|\theta_i|\leq0.3$, physical coordinate step cap $0.02$, penalty $10^{-6}$, original gradient tolerance $10^{-11}$ and actual-loss backtracking. The full original vector and Jacobian are evaluated, but $H$ is masked out of the loss, gradient, bounded solve, acceptance and stopping test. The validation vector is never passed to the optimizer. There is no restart selection, bias matching, weight search or transfer of gains across widths.

__TABLES__

Fitted RMS decreases in all $510$ fits. Validation RMS worsens at $29/255$ widths for $\mathrm W$ and $35/255$ for $\mathrm C$; held-coordinate RMS worsens at $35/255$ and $30/255$. Their maxima occur at different widths, as the table records. These counts describe the sampled grid rather than continuous intervals of width. All $70$ direct fits ending by the original gradient tolerance and the remaining $185$ direct and $255$ coset fits ending at the iteration budget are retained. No stopping rule is adjusted to improve the plotted outcomes. The greatest fixed-gain order-$24/40$ ratio change is $1.71\times10^{-10}$; this is integration sensitivity, not a rigorous total-error bound. All numerical before/after values, ratios, final gains and stopping outcomes are retained in the compact result records. The per-width full residuals and trajectories are checked before their authorized cleanup.

'''

def main():
    draft = NOTES / 'draft.tex'
    backup = NOTES / 'draft.before_calibration_loggrid_20261106_v1.tex'
    record_path = HERE / 'manuscript_installation.json'
    if not backup.exists():
        assert sha(draft) == BASELINE, 'Inspect subsequent user edits before installation.'
        shutil.copy2(draft, backup)
    assert sha(backup) == BASELINE
    if sha(draft) != BASELINE:
        assert record_path.exists() and sha(draft) == json.loads(record_path.read_text())['after_sha256']
    original = backup.read_bytes().decode('utf-8')
    nl = '\r\n' if '\r\n' in original else '\n'
    text = original.replace('\r\n', '\n')
    old_normalized = text

    # The user's draft includes three uncommented pasted alternatives. Update
    # their shared experiment, without selecting or removing a prose version.
    text, count = re.subn(r'\\paragraph\{Bounded calibration\.\}.*?(?=\\begin\{figure\})',
                          lambda _: MAIN, text, flags=re.S)
    assert count == 3, count
    text = replace_once(text, r'L\in\{1,10,10^2,10^3,10^4,10^5,10^6\},',
        r'L\in\mathcal G_L=\{\operatorname{round}(10^{j/50}):j=0,\ldots,300\},\qquad |\mathcal G_L|=255,')

    changed_figures = 0
    def update_figure(match):
        nonlocal changed_figures
        block = match.group(0)
        if 'figures/coset-calibration/calibration_ratios.pdf' not in block:
            return block
        body = block.rindex(r'\caption{') + len(r'\caption{')
        j = body
        depth = 1
        while depth:
            if block[j] == '{': depth += 1
            elif block[j] == '}': depth -= 1
            j += 1
        changed_figures += 1
        return block[:body] + '\n    ' + CAPTION + '\n    ' + block[j-1:]
    text = re.sub(r'\\begin\{figure\}.*?\\end\{figure\}', update_figure, text, flags=re.S)
    assert changed_figures == 3

    # Current appendix: replace the previous mixed-grid table and discussion.
    heading = r'\subsection{Bounded calibration and validation}'
    first = text.index(heading)
    body = text.index('The fourteen new fits', first)
    end = text.index(r'\paragraph{Ward and translation checks.}', body)
    tables = (HERE / 'APPENDIX_TABLES.tex').read_text().strip()
    text = text[:body] + APPENDIX.replace('__TABLES__', tables) + text[end:]
    text = replace_once(text,
        'The original symmetry probes use one current component and three separation choices.',
        'The following symmetry results remain the earlier $L=256,4096$ benchmark probes; they are separate from the new log-grid RMS comparison. The original symmetry probes use one current component and three separation choices.')

    # Keep the two older appendix alternatives, but remove their obsolete RMS
    # tables so they cannot silently append older points to the new comparison.
    alt = text.index(r'\paragraph{Bounded calibration and symmetry.}')
    keep = text.index('For the original one-current', alt)
    text = text[:alt] + r'''\paragraph{Bounded calibration and symmetry.}
The newly executed $255$-width experiment and unchanged loss, bounds, stopping rules and $F,H,V$ definitions are reported in Appendix~\ref{app:local_bounded_calibration} and Tables~\ref{tab:app_local_calibration_results}--\ref{tab:calibration_loggrid_endpoints}. No earlier RMS points are included in that comparison. The following separate symmetry probes retain their original benchmark widths and were not rerun on this grid.
''' + text[keep:]
    second = text.index(heading, text.index(heading) + len(heading))
    body = text.index('\n\n', text.index(r'\label{app:local_bounded_calibration}', second))
    end = text.index(r'\paragraph{Ward and translation checks.}', body)
    text = text[:body] + r'''

The canonical-start calibration comparison now uses only the $255$ distinct rounded log-grid widths, with $510$ new zero-start fits and unchanged numerical and fitting settings. The exact $F,H,V$ definitions, restricted loss and stopping rules are given in the current appendix discussion above. Tables~\ref{tab:app_local_calibration_results} and \ref{tab:calibration_loggrid_endpoints} replace the earlier two-width RMS tables. Validation remains the same previously inspected four-configuration bank, excluded from fitting and selection; its reevaluation is not new independent evidence. The separate Ward and translation records below retain the original benchmark widths.

''' + text[end:]

    p0 = text.index('The earlier reporting audit used retained scalar summaries')
    p1 = text.index(r'\BS{PASTED}', p0)
    text = text[:p0] + r'''For the new log-grid comparison, the same finite-width evaluator and width-independent integrated coefficients were regenerated without changing the numerical law. All $3060$ before/after RMS values and $1530$ ratios were recomputed directly from saved residual vectors before cleanup, with relative agreement within $6.7\times10^{-16}$. At fixed fitted gains, changing quadrature order from $24$ to $40$ changes the ratios by at most $1.71\times10^{-10}$. This checks numerical sensitivity without refitting or using validation for selection. Coefficient reuse agrees bit for bit with fresh evaluator values and Jacobians at representative widths.

The frozen protocol, all-width scalar summaries, final parameter vectors, residual-verification records, plotting source and cleanup manifest are in \texttt{section4-calibration-\allowbreak loggrid-20261106-v1}. All $510$ fits in the new comparison were newly executed; no old result files were imported. The response-spectrum panel, Gaussian stress/grid findings, estimator and timing measurements retain their original provenance. No corresponding campaign was rerun for this width scan.

''' + text[p1:]
    assert not re.search(r'seven.width|fourteen|tab:app_local_fit_held|tab:app_local_validation', text)
    assert re.findall(r'\\author.*', text) == re.findall(r'\\author.*', old_normalized)
    conclusion = ('Two neural presentations can reproduce the same limiting physical current theory while having different finite approximation spaces, conditioning, higher-moment fluctuations, and computational costs. Those differences depend on the regulator, width, spectral law, calibration metric, and estimator.')
    assert text.count(conclusion) == old_normalized.count(conclusion)
    old_lines = original.splitlines(True)
    old_norm_lines = old_normalized.splitlines(True)
    new_lines = text.splitlines(True)
    parts = []
    for tag,i,j,a,b in difflib.SequenceMatcher(None,old_norm_lines,new_lines,autojunk=False).get_opcodes():
        parts.append(''.join(old_lines[i:j]) if tag == 'equal' else ''.join(new_lines[a:b]).replace('\n',nl))
    draft.write_bytes(''.join(parts).encode('utf-8'))
    patch = ''.join(difflib.unified_diff(original.splitlines(True),draft.read_bytes().decode('utf-8').splitlines(True),fromfile='a/draft.tex',tofile='b/draft.tex'))
    (HERE/'manuscript.patch').write_bytes(patch.encode('utf-8'))

    target = NOTES/'figures/coset-calibration'
    protocol = json.loads((HERE/'PROTOCOL.json').read_text())
    spectrum = target/'response_spectrum.pdf'
    assert sha(spectrum) == protocol['response_spectrum_sha256']
    figures = {}
    for suffix in ('.pdf','.png'):
        dest = target/('calibration_ratios'+suffix)
        saved = target/('calibration_ratios.before_loggrid_20261106_v1'+suffix)
        if not saved.exists(): shutil.copy2(dest,saved)
        shutil.copy2(HERE/'figures'/dest.name,dest)
        figures[dest.name] = dict(before_sha256=sha(saved),after_sha256=sha(dest),backup=str(saved))
    record = dict(draft=str(draft),backup=str(backup),before_sha256=BASELINE,after_sha256=sha(draft),
        response_spectrum_unchanged=True,response_spectrum_sha256=sha(spectrum),figures=figures,
        changed_ratio_captions=changed_figures,authors_unchanged=True,concluding_paragraph_unchanged=True,
        new_fits=510,unique_widths=255,old_RMS_tables_replaced=True,
        preserved='Unrelated edits, pasted prose alternatives, stress/TT findings, spectrum, estimator/cost and original symmetry records')
    record_path.write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(installed=True,captions=changed_figures,new_fits=510,unique_widths=255)))

if __name__ == '__main__':
    main()
