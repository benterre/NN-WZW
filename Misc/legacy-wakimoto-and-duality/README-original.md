# Neural-Network WZW numerics — Wakimoto machine

Monte-Carlo verification of **Wess–Zumino–Witten (WZW) current-algebra
correlators** built from random-feature ("cosnet") neural networks, in the
**Wakimoto free-field representation**. The repository now separates exact
representation-resolved level–rank tests from stochastic random-feature Ward
tests, so a central-charge identity is never presented as a full duality.

The main deliverable is [`Wakimoto_claude.py`](Wakimoto_claude.py);
[`Wakimoto.py`](Wakimoto.py) is the original exploratory code it grew out of.

---

## 1. The physics in one paragraph

A free 2d field is modelled as a wide random network, e.g. a boson
$\phi(z)=\tfrac{1}{\sqrt N}\sum_i a_i\cos(W_i z+\bar W_i\bar z+\gamma_i)$ with
Gaussian weights $a_i\sim\mathcal N(0,1)$, momenta $W_i$ drawn from a regulated
measure on an annulus $[\Lambda_{\rm IR},\Lambda_{\rm UV}]$, and uniform phases
$\gamma_i$. Statistical averages over the network parameters reproduce CFT
correlators as $N\to\infty$. In the **Wakimoto representation** one combines
`rank(g)` such bosons with one $\beta\gamma$ ghost pair per positive root to
realise the affine current algebra $\hat{\mathfrak g}_k$ for any simple Lie
algebra $\mathfrak g$. The currents, their two-point functions, the level $k$,
and the Sugawara central charge $c=k\dim\mathfrak g/(k+h^\vee)$ all become
things you can *measure* from samples.

---

## 2. What `Wakimoto_claude.py` gives you

| Capability | Entry point |
|---|---|
| $\widehat{\mathfrak{su}}(2)_k$ current 2-pt functions $\langle hh\rangle,\langle ef\rangle,\langle TT\rangle,\dots$ | `WZWSU2`, `run_su2` |
| Any simple Lie algebra A/B/C/D/G₂/F₄: Cartan current matrix $\langle H^aH^b\rangle$, stress-tensor sectors | `SimpleLieAlgebra`, `WakimotoModel`, `run_general` |
| **Central charge measured from the MC $\langle TT\rangle$ data** (not analytic formulas) | `central_charges_mc`, `run_su2_cscan` |
| **Level-rank duality** sum rules, embedding checks, measured level $\hat k$ | `run_level_rank` |
| Exact spectra, modular data, fusion, conformal embeddings, KZ controls, and bounded sector search | `level_rank.py`, `run_exact_level_rank`, `run_level_rank_discovery` |
| $10^8$-feature $SU(2)_3$ full-current, primary-Ward, and local-screening benchmark | `SU2RandomFeatureDynamics`, `run_random_feature_level_rank` |
| Typed ADE candidate-duality sweep with plane/two-torus fingerprints and exact promotion gates | `candidate_duality.py`, `run_candidate_duality_sweep` |

### 2.1 Two estimation modes

`WZWSU2(..., mode=...)` and the general machine support:

* **`"analytic"` (default) — semi-analytic Wick estimator.** Conditional on the
  momenta and phases, every field is *linear* in the Gaussian weights, so any
  product correlator collapses (via Isserlis/Wick) to sums of products of
  per-sample covariances. The Gaussian weights are never sampled. This removes
  all Gaussian variance and is exact; combined with analytic phase averaging
  and dropping angular monomials of exactly-zero mean, it makes ⟨TT⟩ roughly
  10⁵× cheaper than naive sampling.
* **`"mc"` — full sampling** of $a_i,b_i,c_i$ and momenta, i.e. the original
  strategy. Kept as an independent cross-check.

Both agree with the known closed-form results to ≲1 % (see Example 1 of
[`examples.ipynb`](examples.ipynb)).

### 2.2 Central charge from Monte-Carlo (the important part)

The central charge is extracted **only from measured correlators** — no Bessel
integrals enter the estimate. The pipeline is:

1. **Calibrate** against three elementary free theories whose central charge is
   known a priori (`measure_reference_shapes`): one free boson (`c=1`), one
   $\beta\gamma$ pair (`c=2`), one unit-background-charge boson (`Δc=-12`).
   Their MC-measured correlator shapes `R_b, R_g, R_d` are the *only* input.
2. **Extract** $\hat c$ from the target algebra's measured $\langle TT\rangle$
   three ways:
   * **Method A** — sector-by-sector MC ratios to the reference shapes;
   * **Method B** — subtract the known-multiplicity boson/ghost sectors
     (measured shapes × integer field content) from the full $\langle
     TT\rangle$ curve and fit the single dilaton amplitude;
   * **Method C** — the naive $a/z^4$ slope (a *negative control*: it fails,
     because the statistical ghost propagator is $i\times\text{real}$ so ghost
     loops enter $\langle TT\rangle$ with the opposite sign to the CFT).
3. The affine level $\hat k$ is independently measured from the Cartan
   $\langle H^aH^a\rangle$ data.

Errors come from **per-batch scatter** (each batch mean is stored), not
analytic propagation.

### 2.3 Level-rank duality

`run_level_rank` tests, entirely from MC data:

* sum rules $c(\mathfrak g,k)+c(\tilde{\mathfrak g},\tilde k)=\{Nk-1,\ Nk/2,\ 2Nk\}$
  for A / B,D / C families;
* the conformal-embedding form $c(\mathrm{su}(N)_k)+c(\mathrm{su}(k)_N)=c(\mathrm{su}(Nk)_1)$
  with **both sides simulated**;
* the measured level $\hat k$ of each algebra vs. the rank of its dual.

All classical-family sum rules are satisfied at the 0.1–0.5 % level; see
`figures/WZW_levelrank_MC_*_claude.pdf` and
`figures/WZW_su2_c_vs_k_MC_*_claude.pdf`.

These are vacuum-sector sum rules, not a proof of full level–rank duality.
The stronger `exact-levelrank` route constructs integrable modules, modular
$S,T$, Verlinde fusion, simple-current/orbit maps, conformal-embedding
branching matrices, Fibonacci braid data, and an $SU(2)_3$ KZ monodromy
control. The `rf-levelrank` route then validates the complete $SU(2)_3$
Wakimoto currents plus local highest-weight and screening Ward probes using
$10^8$ projected radial features per moment. The global-worldsheet route adds
KZ transport, branch-tracked continuum and random-feature screening blocks,
and torus current/ghost kernels. The non-Cartan $SU(3)_2$ random-feature
realization remains explicitly open; see
[`LEVEL_RANK_VALIDATION_AND_SEARCH.md`](LEVEL_RANK_VALIDATION_AND_SEARCH.md).
For the new dynamical and worldsheet results, see
[`NN_WZW_GLOBAL_WORLDSHEETS.md`](NN_WZW_GLOBAL_WORLDSHEETS.md).
For the large candidate sweep and its exact rejection/certification gates, see
[`NN_WZW_CANDIDATE_DUALITY_SEARCH.md`](NN_WZW_CANDIDATE_DUALITY_SEARCH.md).

---

## 3. Installation

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/mac: source .venv/bin/activate
pip install -r requirements.txt
```

**GPU (optional but recommended).** The code is written against
[CuPy](https://cupy.dev/); install the wheel matching your CUDA toolkit
(e.g. `pip install cupy-cuda12x`). With no GPU/CuPy it transparently falls
back to NumPy on the CPU — correct, just slower. A full `run_level_rank`
sweep is ~1 h on an RTX-class GPU.

---

## 4. Usage

### Command line

```bash
python Wakimoto_claude.py su2        # su(2)_k current 2-pt functions vs exact
python Wakimoto_claude.py general    # Cartan matrices + T-sectors, A/B/C/D/G2
python Wakimoto_claude.py cscan      # su(2)_k central charge vs k, from MC <TT>
python Wakimoto_claude.py levelrank  # level-rank duality study
python Wakimoto_claude.py exact-levelrank     # exact RCFT/embedding validation
python Wakimoto_claude.py discover-levelrank  # bounded full/sectorial search
python Wakimoto_claude.py rf-levelrank        # 10^8-feature SU(2)_3 Ward run
python Wakimoto_claude.py global-worldsheets  # KZ, screened blocks, torus kernels
python Wakimoto_claude.py candidate-dualities # broad ADE candidate screen
python Wakimoto_claude.py all        # everything (long)
```

### From Python

```python
import Wakimoto_claude as W

# su(2)_5 current correlators (semi-analytic), writes a figure to figures/
W.run_su2(k=5, N=8192, n_batches=120, batch_size=1024)

# so(8)_2 : Cartan matrix + stress-tensor sectors + MC central charge
g, cc, mc = W.run_general("D", 4, k=2)
print(mc["cA"], mc["c_sugawara"])     # measured vs. exact central charge

# Reproduce the level-rank study
rows, results = W.run_level_rank()
```

See [`examples.ipynb`](examples.ipynb) for a guided tour with inline plots.

Lie-algebra families are labelled `("A", n)`=$\mathrm{su}(n{+}1)$,
`("B", n)`=$\mathrm{so}(2n{+}1)$, `("C", n)`=$\mathrm{sp}(n)$,
`("D", n)`=$\mathrm{so}(2n)$, plus `("G", 2)`, `("F", 4)`.

### Key parameters

| Parameter | Meaning | Typical |
|---|---|---|
| `N` | network width (modes per field). Larger ⇒ closer to CFT & lower variance | 4096–8192 |
| `k` | affine level | 1–10 |
| `n_batches`, `batch_size` | MC statistics = their product | 250 × 384 |
| `k_min`, `k_max` | annulus IR / UV momentum cutoffs $\Lambda_{\rm IR},\Lambda_{\rm UV}$ | 1e-3, 1e3 |
| `epsilon` | regulator on the momentum measure; larger ⇒ lower variance | 0.1–0.5 |
| `mode` | `"analytic"` (Wick) or `"mc"` (full sampling) | `"analytic"` |

---

## 5. Repository layout

```
Wakimoto_claude.py   main code (optimized machine + MC central charges + duality)
nn_wzw_global.py     large-width KZ, screening-contour, and torus benchmarks
level_rank.py        exact RCFT, conformal-embedding, and discovery engine
candidate_duality.py infinite-width ADE fingerprints and typed candidate search
structural_validator.py exact embedding certificates and primary-count gates
NN_WZW_GLOBAL_WORLDSHEETS.md  strategy, results, limitations, and references
NN_WZW_CANDIDATE_DUALITY_SEARCH.md  broad-search strategy, audit, and results
Wakimoto.py          original exploratory code (uses a trained NN regulator)
examples.ipynb       worked examples with inline plots
requirements.txt     Python dependencies
cutoff_net.pth       trained regulator weights (for Wakimoto.py only)
figures/             all generated PDF figures (committed)
data/                cached MC arrays — regenerated on demand, git-ignored
```

Figures produced by this repository carry a `_claude` suffix to distinguish
them from the earlier `Wakimoto.py` outputs. `data/*.npz` caches store the
per-batch results keyed to the evaluation grid, so re-running is instant once a
configuration has been computed, and derived quantities can be re-fit without
re-simulating.

---

## 6. Method notes / gotchas

* **Statistical conventions** ($\sigma=1$): momenta drawn
  from $p_A(W)\propto e^{-\epsilon|W|}/|W|^2$ on the annulus; correlators reduce
  to Bessel integrals $I_n(a,b)=\int_a^b x^{n-1}J_n(x)e^{-\epsilon' x}\,dx$.
  These closed forms are used **only** for plot overlays and the internal
  `ExactStat` cross-check, never for the MC central-charge extraction.
* **Why the naive slope fails.** The $\beta\gamma$ propagator in this ensemble
  is imaginary$\times$real, so ghost loops contribute to $\langle TT\rangle$
  with sign opposite to the CFT, and different sectors carry different powers of
  $1/Z$. A single power-law fit therefore cannot recover $c$ — calibration
  against measured reference shapes is essential.
* **Reproducibility.** All randomness is seeded per batch via
  `numpy.random.SeedSequence`; results are deterministic given
  `(seed, N, batch, ...)`.
