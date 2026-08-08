# `level_rank_alignment_atlas_v1`

Every level-rank pair whose **both** sides and whose cominimal bridge are
already certified in the frozen backend, audited for semantic-alignment
structure. Four pairs. Parts A–J are exact combinatorics on exact orbit-fusion
tensors; Part K is a cheap ridge sanity check and nothing else. No new training
sweep was run, no manuscript was touched, and nothing here is a duality claim.

The question is whether the structure found for `SU(3)₄ ↔ SU(4)₃` in
`30e5caf` is generic. Two of its headline features turn out **not** to be, and
one of its conclusions is sharpened into a correction.

## A. All four pairs reconfirmed

Affine-current sectors PASS on all 8 theories, primary alcoves CERTIFIED on all
8 (every weight tested equals every readout implemented), cominimal orbit map
well-defined and bijective on all 4, orbit-fusion equality PASS with 0
mismatches on all 4. Backend artifact hashes pinned in `certified_pairs.json`.

Nothing below was assumed. Orbit counts, orbit-size multisets and freeness were
read from the backend per pair:

| pair | P_L | P_R | Q | orbit sizes L | orbit sizes R | simple current free | tensor entries |
|---|---|---|---|---|---|---|---|
| SU(2)₃ ↔ SU(3)₂ | 4 | 6 | 2 | [2,2] | [3,3] | yes | 8 |
| SU(2)₄ ↔ SU(4)₂ | 5 | 10 | 3 | **[1,2,2]** | **[2,4,4]** | **no** | 27 |
| SU(2)₅ ↔ SU(5)₂ | 6 | 15 | 3 | [2,2,2] | [5,5,5] | yes | 27 |
| SU(3)₄ ↔ SU(4)₃ | 15 | 20 | 5 | [3,3,3,3,3] | [4,4,4,4,4] | yes | 125 |

`Q_L = Q_R` on every pair, as required before proceeding. **The simple-current
action is not free on SU(2)₄ ↔ SU(4)₂** — it has a fixed point on both sides.
That is exactly the case the instruction not to assume freeness was protecting
against, and it is the one pair where orbit multiplicities could have come out
non-integral.

## B. Exact semantic tensors

The backend's Verlinde fusion is floating. Every entry was compared with its
nearest integer before any integer was adopted; the worst residual over all
eight theories is **2.9 × 10⁻¹⁵**, against a declared tolerance of 10⁻⁶. Orbit
multiplicities are then exact rationals `Fraction(Σ N_ijk, |a||b|)`, and
integrality was **verified, not assumed** — including on the non-free pair,
where it holds. Coefficient sets are {0,1} for pairs 1 and 3 and {0,1,2} for
pairs 2 and 4.

The frozen Θ intertwines the complete tensor on every pair: **0 mismatches out
of 8 / 27 / 27 / 125**.

## C–D. Automorphisms and the alignment hypothesis space

`Q! ≤ 120` everywhere, so `Aut(M)` was obtained by full exact enumeration of
`S_Q`; generators were then re-closed from scratch and compared with the
enumerated group as a set.

| pair | \|Aut(M_L)\| | \|Aut(M_R)\| | generators (right) | conjugate under Θ | B = Q!/\|Aut\| | H_align |
|---|---|---|---|---|---|---|
| SU(2)₃ ↔ SU(3)₂ | 1 | 1 | — | ✓ | 2 | **1.000 bits** |
| SU(2)₄ ↔ SU(4)₂ | 1 | 1 | — | ✓ | 6 | **2.585 bits** |
| SU(2)₅ ↔ SU(5)₂ | 1 | 1 | — | ✓ | 6 | **2.585 bits** |
| SU(3)₄ ↔ SU(4)₃ | 2 | 2 | (0,3,2,1,4) | ✓ | 60 | **5.907 bits** |

`H_align` is `log₂` of a finite count of alignment classes. It is not mutual
information and not bits transmitted per observation, and nothing below treats
it as either.

Three of the four pairs have a **trivial** semantic automorphism group. The
order-2 group of `SU(3)₄ ↔ SU(4)₃` is not a family feature.

## E. Distortion spectra — and the first non-generic feature

Θ is the **unique** zero class modulo automorphisms on every pair; no second
zero exists inside or outside the quotient, so the alignment definition needed
no repair.

| pair | wrong d1 min | median | max | identity rank | identity d1 | Θ = identity? |
|---|---|---|---|---|---|---|
| SU(2)₃ ↔ SU(3)₂ | 3/4 = 0.750 | 0.750 | 0.750 | 1 / 2 | 0 | **yes** |
| SU(2)₄ ↔ SU(4)₂ | 4/9 = 0.444 | 20/27 = 0.741 | 26/27 = 0.963 | 1 / 6 | 0 | **yes** |
| SU(2)₅ ↔ SU(5)₂ | 2/27 = 0.074 | 14/27 = 0.519 | 14/27 = 0.519 | 1 / 6 | 0 | **yes** |
| SU(3)₄ ↔ SU(4)₃ | 26/125 = 0.208 | 68/125 = 0.544 | 76/125 = 0.608 | 2 / 60 | 0.208 | no |

**The identity permutation is the certified alignment on three of the four
pairs.** It is not merely low-distortion there; it *is* Θ. This settles the
question the previous campaign raised, and it settles it in a way that
undercuts the control rather than the result: `NO_ALIGNMENT` is not a wrong
alignment at all on three quarters of the certified family, and on the fourth
it is the best of 59. Across this family the identity control never behaves
like a random wrong alignment.

The honest reading is that this is a statement about **labelling convention**,
not about physics. Orbit indices come from the backend's canonical ordering of
primaries on each side, and on the SU(2) pairs that ordering already lines the
two sides up. Any campaign that uses "identity = no alignment" as its negative
control is therefore measuring the convention, and the previous campaign's
`CERTIFIED_BEATS_NO_ALIGNMENT` null is now explained twice over.

Ranks are reported as bands where `d1` ties: the previous campaign's SHUFFLED
"rank 25" is the bottom of a **four-way tie at d1 = 0.528 spanning ranks
25–28**, and a single rank index there is a tie-break artifact. The `d1`
multiset over all 60 classes matches `30e5caf` exactly.

## F. Exact identification complexity

Minimum hitting sets by exhaustive branch enumeration, with impossibility at
every smaller size certified by the enumeration itself (all subsets checked and
rejected), and the returned set independently re-verified to leave exactly one
survivor.

| pair | m* | canonical minimum set | # minimum sets | greedy | greedy optimal |
|---|---|---|---|---|---|
| SU(2)₃ ↔ SU(3)₂ | 1 | {(0,0,1)} | 6 | 1 | ✓ |
| SU(2)₄ ↔ SU(4)₂ | 1 | {(1,2,1)} | 3 | 1 | ✓ |
| SU(2)₅ ↔ SU(5)₂ | 2 | {(0,0,1), (1,1,1)} | 18 | 2 | ✓ |
| SU(3)₄ ↔ SU(4)₃ | 3 | {(0,0,0), (1,2,0), (1,2,4)} | 1462 | 3 | ✓ |

Every pair needs **at least one** calibration observation, and greedy achieves
the optimum on all four.

## G. The full ε phase diagram — and the correction

`m_ε` was computed as an exact piecewise-constant function on every interval
induced by the pair's own distinct wrong-class `d1` values. No preselected grid.

For `SU(3)₄ ↔ SU(4)₃` the required checks hold: `m_ε = 3` for every ε ≤ 0.20,
and the best wrong `d1` is 26/125 = 0.208. **The first transition sits exactly
at ε = 26/125 = 0.208, where `m_ε` drops from 3 to 2** — the very next
distortion level above the old five-point grid's last point.

That corrects the previous campaign's reading. `30e5caf` concluded "tolerance
buys nothing; approximate alignment complexity equals exact identification
complexity throughout." The correct statement is narrower: tolerance buys
nothing **below ε = 0.208**, and buys a saving immediately at it. The class you
have to be willing to tolerate to get that saving is precisely the identity
class. The old conclusion was true of the tested grid and false of the function.

Across the family:

| pair | m* | first ε transition | m_ε after it | m_ε reaches 0 at |
|---|---|---|---|---|
| SU(2)₃ ↔ SU(3)₂ | 1 | 3/4 = 0.750 | 0 | 0.750 |
| SU(2)₄ ↔ SU(4)₂ | 1 | 4/9 = 0.444 | 1 | 26/27 = 0.963 |
| SU(2)₅ ↔ SU(5)₂ | 2 | **2/27 = 0.074** | **1** | 14/27 = 0.519 |
| SU(3)₄ ↔ SU(4)₃ | 3 | **26/125 = 0.208** | **2** | 76/125 = 0.608 |

Task-tolerant alignment is strictly cheaper than exact identification on three
of four pairs (on SU(2)₄ ↔ SU(4)₂ it cannot be, because `m* = 1` already). On
SU(2)₅ ↔ SU(5)₂ the saving arrives at a distortion of 0.074, which is small by
any measure — that pair has a wrong alignment which misroutes only 2 of its 27
semantic triples.

## H. Optimal vs greedy vs random

Exact enumeration of all `C(Q³, m)` subsets wherever that is ≤ 400 000; beyond
it, deterministic Monte Carlo (20 000 draws, fixed seed) with 95% intervals.
The mode is recorded per row in `random_calibration_curves.csv`.

| pair | m* | greedy | random 95% scale |
|---|---|---|---|
| SU(2)₃ ↔ SU(3)₂ | 1 | 1 | **2** |
| SU(2)₄ ↔ SU(4)₂ | 1 | 1 | **7** |
| SU(2)₅ ↔ SU(5)₂ | 2 | 2 | **21** (of 27 triples) |
| SU(3)₄ ↔ SU(4)₃ | 3 | 3 | **17** |

The gap between designed and random calibration is large everywhere and is
worst where a wrong class is nearly invisible: SU(2)₅ ↔ SU(5)₂ needs 2 chosen
observations but 21 random ones out of a universe of 27, because the offending
class disagrees on only two triples.

## I. Join with the frozen capacity audit

Read from `campaigns/level_rank_capacity_v1`; no aggregate capacity scalar was
invented.

| pair | primitive channels 2NK | current width L/R | current mults L/R | primaries L/R | cheaper local presentation |
|---|---|---|---|---|---|
| SU(2)₃ ↔ SU(3)₂ | 12 = 12 | 3/8 | 12/18 | 4/6 | **left (lower rank)** |
| SU(2)₄ ↔ SU(4)₂ | 16 = 16 | 3/15 | 16/32 | 5/10 | **left (lower rank)** |
| SU(2)₅ ↔ SU(5)₂ | 20 = 20 | 3/24 | 20/50 | 6/15 | **left (lower rank)** |
| SU(3)₄ ↔ SU(4)₃ | 24 = 24 | 8/15 | 36/48 | 15/20 | **left (lower rank)** |

Primitive channels are swap-invariant on every pair. Current width, tensorized
current multiplications and local primary count are all strictly smaller on the
lower-rank side on every pair, with no exception and no tie. Kernel effective
dimensions on the frozen declared λ-grid are carried through unchanged in
`architecture_capacity_join.csv`.

## J. Family-level statements, pair by pair

Four points. These are exact statements about these four pairs and are not
scaling laws; nothing is extrapolated to any pair outside the atlas.

| question | answer |
|---|---|
| nonzero alignment entropy on every pair? | **yes** — 1.000, 2.585, 2.585, 5.907 bits |
| nonzero generic calibration on every pair? | **yes** — m* = 1, 1, 2, 3 |
| Θ uniquely zero modulo semantic automorphisms? | **yes**, all four |
| identity systematically low-distortion? | **yes, and more than that** — identity *is* Θ on pairs 1–3; rank 2/60 on pair 4. SU(3)₄ ↔ SU(4)₃ was not exceptional; it was the *only* pair where identity is even wrong |
| greedy achieves m*? | **yes**, all four |
| task-tolerant m_ε below m*? | **yes on 3 of 4** (pairs 1, 3, 4); impossible on pair 2 since m* = 1 |
| lower-rank side cheaper locally? | **yes**, all four, on all three cost measures |
| nontrivial Aut(M)? | **no** — only pair 4 |
| simple-current action free? | **no** — fails on pair 2 |

## K. Cheap ridge cross-pair sanity check

Run only after A–J, fixed pipeline, ridge teacher and ridge student, no MLP.
**Skip criterion:** fewer than 27 semantic orbit triples, or fewer than 3 wrong
alignment classes. SU(2)₃ ↔ SU(3)₂ is skipped on both counts (8 triples, 1
wrong class).

| pair | Θ | identity | median wrong | worst wrong | constant baseline | Θ beats constant |
|---|---|---|---|---|---|---|
| SU(2)₄ ↔ SU(4)₂ | 0.5934 | 0.5934 | 0.6364 | 0.6162 | 0.5185 | **no** |
| SU(2)₅ ↔ SU(5)₂ | 0.3867 | 0.3867 | 0.4830 | 0.5588 | 0.4815 | yes |
| SU(3)₄ ↔ SU(4)₃ | 0.3834 | 0.3882 | 0.5748 | 0.5082 | 0.4320 | yes |

SU(2)₄ ↔ SU(4)₂ **fails a learnability gate**: even the certified alignment is
worse than the MAE-optimal constant predictor, so that row's ordering carries
no information and is not interpreted.

On the two interpretable pairs the coarse separation holds — the
zero-distortion alignments beat every wrong one, on every pair including the
ungated one. But the fine ordering does **not** survive:

- On `SU(3)₄ ↔ SU(4)₃` the maximum-`d1` class (0.608) gives a *lower* student
  MAE (0.508) than the median class (0.544 → 0.575). The inversion is already
  present in the pseudo-labels, so it is not a learner effect.
- The decisive probe is at **fixed** distortion. On `SU(2)₅ ↔ SU(5)₂` three
  classes share `d1` = 14/27 exactly and their student MAEs span
  **0.483 – 0.559, a spread of 0.076** — nearly four times the predeclared 0.02
  effect threshold. On `SU(3)₄ ↔ SU(4)₃` four classes tie at `d1` = 0.608 and
  span 0.496 – 0.508.

So `d1` predicts downstream error coarsely and does not determine it. The
previous campaign's Spearman 0.795 was consistent with this all along; the tie
probe is what makes the residual visible. It also explains a discrepancy: that
campaign's "worst wrong" class and this one's are different members of the same
four-way tie, which is why their student MAEs differ by 0.09.

## L. Controls

All eight pass. Every frozen Θ intertwines the full semantic tensor (0
mismatches, four pairs); left and right Aut groups are conjugate under Θ on all
four; distortion is identical across every representative of every alignment
class; simultaneous semantic relabelling of both sides leaves `|Aut|`, the class
count, the entire distortion spectrum and `m*` invariant on all four;
`SU(3)₄ ↔ SU(4)₃` reproduces `30e5caf` (Θ = (0,1,3,2,4), 60 classes, identity
rank 2 at d1 = 0.208, SHUFFLED d1 = 0.528, max 0.608, m* = 3, full `d1`
multiset identical); the hitting-set certificates are independently
re-verified, including exhaustive rejection at size m*−1; no backend quantity is
described as neural — "neural affine/primary certification" appears only as the
quoted name of a frozen artifact; and no uncertified pair enters the atlas.

## Claim boundary

Four pairs, all with `Q ≤ 5`, three of them SU(2)-based with `K ≤ 5`. Two of
the four share `Q = 3`, so the atlas really contains three distinct semantic
sizes. Every conclusion is a finite exact statement about these four pairs;
**no scaling law is claimed and nothing is extrapolated** to `Q > 5`, to other
ranks, or to pairs whose sides are not certified. `H_align` is a class count in
bits and nothing else. Part K is a single ridge configuration on one feature
set with one target, one of its three pairs is gated out as unlearnable, and it
was run only as a sanity check on the fusion-distortion interpretation — it is
not a learning result. No duality is claimed. Nothing is called compression.

## Paper-level interpretation

The alignment structure is real across the family and it is not uniform.

What is generic: every certified pair has a genuine alignment problem (nonzero
entropy, 1.0 to 5.9 bits), Θ is always the unique exact solution, at least one
calibration observation is always required, greedy always finds an optimal
calibration set, random calibration is always far more expensive than designed,
and the lower-rank side is always the cheaper local presentation on all three
cost measures. Those seven statements hold on four of four.

What is not generic: the nontrivial semantic automorphism group (one pair of
four), the free simple-current action (three of four), and — the important one —
the status of the identity map. On three of four pairs the certified alignment
*is* the identity permutation. This is a fact about the backend's canonical
orbit labelling, but it has a sharp methodological consequence: **"no
alignment" is not a usable negative control anywhere in this family.** On three
pairs it is the right answer by construction and on the fourth it is the best
wrong answer out of 59. Every campaign in this line that used it as a control
was measuring a labelling convention. A wrong-alignment control has to be drawn
from the distortion spectrum, not from the identity.

The second correction runs the other way and costs the previous campaign a
conclusion. Computing `m_ε` as a function rather than on a grid shows the
transition for `SU(3)₄ ↔ SU(4)₃` sits exactly at 0.208, one distortion level
above where the old grid stopped. Approximate alignment is cheaper than exact
identification on three of four pairs, at tolerances as low as 0.074. "There is
no discount for tolerance" was an artifact of the grid.

What the certified bridge buys is unchanged and is still best stated in label
cost: it supplies the exact alignment for zero target observations where a
generic procedure pays m* — and, since random sampling needs 2 to 21
observations for 95% identification, the designed-versus-undesigned gap is
larger than the exact-versus-approximate one on every pair here. That remains
exact combinatorics. The downstream accuracy claim stays unsupported, and the
fixed-distortion probe now shows why it will be hard to support: alignments with
identical exact semantic distortion differ downstream by four times the
predeclared effect threshold, so `d1` cannot be the whole story about what a
wrong alignment costs a learner.
