# Direct geometric sampling of the finite NN field

The new CPU prototype, [direct_wzw_geometric_metropolis.py](direct_wzw_geometric_metropolis.py), samples the positive kinetic measure directly. It avoids importance weights from the earlier action. The interacting WZ phase can be evaluated on the retained fields. This is a finite neural-network sampler test; it does not establish a continuum WZW model or a central charge.

The boundary value is the identity on a triangulated square. Each free node carries $q_v\in S^3$, identified with $g_v=q_v^0 I+i q_v^a\sigma_a$. On each triangle the field is the normalized affine interpolation of its three node values:

```math
q(x)=\frac{\sum_v\lambda_v(x)q_v}{\left|\sum_v\lambda_v(x)q_v\right|},
\qquad
S_{\rm kin}=\frac{k}{4\pi}\int_\Sigma |\partial_\mu q|^2\,d^2x.
```

A full-rank sine feature matrix maps the NN coefficients to the principal logarithms of the free nodes. The exponential map gives the node matrices, followed by the normalized affine interpolation. The saved coefficients therefore describe the same matrix field used in the action. Every retained field is checked by reconstructing its matrices at all nodes and at two interior probes. The run fails if either error exceeds $2\times10^{-12}$. The exact south pole has no unique principal logarithm and halts the run as an unresolved representation; it is never replaced by a clipped value.

A proposal chooses one free node uniformly and multiplies it by an independent group increment. The increment has a uniform direction on $S^2$ and a signed angle uniformly distributed on $[-0.7,0.7]$. Its law is invariant under inversion. Left multiplication preserves Haar measure, so the forward and reversed proposal kernels have equal density relative to Haar measure. The Metropolis acceptance is

```math
\alpha(q,q')=\min\left(1,\exp[-S_{\rm num}(q')+S_{\rm num}(q)]\right).
```

No coordinate Jacobian is needed in this nodal update. The principal logarithm and Fourier solve are a change of representation of saved fields, not a second weight in the sampling measure. A sweep consists of as many random node updates as there are free nodes.

$S_{\rm num}$ is the deterministic numerical kinetic action. Each face uses the existing whole-cell normalization test and parameter-space subdivision. Increasing quadrature orders must pass two successive checks, with tolerance $10^{-9}(1+|S_f|)$. Each face keeps its value at its own first successful order. This last condition matters: stopping all requested faces at a common order would make a cached face energy depend on the other faces in the request. An audit found this defect before the first sampler run, and it was repaired. Full-mesh, individual-face and reordered patch evaluations now agree bitwise in the regression test.

Only incident faces are recalculated after a node proposal. An unresolved geometric or quadrature evaluation aborts the entire run. It is not counted as a Metropolis rejection, and no failed field is dropped from an ensemble. The last valid field, unresolved proposal, random-generator state and completed records are saved. The CPU time limit is checked before each sweep; it is not a hard interruption of a quadrature evaluation already in progress.

## Independent one-node control

For the $n=2$ mesh, there is one free node. Write it as $q=(\cos r,\sin r\,\mathbf n)$ and set all other nodes to the identity. On an incident triangle,

```math
R(\lambda)=(1-\lambda)I+\lambda q,\qquad
D(\lambda)=|R|^2=1-2(1-\cos r)\lambda(1-\lambda),
\qquad
|\partial_\lambda (R/|R|)|^2=\frac{\sin^2 r}{D(\lambda)^2}.
```

The barycentric integral has density $2(1-\lambda)$. The integrand is symmetric under $\lambda\mapsto1-\lambda$, which removes this factor after integration. The resulting action is

```math
S_{\rm geo}(r)=\frac{kK}{4\pi}
 \int_0^1\frac{\sin^2 r\,d\lambda}{D(\lambda)^2}
 =\frac{kK}{4\pi}\left[1-\cos r+r\tan\frac r2\right],
\qquad
K=\sum_{f\ni v}A_f|\nabla\lambda_v|^2=4.
```

This elementary reduction is derived from the displayed finite NN field. It uses no CFT correlator or central-charge formula. The independent radial reference measure is $\sin^2 r\,e^{-S_{\rm geo}(r)}\,dr$ on $[0,\pi]$. Every triangle image has rank one in this case, so its WZ density vanishes. The comparison tests $q^0$, $(q^0)^2$ and $r^2$. It checks the numerical action and Haar sampling against a separate integral; adaptive quadrature is not identified with an exact integral by definition.

Before sampling, the protocol fixed four chains, 512 warmup sweeps and 2,048 retained sweeps per chain, at $k=8$. The proposal scale was fixed at 0.7. The comparison gates were a difference within five estimated standard errors, split $\widehat R<1.1$ and effective sample size above 100, using blocks of 32 and 64. A separate 20-update timing pilot used another seed. No proposal tuning used the reference moments.

The pilot took 0.120 seconds of numerical time. The four-chain validation took 56.93 seconds. All 10,240 proposals were numerically resolved; acceptance ranged from 0.7066 to 0.7191. The largest matrix replay error was $4.00\times10^{-16}$. The independent radial-statistics and saved-transition audits are reported separately in the validation directory. Unevaluated phases are absent from the archive.

The independent comparison passed at both block sizes. At block size 64 the results were:

| Observable | Independent radial integral | NN samples | Estimated error |
| --- | ---: | ---: | ---: |
| $q^0$ | 0.7626778811 | 0.7577295071 | 0.0071679114 |
| $(q^0)^2$ | 0.6132451200 | 0.6063953758 | 0.0093969594 |
| $r^2$ | 0.5087052669 | 0.5197879662 | 0.0164242361 |

The largest difference was 0.729 estimated standard errors at block size 64 and 0.779 at block size 32. Split $\widehat R$ ranged from 1.0098 to 1.0108, with effective sample sizes from 555 to 563. Increasing the independent radial integration order from 256 to 512 changed the reference moments by at most $7.77\times10^{-16}$. Every retained numerical action agreed with the independently derived radial action within $1.11\times10^{-14}$. These checks support the finite one-node Haar sampler in the tested regime.

![One-node radial distribution and frozen moment checks](output/direct_wzw_followup/geometric_metropolis_n2_validation_v1/radial_audit_v2/radial_validation.png)

The figure uses $\theta$ for the principal radius denoted $r$ above. The histogram contains all 8,192 retained fields. Error bars in the right panel use blocks of 64. The independent [radial audit](output/direct_wzw_followup/geometric_metropolis_n2_validation_v1/radial_audit_v2/summary.json) imports none of the production sampler, geometry or statistics modules. A second audit replayed all 10,240 proposals and acceptance decisions, tested mixed-roughness faces on another mesh, and independently reconstructed the matrix fields and probes. Its frozen evidence is in the [independent sampler audit](output/direct_wzw_followup/geometric_metropolis_independent_audit_v2/summary.json).

## Small interacting smoke test

A separate $n=4$, $k=8$ run retained 64 fields from each of two chains after 32 warmup sweeps. All 1,728 proposals were numerically valid, and all 128 retained geometric WZ phases converged. Each full-field kinetic evaluation also agreed with the sampler action. Acceptance was 0.6944 and 0.6852. The run took 29.94 seconds, with a largest NN matrix replay error of $7.01\times10^{-16}$.

The phase modulus error was below $2.23\times10^{-16}$. Its sample average was $0.97186-0.09909i$, and some phases were far from unity. The positive-measure average of $\frac12\operatorname{tr}[g(-0.5,0)g(0.5,0)^\dagger]$ was 0.97306. These are descriptive smoke-test values. The chains are too short to establish stationarity, phase overlap or an interacting correlator. No reweighted physics fit is reported. The full data and explicit limitations are in [geometric_metropolis_n4_smoke_v1](output/direct_wzw_followup/geometric_metropolis_n4_smoke_v1).

The separate [bounded smoke audit](output/direct_wzw_followup/geometric_metropolis_n4_smoke_v1/independent_audit_v2/summary.json) reproduced all 1,728 proposal and acceptance paths and all 128 retained NN matrix fields and probes. Eight action differences agreed with independent unsplit matrix quadrature within $5.33\times10^{-15}$. Six retained WZ phases agreed with a separately evaluated matrix potential in a certified chart within $9.78\times10^{-16}$. The remaining phase histories passed their saved two-order convergence checks. This is a numerical audit of the stated smoke, not a stationarity test.

## Running and auditing

Use the project virtual environment.

```powershell
.\.venv\Scripts\python.exe direct_wzw_geometric_metropolis.py --output output/new_timing_run --n 2 --level 8 --samples 20
```

Ordinary runs report progress asynchronously:

```powershell
.\.venv\Scripts\python.exe direct_wzw_geometric_metropolis.py --output output/new_one_node_run --n 2 --level 8 --chains 4 --warmup 512 --samples 2048 --seed 202609121
```

Use a fresh output directory. The protocol is written as UTF-8 bytes and hashed before numerical work. The source files are copied into the run. The archive contains full NN features and coefficients, retained nodes, kinetic actions, matrix-pair observables and every proposed field with its changed node, acceptance decision and action difference. With `--record-phase`, each retained phase must converge and its independent full-field kinetic evaluation must agree with the sampled action. Failed computations preserve a partial archive and an explicit failure record.


```powershell
.\.venv\Scripts\python.exe -m unittest test_direct_wzw_geometric_metropolis -v
```

Eleven tests pass for the current source. They check the one-node action by independent scalar quadrature, group multiplication by explicit matrices, Haar-preserving inverse proposals, full NN replay by an independent matrix exponential, local versus complete action values, arbitrary face grouping, unresolved-proposal handling, protocol hashes, the interior-probe failure gate and finite-input action overflow. The source used by the validation is frozen in [geometric_metropolis_n2_validation_v1](output/direct_wzw_followup/geometric_metropolis_n2_validation_v1).



A final arithmetic audit added explicit finite checks on initial, current and proposed total actions and on the action difference. Finite face terms can overflow when summed at extreme input levels; that must halt the calculation before it can become a Metropolis rejection. All frozen validation and smoke archives remain unchanged. Every saved total and difference in their 11,988 proposals was independently checked and was finite. A new 20-update CPU smoke with the earlier pilot seed reproduced every saved array bitwise. The old validation source is `2c07e7a1f773567fff774be2b145b68f7b250a62d07882227c2e0dd4ca4c1cc0`; the current guarded source is `d74d39b122e02b82d80489f6c7b0e2609014857c39fb359a9ed738d1af8eb681`. See the [compatibility audit](output/direct_wzw_followup/geometric_metropolis_arithmetic_guard_v2/compatibility_audit.json) for exact hashes, tests and per-archive checks.
