# Numerical evidence for the alpha extension

All values concern the fixed finite law. Exact formula coefficients are numerically integrated; sampled uncertainties are separately labelled. Mathematical conventions and full formulas are in [DERIVATIONS.md](DERIVATIONS.md).

## Width-dependent choices

| Model | Width | Selected alpha | Alpha-zero bias | Selected bias | Reduction |
|---|---:|---:|---:|---:|---:|
| A | 1 | 0.572 | 11159.853 | 63.658488 | 175.30817 |
| A | 2 | 0.696 | 1452.2803 | 19.850541 | 73.160738 |
| A | 4 | 0.788 | 221.58345 | 7.4523689 | 29.73329 |
| A | 8 | 0.864 | 61.833252 | 3.1522566 | 19.615552 |
| A | 16 | 0.926 | 28.090528 | 1.4416269 | 19.485297 |
| A | 32 | 0.976 | 13.944631 | 0.69289437 | 20.12519 |
| A | 64 | 1.012 | 6.9827116 | 0.34301333 | 20.356969 |
| A | 128 | 1.032 | 3.4967998 | 0.1720486 | 20.324488 |
| A | 256 | 1.040 | 1.7500531 | 0.086490279 | 20.234102 |
| A | 512 | 1.044 | 0.87547361 | 0.043412723 | 20.166291 |
| A | 1024 | 1.046 | 0.43785265 | 0.021755002 | 20.126528 |
| A | 2048 | 1.046 | 0.21895579 | 0.010890375 | 20.105441 |
| A | 4096 | 1.046 | 0.10948532 | 0.0054485132 | 20.094532 |
| A | 8192 | 1.046 | 0.054744526 | 0.002725101 | 20.08899 |
| A | 16384 | 1.046 | 0.02737273 | 0.0013627631 | 20.086198 |
| A | 32768 | 1.046 | 0.013686482 | 0.00068143494 | 20.084797 |
| A | 65536 | 1.046 | 0.0068432703 | 0.00034073083 | 20.084095 |
| B | 1 | 0.548 | 99931.074 | 493.7205 | 202.40414 |
| B | 2 | 0.678 | 12917.145 | 138.30013 | 93.399368 |
| B | 4 | 0.774 | 1858.5955 | 44.444488 | 41.818359 |
| B | 8 | 0.848 | 424.26072 | 15.860437 | 26.749624 |
| B | 16 | 0.910 | 171.10137 | 6.2086127 | 27.558712 |
| B | 32 | 0.958 | 81.791781 | 2.6327204 | 31.067401 |
| B | 64 | 0.994 | 40.333361 | 1.1962789 | 33.715684 |
| B | 128 | 1.016 | 20.053564 | 0.57163522 | 35.081051 |
| B | 256 | 1.028 | 10.00115 | 0.28064744 | 35.635992 |
| B | 512 | 1.034 | 4.9944633 | 0.13934806 | 35.841641 |
| B | 1024 | 1.038 | 2.4957391 | 0.069483435 | 35.918477 |
| B | 2048 | 1.038 | 1.2475008 | 0.034699492 | 35.951557 |
| B | 4096 | 1.040 | 0.62365873 | 0.017340831 | 35.964755 |
| B | 8192 | 1.040 | 0.31180652 | 0.0086679702 | 35.972265 |
| B | 16384 | 1.040 | 0.15589756 | 0.0043334077 | 35.975741 |
| B | 32768 | 1.040 | 0.077947353 | 0.0021665637 | 35.97741 |
| B | 65536 | 1.040 | 0.03897332 | 0.0010832474 | 35.978228 |

## First accepted power-of-two width

These are grid minima under bias tolerances. Entries beyond width 65536 are analytic evaluations, not new Monte Carlo.

| Model | Tolerance | Alpha-zero width | Selected-alpha width |
|---|---:|---:|---:|
| A | 0.1 | 8192 | 256 |
| A | 0.03 | 16384 | 1024 |
| A | 0.01 | 65536 | 4096 |
| A | 0.003 | 262144 | 8192 |
| A | 0.001 | 524288 | 32768 |
| B | 0.1 | 32768 | 1024 |
| B | 0.03 | 131072 | 4096 |
| B | 0.01 | 262144 | 8192 |
| B | 0.003 | 1048576 | 32768 |
| B | 0.001 | 4194304 | 131072 |

## Sector and worst-component errors at width 8192

Sector RMS uses fixed engineering coordinates within each sector. Sector-optimal alpha is selected on the original 0.05 grid and is distinct from the refined full-bank choice. Worst error is the largest complex-coordinate magnitude.

| Model | Sector | Alpha-zero RMS | Full-bank-selected RMS | Sector best coarse alpha | Sector best RMS |
|---|---|---:|---:|---:|---:|
| A | JJ | 8.3011969e-05 | 0.00044663402 | 0.30 | 5.1743299e-05 |
| A | JJJ | 0.0015880296 | 0.0013353645 | 0.55 | 0.00049642211 |
| A | JJJJ | 0.096275288 | 0.0030876002 | 1.05 | 0.0030712636 |
| A | TT | 0.00019362748 | 0.00043050321 | 0.35 | 6.3844405e-05 |
| A | TJ | 2.1733459e-05 | 0.00018421066 | 0.25 | 4.5572251e-06 |
| A | TJJ | 0.10558699 | 0.0079471618 | 0.90 | 0.0077749817 |
| A | connected JJJJ | 0.11798659 | 0.0035138171 | 1.10 | 0.0032785189 |
| B | JJ | 0.00025592666 | 0.0021157041 | 0.30 | 0.00016134363 |
| B | JJJ | 0.0027142456 | 0.0030575365 | 0.50 | 0.00062125396 |
| B | JJJJ | 0.64568544 | 0.017105501 | 1.05 | 0.017130376 |
| B | TT | 0.0012404826 | 0.0036899761 | 0.35 | 0.00029784658 |
| B | TJ | 0.00019560114 | 0.0016158208 | 0.25 | 4.1015026e-05 |
| B | TJJ | 0.11470516 | 0.0064528121 | 0.95 | 0.005714197 |
| B | connected JJJJ | 0.7918855 | 0.01735295 | 1.05 | 0.016648276 |

| Model | Validation regulator | Alpha-zero worst | Selected worst |
|---|---|---:|---:|
| A | main | 0.38548127 | 0.019483863 |
| A | validation | 1.0453172 | 0.053876145 |
| A | undamped | 8.5525071 | 0.98257209 |
| B | main | 2.5850092 | 0.06495417 |
| B | validation | 7.0097284 | 0.23743715 |
| B | undamped | 57.346495 | 6.5023944 |

## Width, cutoff and cross term at width 8192

The cross term contributes to squared error; RMS columns have not been squared. Slopes differentiate the squared width objective under the finite integrals.

| Model | Alpha | Width RMS | Cutoff RMS | Cross term | Total CFT RMS | Objective slope |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.0 | 0.054744526 | 4.9207155 | 0.18226643 | 4.9395045 | -0.041190317 |
| A | 1.046 | 0.002725101 | 4.9207155 | 0.0074423324 | 4.9214724 | -4.0719167e-08 |
| B | 0.0 | 0.31180652 | 4.1735688 | 0.87088642 | 4.2879816 | -1.2853405 |
| B | 1.04 | 0.0086679702 | 4.1735688 | 0.03605568 | 4.1778951 | 8.6308362e-06 |

## Numerical coefficients at the first original configuration

The coefficients below include the frozen engineering scale. Column zero is the same-regulator Gaussian mean. Patterns use the code indices 0,1,2 for the physical currents $J^1,J^2,J^3$. Every alpha/configuration/regulator is retained in the compressed coefficient arrays; exact rational integral formulas are in the catalogue.

| Model | Alpha | Pattern | Constant | $m^{-1}$ | $m^{-2}$ | $m^{-3}$ |
|---|---:|---|---|---|---|---|
| A | 0 | (0, 0) | 0.88400938-1.1734222e-16i | -1.2428911+0.019001461i | 0+0i | 0+0i |
| A | 0 | (1, 1) | 0.88400938-1.1734222e-16i | -1.2428911+0.019001461i | 0+0i | 0+0i |
| A | 0 | (2, 2) | 0.95844284-3.6305823e-16i | -0.2540184-0.035407684i | 0+0i | 0+0i |
| A | 0 | (0, 1) | 0+0i | -0.0059042955-0.0034400352i | 0+0i | 0+0i |
| A | 0 | (0, 2) | 0+0i | 0+0i | 0+0i | 0+0i |
| A | 0 | (0, 1, 2) | 0.017289048-0.75071934i | -16.837812+25.697272i | 124.62496-155.27748i | 0-0i |
| A | 0 | (1, 0, 2) | -0.017289048+0.75071934i | 16.837812-25.697272i | -124.62496+155.27748i | 0-0i |
| A | 0 | (0, 0, 2, 2) | 0.75953931-0.064734749i | 23.144977+32.250083i | -57.935481-20.278802i | -3655.7249-308.35441i |
| A | 0 | (0, 1, 0, 2) | 0+0i | 0+0i | 0+0i | 0+0i |
| A | 0 | (2, 2, 2, 2) | 0.88726756-0.18093613i | 191.85465+536.10278i | -396.58294+451.75865i | 829.79868+5104.7008i |
| A | 0 | ('T', 'T') | 0.28471975-3.2737052e-16i | 0.85281643-0.040794311i | 0+0i | 0+0i |
| A | 0 | ('T', 2) | 0.076038374+3.4552165e-17i | -0.31347489-0.010845348i | 0+0i | 0+0i |
| A | 0 | ('T', 0, 0) | 0.59058736-0.0052393772i | 44.791236-194.9126i | -24.314459+371.24192i | 0+0i |
| A | 0 | ('connected', 0, 0, 2, 2) | 0.032017707-0.064734749i | 24.411517+33.618951i | -58.307828-22.220139i | -3655.7249-308.35441i |
| A | 0 | ('connected', 2, 2, 2, 2) | 0.02159288-0.024358411i | 192.33285+537.78482i | -396.59742+451.35241i | 829.79868+5104.7008i |
| A | 1.05 | (0, 0) | 0.88400938-1.1734222e-16i | -2.3048403+1.1481835i | 0+0i | 0+0i |
| A | 1.05 | (1, 1) | 0.88400938-1.1734222e-16i | -2.3048403+1.1481835i | 0+0i | 0+0i |
| A | 1.05 | (2, 2) | 0.95844284-3.6305823e-16i | 0.78634746-2.2851329i | 0+0i | 0+0i |
| A | 1.05 | (0, 1) | 0+0i | -0.094045329+0.11720091i | 0+0i | 0+0i |
| A | 1.05 | (0, 2) | 0+0i | 0+0i | 0+0i | 0+0i |
| A | 1.05 | (0, 1, 2) | 0.017289048-0.75071934i | -4.6043038+12.490353i | 27.24813-39.318477i | 0-0i |
| A | 1.05 | (1, 0, 2) | -0.017289048+0.75071934i | 4.6043038-12.490353i | -27.24813+39.318477i | 0-0i |
| A | 1.05 | (0, 0, 2, 2) | 0.75953931-0.064734749i | -6.2443983+3.6481153i | 35.421917+71.567744i | -275.81777+2893.0005i |
| A | 1.05 | (0, 1, 0, 2) | 0+0i | 0+0i | 0+0i | 0+0i |
| A | 1.05 | (2, 2, 2, 2) | 0.88726756-0.18093613i | 20.413285-5.0285485i | 45.310962-160.6803i | 296.51615-5681.7446i |
| A | 1.05 | ('T', 'T') | 0.28471975-3.2737052e-16i | 1.0557917-0.090317972i | 0+0i | 0+0i |
| A | 1.05 | ('T', 2) | 0.076038374+3.4552165e-17i | -0.39965988-0.3445459i | 0+0i | 0+0i |
| A | 1.05 | ('T', 0, 0) | 0.59058736-0.0052393772i | 9.2983494-38.028189i | -10.831459+59.842283i | 0+0i |
| A | 1.05 | ('connected', 0, 0, 2, 2) | 0.032017707-0.064734749i | -3.4738525+3.6880396i | 31.864765+70.134777i | -275.81777+2893.0005i |
| A | 1.05 | ('connected', 2, 2, 2, 2) | 0.02159288-0.024358411i | 21.545158-1.6092454i | 49.928831-161.74246i | 296.51615-5681.7446i |
| B | 0 | (0, 0) | 0.99565956-4.8591623e-16i | -3.7286734+0.057004383i | 0+0i | 0+0i |
| B | 0 | (1, 1) | 0.99565956-4.8591623e-16i | -3.7286734+0.057004383i | 0+0i | 0+0i |
| B | 0 | (2, 2) | 1.5539105-2.3398885e-15i | -2.2861656-0.31866916i | 0+0i | 0+0i |
| B | 0 | (0, 1) | 0+0i | -0.017712886-0.010320106i | 0+0i | 0+0i |
| B | 0 | (0, 2) | 0+0i | 0+0i | 0+0i | 0+0i |
| B | 0 | (0, 1, 2) | -0.018834541-1.1658955i | -26.44925+50.944209i | 373.87489-465.83244i | 0-0i |
| B | 0 | (1, 0, 2) | 0.018834541+1.1658955i | 26.44925-50.944209i | -373.87489+465.83244i | 0-0i |
| B | 0 | (0, 0, 2, 2) | 1.4883264-0.14170707i | 35.971071+46.857124i | -347.39852-44.949026i | -10967.175-925.06324i |
| B | 0 | (0, 1, 0, 2) | 0+0i | 0+0i | 0+0i | 0+0i |
| B | 0 | (2, 2, 2, 2) | 2.5564606-0.53307567i | 1226.1048+3579.9378i | -3568.2043+4095.0766i | 7468.1881+45942.307i |
| B | 0 | ('T', 'T') | -0.061287008-4.1959219e-15i | 5.61308-0.40795021i | -340.09211-0.49795356i | 191.04786-6.6867121i |
| B | 0 | ('T', 2) | 0.68434536+4.6873217e-16i | -2.821274-0.097608131i | 0+0i | 0+0i |
| B | 0 | ('T', 0, 0) | -0.041427693-0.059972831i | 85.440057-167.34856i | -1.4285575+510.46342i | 0+0i |
| B | 0 | ('connected', 0, 0, 2, 2) | 0.072299486-0.14170707i | 43.743963+60.810373i | -357.4519-97.365132i | -10967.175-925.06324i |
| B | 0 | ('connected', 2, 2, 2, 2) | 0.19433592-0.2192257i | 1233.2755+3604.3542i | -3569.3767+4062.1717i | 7468.1881+45942.307i |
| B | 1.05 | (0, 0) | 0.99565956-4.8591623e-16i | -6.914521+3.4445506i | 0+0i | 0+0i |
| B | 1.05 | (1, 1) | 0.99565956-4.8591623e-16i | -6.914521+3.4445506i | 0+0i | 0+0i |
| B | 1.05 | (2, 2) | 1.5539105-2.3398885e-15i | 7.0771271-20.566196i | 0+0i | 0+0i |
| B | 1.05 | (0, 1) | 0+0i | -0.28213599+0.35160272i | 0+0i | 0+0i |
| B | 1.05 | (0, 2) | 0+0i | 0+0i | 0+0i | 0+0i |
| B | 1.05 | (0, 1, 2) | -0.018834541-1.1658955i | -3.6915212+19.008231i | 81.74439-117.95543i | 0-0i |
| B | 1.05 | (1, 0, 2) | 0.018834541+1.1658955i | 3.6915212-19.008231i | -81.74439+117.95543i | 0-0i |
| B | 1.05 | (0, 0, 2, 2) | 1.4883264-0.14170707i | -21.65763+3.1270192i | 182.33715+284.49494i | -827.45332+8679.0014i |
| B | 1.05 | (0, 1, 0, 2) | 0+0i | 0+0i | 0+0i | 0+0i |
| B | 1.05 | (2, 2, 2, 2) | 2.5564606-0.53307567i | 144.99969-72.354063i | 75.312099-1369.6478i | 2668.6454-51135.702i |
| B | 1.05 | ('T', 'T') | -0.061287008-4.1959219e-15i | 7.0841685+0.51738957i | -35.291549-98.930473i | 2216.5218-10735.175i |
| B | 1.05 | ('T', 2) | 0.68434536+4.6873217e-16i | -3.5969389-3.1009131i | 0+0i | 0+0i |
| B | 1.05 | ('T', 0, 0) | -0.041427693-0.059972831i | 6.6252064-14.986411i | 80.953551-41.724621i | 0+0i |
| B | 1.05 | ('connected', 0, 0, 2, 2) | 0.072299486-0.14170707i | -2.9672699+8.2113655i | 86.294033+245.80482i | -827.45332+8679.0014i |
| B | 1.05 | ('connected', 2, 2, 2, 2) | 0.19433592-0.2192257i | 160.38023-21.510618i | 449.35948-1455.6821i | 2668.6454-51135.702i |

## Fresh conditional finite-network draws

The standard errors labelled exact are from the independent Hermitian variance formula, divided by the actual number of networks. Empirical variance ratios far below one reveal missed tails. Z values are descriptive exact-variance standardizations, not assertions of Gaussian coverage.

| Model | Width | Alpha | Networks | Mean real | Exact mean real | Empirical real SE | Exact real SE | Empirical/exact real variance | Real z | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A | 2048 | -0.5 | 6464 | 0.95695511 | 0.95584361 | 0.004668618 | 0.0047618183 | 0.96123827 | 0.23341919 | finite mean / variance comparison |
| A | 2048 | 0 | 2048 | 0.95982659 | 0.9583188 | 0.001316783 | 0.0013317157 | 0.97769947 | 1.1322164 | finite mean / variance comparison |
| A | 2048 | 0.5 | 2048 | 0.95937099 | 0.95846251 | 0.00069479018 | 0.00067670656 | 1.0541601 | 1.3424908 | finite mean / variance comparison |
| A | 2048 | 1.05 | 2048 | 0.95818479 | 0.9588268 | 0.001261508 | 0.0012627684 | 0.9980047 | -0.50841395 | finite mean / variance comparison |
| A | 2048 | 2 | 16384 | 1.6760573 | 3.2919053 | 0.10658167 | 2.7947538 | 0.00145438 | -0.57817185 | unresolved tail |
| A | 8192 | -0.5 | 2048 | 0.95498178 | 0.95779303 | 0.0037027695 | 0.0038600422 | 0.92017251 | -0.72829504 | finite mean / variance comparison |
| A | 8192 | 0 | 2048 | 0.95815744 | 0.95841183 | 0.00069020398 | 0.00066564901 | 1.0751383 | -0.38216411 | finite mean / variance comparison |
| A | 8192 | 0.5 | 2048 | 0.95798952 | 0.95844776 | 0.00033998507 | 0.00033836072 | 1.0096243 | -1.3542769 | finite mean / variance comparison |
| A | 8192 | 1.05 | 2048 | 0.95858858 | 0.95853883 | 0.0006372885 | 0.00063156034 | 1.018222 | 0.078784993 | finite mean / variance comparison |
| A | 8192 | 2 | 16384 | 1.479402 | 1.5418085 | 0.21147195 | 0.34812945 | 0.36899799 | -0.17926236 | unresolved tail |
| B | 2048 | -0.5 | 16384 | 1.5268436 | 1.5305174 | 0.0089173257 | 0.0089729403 | 0.98764234 | -0.40943629 | pilot cap; measured uncertainty retained |
| B | 2048 | 0 | 2048 | 1.5523672 | 1.5527942 | 0.0040123928 | 0.0039951471 | 1.0086519 | -0.1068742 | finite mean / variance comparison |
| B | 2048 | 0.5 | 2048 | 1.5516397 | 1.5540875 | 0.002041949 | 0.0020301197 | 1.0116878 | -1.205747 | finite mean / variance comparison |
| B | 2048 | 1.05 | 2048 | 1.5540053 | 1.5573661 | 0.0037187837 | 0.0037883052 | 0.96363358 | -0.88715976 | finite mean / variance comparison |
| B | 2048 | 2 | 2048 | 26.262864 | 22.555073 | 10.072839 | 23.714273 | 0.18041977 | 0.15635274 | unresolved tail |
| B | 8192 | -0.5 | 11872 | 1.546484 | 1.5480622 | 0.0048287385 | 0.0048096817 | 1.00794 | -0.32813389 | finite mean / variance comparison |
| B | 8192 | 0 | 2048 | 1.5524293 | 1.5536314 | 0.0020184238 | 0.001996947 | 1.0216252 | -0.60195105 | finite mean / variance comparison |
| B | 8192 | 0.5 | 2048 | 1.555272 | 1.5539547 | 0.0010010374 | 0.0010150822 | 0.97251922 | 1.2977026 | finite mean / variance comparison |
| B | 8192 | 1.05 | 2048 | 1.555794 | 1.5547744 | 0.0018669726 | 0.001894681 | 0.97096525 | 0.53814836 | finite mean / variance comparison |
| B | 8192 | 2 | 16384 | 6.3061121 | 6.8042011 | 0.65696933 | 1.0443884 | 0.39570009 | -0.47691925 | unresolved tail |

## Raw full-bank uncertainty

These are raw network draws with all fields and full stress polynomials. The displayed metric SE is the square root of the empirical trace variance divided by sample count. It is descriptive when the tails are poorly sampled. No cell reached the requested full-bank uncertainty gate.

| Model | Width | Alpha | Networks | Empirical full-bank metric SE | Seconds | Pilot requested networks |
|---|---:|---:|---:|---:|---:|---:|
| A | 1 | -0.5 | 4096 | 3.0758181e+11 | 0.4684 | 57331773742183292928 |
| A | 1 | 0 | 4096 | 37868685 | 0.7991865 | 86992094804258752 |
| A | 1 | 1.05 | 4096 | 4365844.2 | 0.9893642 | 211088096765088 |
| A | 1 | 2 | 4096 | 4.1549556e+13 | 1.1266044 | 820249038166554181632 |
| A | 2 | -0.5 | 4096 | 3.1656364e+11 | 0.9881798 | 208276023443659835792424960 |
| A | 2 | 0 | 4096 | 70195492 | 1.1216267 | 5672888962496 |
| A | 2 | 1.05 | 4096 | 26484587 | 1.2954016 | 3981103977568 |
| A | 2 | 2 | 4096 | 7.4890756e+13 | 1.2645031 | 30308940384 |
| A | 256 | -0.5 | 4096 | 9894053.3 | 6.4935649 | 83154112688288 |
| A | 256 | 0 | 4096 | 440.44384 | 7.2580592 | 544313472 |
| A | 256 | 1.05 | 4096 | 350.36214 | 8.9902672 | 334635872 |
| A | 256 | 2 | 4096 | 3.0231428e+12 | 8.744591 | 89118253471808 |
| B | 1 | -0.5 | 4096 | 2.9399053e+16 | 10.655818 | 31751385152672041424388096 |
| B | 1 | 0 | 4096 | 1.6835596e+11 | 10.841219 | 2931239964166589513728 |
| B | 1 | 1.05 | 4096 | 3.605186e+11 | 12.360902 | 461587544637109975384064 |
| B | 1 | 2 | 4096 | 1.680039e+16 | 10.537379 | 1902789622485770759833212944384 |
| B | 2 | -0.5 | 4096 | 1.1122618e+14 | 11.914307 | 7744035178277005142553633226752 |
| B | 2 | 0 | 4096 | 4.1605573e+10 | 11.058087 | 101460618769160634368 |
| B | 2 | 1.05 | 4096 | 1.100141e+11 | 14.315059 | 4805893940369996906496 |
| B | 2 | 2 | 4096 | 9.032787e+15 | 12.638163 | 1660731867113249892703666176 |
| B | 256 | -0.5 | 4096 | 6.0348617e+08 | 66.89348 | 3802987458479288320 |
| B | 256 | 0 | 4096 | 5976336.2 | 82.65466 | 25314315300788096 |
| B | 256 | 1.05 | 4096 | 4167414.2 | 114.48581 | 89336906139230144 |
| B | 256 | 2 | 4096 | 1.7217443e+12 | 114.27563 | 30179051802220501663744 |

## Matched physical bias and uncertainty: actual new costs

Accepted limits: RMS finite-law bias at most 0.003 and exact RMS uncertainty at most 0.0015. Actual observed mean error is reported too, and need not equal its expectation. CPU and wall seconds include production generation and conditional integration; pilot selection cost is separate. One fixed cutoff is evaluated.

| Model | Alpha | Width | Networks | Exact RMS bias | Exact RMS uncertainty | Observed RMS error | CPU seconds | Wall seconds | Empirical/exact complex variance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 0 | 512 | 3264 | 0.00035420839 | 0.0014937603 | 0.0010913462 | 1.078125 | 2.5932797 | 1.0390599 |
| A | 0.48 | 256 | 1664 | 0.00032395054 | 0.0014995675 | 0.00048036812 | 0.46875 | 0.8240055 | 0.99762182 |
| A | 1.04 | 1024 | 1408 | 0.001557693 | 0.0014960634 | 0.0028053126 | 1.453125 | 3.0940978 | 0.98913007 |
| B | 0 | 1024 | 14560 | 0.0015939378 | 0.0014990012 | 0.0012950241 | 58.78125 | 120.03357 | 0.99480203 |
| B | 0.48 | 256 | 14976 | 0.0029155548 | 0.0014995675 | 0.0033657278 | 26.90625 | 57.158019 | 1.0127022 |
| B | 1.04 | 8192 | 1600 | 0.0017524047 | 0.0014891105 | 0.0027727566 | 111.375 | 230.95962 | 1.0159643 |

| Model | Alpha | Width-selection pilot CPU seconds | Production plus those pilots |
|---|---:|---:|---:|
| A | 0 | 2.078125 | 3.15625 |
| A | 0.48 | 2.5625 | 3.03125 |
| A | 1.04 | 2.515625 | 3.96875 |
| B | 0 | 10.828125 | 69.609375 |
| B | 0.48 | 14.859375 | 41.765625 |
| B | 1.04 | 14.125 | 125.5 |

Including the recorded width-selection pilots, the alpha-zero / alpha-0.48 CPU ratio for A is 1.041. Offline coefficient and alpha-search costs remain outside this execution-cost comparison.

Within A, alpha 0.48 used 2.300 times less measured production CPU time than alpha zero at these tolerance gates. This is an estimator/implementation-specific observation.

Including the recorded width-selection pilots, the alpha-zero / alpha-0.48 CPU ratio for B is 1.667. Offline coefficient and alpha-search costs remain outside this execution-cost comparison.

Within B, alpha 0.48 used 2.185 times less measured production CPU time than alpha zero at these tolerance gates. This is an estimator/implementation-specific observation.

## Nonzero-alpha endpoint bounds

These bound radial pieces with the finite normalizer held fixed, not a claim that the annulus can be replaced by infinity. The full endpoint change also changes the normalizer. See the derivation for $r,n$ and the infrared exponent.

| Alpha | Half block size $r$ | Angular order $n$ | Absolute finite radial bound | Absolute missing UV bound | Small-momentum exponent |
|---|---:|---:|---:|---:|---:|
| -2 | 2 | 2 | 3.6349724e+10 | 1.3849967e+10 | 8 |
| -2 | 2 | 4 | 1.0098208e+13 | 1.3328315e+13 | 12 |
| -2 | 3 | 3 | 2.1589536e+22 | 1.6892314e+23 | 14 |
| -2 | 4 | 4 | 2.7130721e+34 | 8.5887865e+36 | 20 |
| 0 | 2 | 2 | 45.740859 | 0.281762 | 4 |
| 0 | 2 | 4 | 2847.6351 | 220.66317 | 8 |
| 0 | 3 | 3 | 1238.5756 | 32.375588 | 6 |
| 0 | 4 | 4 | 48859.275 | 3786.1039 | 8 |
| 1.04 | 2 | 2 | 58.007177 | 0.00089223603 | 1.92 |
| 1.04 | 2 | 4 | 122.43268 | 0.65704292 | 5.92 |
| 1.04 | 3 | 3 | 7700.8341 | 0.00032381097 | 1.84 |
| 1.04 | 4 | 4 | 2260995.9 | 0.00011873338 | 1.76 |
| 2 | 2 | 2 | 375226.79 | 8.96335e-05 | 0 |
| 2 | 2 | 4 | 2847.6351 | 0.063376454 | 4 |
| 2 | 3 | 3 | 3.8463227e+12 | 3.4671284e-06 | -2 |
| 2 | 4 | 4 | 6.1267817e+19 | 1.4059157e-07 | -4 |

## Controlled regulator path

The finite normalizer is retained. The endpoint error column bounds the omitted UV contribution; it does not bound all floating error. Independent 65-digit full-bank checks are in the precision record. Widths here are analytic coefficient evaluations, not sampled networks.

| Model | Alpha | Path parameter | Width | Width RMS | Absolute RMS UV bound |
|---|---:|---:|---:|---:|---:|
| A | 0 | 0.05 | 338359 | 0.57663435 | 0.00030830275 |
| A | 0 | 0.025 | 6438060 | 0.062106827 | 4.9638739e-12 |
| A | 0 | 0.0125 | 122498973 | 0.0048320186 | 1.6434711e-28 |
| A | 0 | 0.00625 | 2330826389 | 0.00032595574 | 2.2894404e-62 |
| A | 0 | 0.003125 | 44349365198 | 2.0494121e-05 | 5.6895956e-131 |
| A | 1.04 | 0.05 | 338359 | 0.071811185 | 2.1575677e-07 |
| A | 1.04 | 0.025 | 6438060 | 0.029405727 | 7.3231173e-16 |
| A | 1.04 | 0.0125 | 122498973 | 0.0088046354 | 5.2404582e-33 |
| A | 1.04 | 0.00625 | 2330826389 | 0.0022641451 | 1.6107378e-67 |
| A | 1.04 | 0.003125 | 44349365198 | 0.00054075032 | 8.9891685e-137 |
| B | 0 | 0.05 | 338359 | 0.65447728 | 0.001825368 |
| B | 0 | 0.025 | 6438060 | 0.069048858 | 2.9390601e-11 |
| B | 0 | 0.0125 | 122498973 | 0.0053239606 | 9.7316439e-28 |
| B | 0 | 0.00625 | 2330826389 | 0.00035759156 | 1.3557075e-61 |
| B | 0 | 0.003125 | 44349365198 | 2.2435356e-05 | 3.369159e-130 |
| B | 1.04 | 0.05 | 338359 | 0.1025752 | 3.7279125e-06 |
| B | 1.04 | 0.025 | 6438060 | 0.034567109 | 1.3143462e-14 |
| B | 1.04 | 0.0125 | 122498973 | 0.0097314417 | 9.6913217e-32 |
| B | 1.04 | 0.00625 | 2330826389 | 0.0024462217 | 3.0564069e-66 |
| B | 1.04 | 0.003125 | 44349365198 | 0.00057865644 | 1.7453343e-135 |

## Rare-radius contribution to real uncertainty

This table isolates momentum below 0.06. The reported fraction is the linear Hoeffding contribution divided by the total exact real variance, with the second-order noise contribution excluded.

| Alpha | Width | Probability per feature | Fraction of exact variance | Expected A hits at 16384 draws | Expected B hits | Exact networks for A real SE 0.005 | Exact networks for B |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2048 | 0.16517967 | 0.023270213 | 5542509.9 | 49882589 | 146 | 1308 |
| 0 | 8192 | 0.16517967 | 0.02328906 | 22170039 | 1.9953036e+08 | 37 | 327 |
| 1.04 | 2048 | 8.2622281e-05 | 0.0014285488 | 2772.3437 | 24951.093 | 127 | 1135 |
| 1.04 | 8192 | 8.2622281e-05 | 0.0015158507 | 11089.375 | 99804.374 | 32 | 284 |
| 2 | 2048 | 4.3531353e-09 | 0.94256188 | 0.14606698 | 1.3146028 | 5.118787e+09 | 4.6069083e+10 |
| 2 | 8192 | 4.3531353e-09 | 0.9437136 | 0.58426792 | 5.2584113 | 79425777 | 7.1483199e+08 |

## Progress Relay and numerical completion

A false final flush flag does not undo saved numerical results. Absence of a final flag in an interrupted historical run does not certify its shutdown. Viewer display is not asserted.

| Evidence directory | Connected | Final flush confirmed | Numerical status |
|---|---|---|---|
| maps_v1 | True | True | completed; interpretation as stated in report |
| maps_order28 | True | True | completed; interpretation as stated in report |
| refined_v1 | True | True | completed; interpretation as stated in report |
| refined_grid | True | True | completed; interpretation as stated in report |
| symbolic_v1 | True | True | completed; interpretation as stated in report |
| exact_readout | True | False | completed; interpretation as stated in report |
| maps_symbolic | True | False | completed; interpretation as stated in report |
| controls_v1 | True | True | completed; interpretation as stated in report |
| secondary_v1 | True | True | completed; interpretation as stated in report |
| cancellation_v2 | True | True | completed; interpretation as stated in report |
| learning_v1 | True | True | completed; interpretation as stated in report |
| matched_cost_v2 | True | False | completed; interpretation as stated in report |
| sampling_v2 | True | True | completed; interpretation as stated in report |
| final_checks | True | True | completed; interpretation as stated in report |
| limits_tails | True | True | completed; interpretation as stated in report |
| controlled_path | True | True | completed; interpretation as stated in report |
| path_precision | True | True | completed; interpretation as stated in report |
| positive_sector | True | True | completed; interpretation as stated in report |
| analysis_final | True | True | completed; interpretation as stated in report |

The initial script smoke failed because the local progress wrapper has no `tqdm` method; it was repaired to use its documented task interface and rerun successfully. Historical `sampling_v1` and `matched_cost_v1` are preserved interrupted runs. The latter had an unresolved short CPU-timer pilot and is not used for accepted cost claims.
