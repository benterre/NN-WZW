# Numerical evidence

## fine

| Model | Arm | Fresh relative error | Excluded component RMS | Maximum TJJ Ward residual |
| --- | --- | --- | --- | --- |
| A | canonical_untrained | 0.000193731 | 0.000145709 | 0.0533171 |
| A | perturbed_initial | 0.0320093 | 0.0204882 | 0.318615 |
| A | raw_trained | 6.93231e-05 | 3.98226e-05 | 0.0520507 |
| A | untrained_extrapolated | 5.97201e-09 | 2.13926e-09 | 0.000268985 |
| A | trained_through_extrapolation | 4.25676e-09 | 4.69546e-09 | 0.000268855 |
| B | canonical_untrained | 0.000394481 | 0.000154056 | 0.421652 |
| B | perturbed_initial | 0.188175 | 0.111675 | 2.85962 |
| B | raw_trained | 0.000104871 | 5.45195e-05 | 0.406884 |
| B | untrained_extrapolated | 6.43243e-08 | 5.11446e-08 | 0.00240839 |
| B | trained_through_extrapolation | 2.55179e-08 | 1.65555e-08 | 0.00240567 |

## endpoints

| Upper endpoint | Momentum damping | K1 | K2 | K4 | A Gaussian Cartan | B Gaussian Cartan |
| --- | --- | --- | --- | --- | --- | --- |
| 80 | 0.1 | 0.95013735 | 0.923986639 | 2.18027424 | 1.40720561 | 1.57701086 |
| 1000 | 0.1 | 0.950123531 | 0.925248834 | 0.891168411 | 1.41038736 | 1.59050024 |
| 80 | 0.000125 | 1.043078 | -2.55869962 | 3615.24832 | -7.48476078 | -36.6584515 |
| 1600000 | 0.000125 | 0.999937578 | 0.999906367 | 0.999863452 | 1.49989076 | 1.50014042 |
| 1000 | 0.075 | 0.962572026 | 0.943885756 | 0.918243087 | 1.43316948 | 1.57189629 |
| 1000 | 0.0375 | 0.981275674 | 0.971918296 | 0.959057085 | 1.46689379 | 1.53902458 |

## production

| Model | Width | Independent ensembles | Estimate, real | Real SE | Cutoff bias, real | Width bias, real | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 2048 | 8192 | 1.491892793 | 0.013122 | +0.0006181 | -0.0002819 | 20.428 |
| B | 2048 | 16384 | 1.486364853 | 0.028038 | +0.0061529 | -0.0025370 | 363.299 |
| A | 8192 | 8192 | 1.500626110 | 0.006392 | +0.0006181 | -0.0000705 | 85.646 |

## manuscript

| Pools | Width | Readout | Mean, real | Real SE | Mean, imaginary | Imaginary SE |
| --- | --- | --- | --- | --- | --- | --- |
| shared | 2048 | canonical | 1.38610681 | 0.0498695 | 0.0002303439 | 2.18e-05 |
| shared | 2048 | literal_raw | 0.07773383 | 0.00145229 | -3.0905134e-06 | 2.93e-07 |
| shared | 8192 | canonical | 1.38104251 | 0.0250892 | 6.1059733e-05 | 2.74e-06 |
| shared | 8192 | literal_raw | 0.07759303 | 0.000730635 | -8.1923558e-07 | 3.67e-08 |
| independent | 2048 | canonical | 1.32301515 | 0.0497955 | 0.00023284234 | 2.19e-05 |
| independent | 2048 | literal_raw | 0.07599463 | 0.00144186 | -3.1240348e-06 | 2.93e-07 |
| independent | 8192 | canonical | 1.36715798 | 0.0249403 | 6.7111603e-05 | 2.73e-06 |
| independent | 8192 | literal_raw | 0.07722187 | 0.000720941 | -9.0043325e-07 | 3.66e-08 |

## matched

| Model | Width | Draws | Seconds | Real SE | Error plus margin | Pass |
| --- | --- | --- | --- | --- | --- | --- |
| A | 2048 | 2048 | 4.4547 | 0.026129 | 0.051593 | True |
| B | 2048 | 16384 | 363.2995 | 0.028038 | 0.068594 | True |

## all_arms

| Setting | Model | Arm | Fresh relative error | Maximum TJJ Ward residual |
| --- | --- | --- | --- | --- |
| report | A | canonical_untrained | 0.16934 | 0.998806 |
| report | A | perturbed_initial | 0.154734 | 0.998826 |
| report | A | raw_trained | 0.0902636 | 0.998608 |
| report | A | untrained_extrapolated | 6.10983 | 1.45263 |
| report | A | trained_through_extrapolation | 4.82583 | 11.6106 |
| report | B | canonical_untrained | 1.24864 | 2.05758 |
| report | B | perturbed_initial | 1.18609 | 1.92405 |
| report | B | raw_trained | 0.748619 | 1.2156 |
| report | B | untrained_extrapolated | 120.474 | 5.14071 |
| report | B | trained_through_extrapolation | 93.4954 | 23.1326 |
| manuscript | A | canonical_untrained | 0.151929 | 0.998944 |
| manuscript | A | perturbed_initial | 0.135603 | 0.998966 |
| manuscript | A | raw_trained | 0.0610974 | 0.998803 |
| manuscript | A | untrained_extrapolated | 0.00351372 | 1.03152 |
| manuscript | A | trained_through_extrapolation | 0.00325142 | 1.02763 |
| manuscript | B | canonical_untrained | 0.246751 | 1.99649 |
| manuscript | B | perturbed_initial | 0.116601 | 1.86686 |
| manuscript | B | raw_trained | 0.065924 | 1.50107 |
| manuscript | B | untrained_extrapolated | 0.0375516 | 3.86115 |
| manuscript | B | trained_through_extrapolation | 0.011919 | 3.09589 |
| incorrect_small_UV | A | canonical_untrained | 160.363 | 2.29055 |
| incorrect_small_UV | A | perturbed_initial | 162.356 | 2.26811 |
| incorrect_small_UV | A | raw_trained | 114.846 | 1.68391 |
| incorrect_small_UV | A | untrained_extrapolated | 161.944 | 2.29488 |
| incorrect_small_UV | A | trained_through_extrapolation | 115.978 | 1.68766 |
| incorrect_small_UV | B | canonical_untrained | 3157.01 | 3.64684 |
| incorrect_small_UV | B | perturbed_initial | 3117.08 | 3.65536 |
| incorrect_small_UV | B | raw_trained | 2504.72 | 8.8141 |
| incorrect_small_UV | B | untrained_extrapolated | 3188.33 | 3.65516 |
| incorrect_small_UV | B | trained_through_extrapolation | 2529.6 | 8.81128 |
| controlled_fine | A | canonical_untrained | 0.000193731 | 0.0533171 |
| controlled_fine | A | perturbed_initial | 0.0320093 | 0.318615 |
| controlled_fine | A | raw_trained | 6.93231e-05 | 0.0520507 |
| controlled_fine | A | untrained_extrapolated | 5.97201e-09 | 0.000268985 |
| controlled_fine | A | trained_through_extrapolation | 4.25676e-09 | 0.000268855 |
| controlled_fine | B | canonical_untrained | 0.000394481 | 0.421652 |
| controlled_fine | B | perturbed_initial | 0.188175 | 2.85962 |
| controlled_fine | B | raw_trained | 0.000104871 | 0.406884 |
| controlled_fine | B | untrained_extrapolated | 6.43243e-08 | 0.00240839 |
| controlled_fine | B | trained_through_extrapolation | 2.55179e-08 | 0.00240567 |
