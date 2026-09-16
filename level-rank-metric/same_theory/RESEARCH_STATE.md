# Same observable WZW comparison — work in progress

Date: 2026-09-16. CPU only; no accelerator queried or initialized.

The active request is the user's attached “Refocus: equivalent WZW representations, physical distance, and learning cost”. It replaces bare SU(2)/SU(3) comparison by direct SU(2)_3 (A), actual parent Wakimoto SU(6)_1 with SU(3)_2 denominator (B), and independent existing CAR reference (C).

Implemented: full recursive de Boer–Feher Wakimoto matrix, exact elementary normal ordering/OPE, explicit parent denominator and coset stress, literal cross-Wick diagram compiler, fixed complex/real physical probes, covariance-law derivatives, incorrect-current controls, affine current-word Gram forms derived only after actual OPE closure, finite-width original Fourier Cartan estimator, independent-feature U-statistic and quadrature controls, actual ensemble calibration and coordinate controls.

Executed evidence so far:

- `results/construction_pilot`: A/B current OPEs agree; cross-factor OPE zero; coset central charge 1.8; stress-current checks pass.
- `results/probe_pilot`: exact cross-Wick diagrams independently agree with OPE evaluation.
- `results/distance_pilot`: incorrect derivative, boson coefficient, ghost covariance, allowed composite, and background changes detected; covariance-matched reversed currents have zero two-point distance and nonzero three-point distance. Grade 4: dimension 51, quotient rank 42, null overlaps below 5e-14; A/B Gram entries agree within 1.5e-13.
- `results/response_smoke`: unguarded parent preconditioning overshoots, and the original one-dimensional start-matching choice fails at nonzero regulator. Retained failure.
- `results/response_repair`: loss-based acceptance reaches a numerical/constrained stall and the first implementation raises an exception; partial output retained.
- `results/response_repair2`: matched starts and bounded acceptance complete; extra parent directions do not automatically improve held-out calibration. Further trust-region repair is being executed.
- `results/fourier_smoke`: actual finite-width conditional Gaussian integration and the angular U-statistic run successfully.
- `results/car_reference`: existing deterministic fermion-loop implementation agrees with A/B at 2.4e-15; cutoff 64 discrepancy 3.9e-12 on its declared radial current bank. No earlier higher-current sampling campaign was rerun.
- 11 new scientific tests and 10 existing offline Progress Relay tests passed. All completed live new-script smoke runs so far connected and flushed; viewer display has not been confirmed.

The latest collaborator sewing report is read. New affine module/Gram/Ward/L0 code was not present in local files or the fetched integration branch, whose latest commit was b97ae7a. An asynchronous request for its location is pending. The report itself leaves frozen sewing-pairing/monodromy checks pending. This does not block current-sector work.

Next: finish independent-seed main runs, uncertainty and cost summaries, local-dynamics and scientific checks, figures, comprehensive report and collaborator summary. Preserve all prior data and unrelated work. Commit/publish only this task's scoped results, respecting the user's earlier main-branch publication authorization.
