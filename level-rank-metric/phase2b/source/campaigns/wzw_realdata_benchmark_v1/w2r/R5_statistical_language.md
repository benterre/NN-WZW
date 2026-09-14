# R5 — statistical-language audit

## What the 210 units are

The 210 `configuration_id` values in Benchmark X / Fig. 6, and the 28 in
Benchmark F, are **tunings of one physical charge-Kondo device**: one metallic
island contacted through the same three QPCs, with `tau_13` and `tau_2` swept by
gate voltages. They are *not* 210 independently fabricated devices, and not
independent samples from any population of devices.

## Consequence for every confidence interval we report

Every bootstrap CI in W1A, W1B, W2 and W2R resamples configurations. Those
intervals therefore quantify **tuning-grid robustness** — how much a conclusion
depends on which settings of this one device happened to be measured — and
nothing more.

They must not be read as, and we make no claim of:

* device-to-device generalisation;
* generalisation to other charge-Kondo implementations;
* population-level inference of any kind.

Residual correlation across tunings is expected: neighbouring `tau` settings
share the same island, the same fabrication, the same thermometry and the same
calibration. A bootstrap over configurations does not remove that correlation,
so even the tuning-grid interpretation is mildly optimistic.

## Correct and incorrect phrasings

Use: "across the measured tuning grid", "robust to which tunings are held out",
"configuration-level paired difference".

Avoid: "generalises to unseen devices", "n = 210 independent samples",
"population of devices", any phrasing implying replication across fabrication.
