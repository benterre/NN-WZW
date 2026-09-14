# Future replication items

Recorded, not started. None of these blocks RealData v1 closure.

## 1. Independent 2015 charge-2CK device

Acquire and reconstruct the earlier two-channel charge-Kondo dataset from a
*different* device and cooldown. This is the only item that would address the
biggest structural limitation of v1: every conclusion rests on 210 tunings of
one physical device, so nothing here separates device-specific behaviour from
universal behaviour. Needs the same D0/D1 discipline: machine-readable source
data, no plot digitisation, bit-exact panel reconstruction.

## 2. KCuF3 SU(2)_1 neutron benchmark

ORNL dataset 10.13139/ORNLNCCS/1872231 (Scheie et al., quantum wake dynamics in
Heisenberg antiferromagnetic chains) is located but not acquired: Globus
requires an interactive OAuth consent that the working session cannot perform.
After authentication, inventory the experimental and simulated `S(q,w)` and
`G(r,t)` grids and build a reproducible tidy converter before any learning. The
eventual benchmark contrasts correct `SU(2)_1` against global `SU(2)`, generic,
and wrong-level `SU(2)_2` / `SU(2)_3` priors on masked-region or temperature
extrapolation.

## 3. Pouse 2023 converter and validation

The Stanford deposit (10.25740/mx151nn9365, CC BY-SA 4.0) is downloaded,
hash-pinned and inventoried — 51 measurement `.txt`, 39 NRG `.dat`, 37 figure
PDFs, and an authors' notebook that documents the file-to-panel mapping. What is
missing is a tidy converter and a figure-reconstruction check of the D1 kind.
Note the deposit contains **no XLSX** despite the article exposing source-data
spreadsheets.

## 4. Discriminating y = 2/5 from y = 3/5

W2R's decisive negative: under near-critical-only training the SU(3)_2 channel
exponent 2/5 is not separable from the SU(2)_3 spin-sector value 3/5 (0 of 4
cells). The `R(y)` minimum is shallow between them and the two values are close.
Separating them needs either a **wider temperature lever** than 7.8–55 mK — the
lever, not more points inside the same window — or **more near-critical tunings**
than the 26 + 24 currently available in the nearest and next-nearest bands.
A finer `tau` grid near the diagonal would be the cheapest experimental route.
