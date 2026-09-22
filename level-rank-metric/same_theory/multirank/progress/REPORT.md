# Progress Relay verification and remaining limitation

The current integration guide was read at C:/Users/benja/Documents/Python/ProgressBarUpdate/docs/python-client-integration.md. The project .venv runs Python 3.14.3 with the guide-specified local progressrelay 0.1.0 wheel and required adapters. Both environment-variable presences were checked without printing their values. No credentials, custom WebSocket messages or copied package source were introduced.

All progress-reporting commands create one Reporter through the existing root wrapper at command entry. Local tqdm remains visible. Tasks describe successful completed phases or iterations. Network outages do not abort ordinary computations.

The local wrapper now permits a bounded shutdown budget scaled to the number of task states: at least ten seconds, at most 55, with an explicit caller timeout still honored. This addresses a possible send-queue backlog; it does **not** repair every failed close. Offline lifecycle tests cover known/unknown totals, failures, cancellation, worker errors, explicit overrides and the adaptive cap.

Separate live completion, failure and cancellation checks all connected through wait_connected(timeout=10), exercised state changes, and confirmed bounded flush. Their shutdown durations were about 2.21, 0.26 and 0.32 seconds. The actual modified research commands were also exercised on small workloads, not just a package demo. Production learning, diagnostic replay, cost measurement and coordinate controls have their own successful flush records.

A 240-task burst failed with the old five-second deadline, the new 20.4-second deadline and an explicit 55-second deadline. Sanitized diagnostics observed repeated connection closure with code 4400. Reading the local server source identified that code as too many invalid messages. The exact invalid-message cause was not determined. Capacity/large-snapshot rejection is a possible explanation, not an established diagnosis. No server configuration, production history or external package source was changed.

The final continuum supplement also completed numerically without confirmed terminal flush. Individual report flags remain authoritative; a connection timeout can be followed by successful later flush, and a successful initial connection can be followed by failed close. Numerical completion, producer connection, terminal flush and user viewer confirmation are four separate facts.

Saved evidence:

- live_complete.json, live_failure.json, live_cancelled.json: successful live lifecycle checks.
- burst_before.json, burst_after.json, burst_diagnostic55.json: failed burst shutdowns.
- sanitized_close_code.json, queue_states.json, drain_trace.json: credential-free protocol diagnosis.
- offline.xml: local lifecycle regression results.
- Per-command results files: actual scientific run completion and relay flags.

Remote verification is therefore **partially complete**. The wrapper has a local bounded-backlog mitigation and normal small-task sessions work, but the observed protocol rejection remains unresolved. Only the user can confirm whether updates appeared in the viewer.
