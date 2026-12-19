# Demo script (Christmas prototype)

Length: 8 minutes. Machine: MacBook Air, offline is fine.

## Before the demo

- `make demo` ran once today, so the dashboard opens at once.
- Browser tabs: dashboard, correction-curve viewer, one SKEL viewer.

## Flow

1. The problem (1 min). Open the SKEL viewer. Show the tattoos sliding over the bone during flexion. Say: Kabsch tracks the tattoos, not the bone, so the whole-cluster slide goes straight into the knee angles.
2. The baseline (1 min). Dashboard, plain Kabsch row: per-DOF errors on held-out bodies. Point at the synthetic label.
3. The idea (2 min). Correction-curve viewer: learned 6-DOF correction against flexion, population band in grey, one patient after 3 holds in colour.
4. The result (2 min). Error vs number of holds: prior plus holds, holds only, multi-pose interp. Then the held-out artefact family panel: how much of the gain survives a family the prior never saw.
5. Honesty (1 min). Coverage plot of the uncertainty bands. Per-DOF policy: flexion reported, varus-valgus qualified, rotation and translations withheld.
6. January (1 min). Touch calibration on the phantom, D456 recordings, comparison with bone-fixed targets in the same bench.

## Commands shown live (optional)

```bash
make demo
python -m knee_viz dashboard output/experiments/demo/<hash>
```

Fill in the numbers only from the run on the day, never from memory.
