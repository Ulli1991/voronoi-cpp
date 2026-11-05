#!/bin/bash
# Findings of branch dim-1d-diag on the open issues.
gh issue comment 8 --body "Diagnosed on branch \`dim-1d-diag\` (research_notes/1d_moving_diagnosis_2026-11-05.md).

- Ringing is a beat between the time step and the shock crossing cells, and it isn't a moving-mesh effect. Pure Mach 1.6556 shock, 1D: steps per cell crossed s = 1.92 gives |dv| 2.5e-4; Mach 1.75 at s = 1.9988 gives 1.2e-8. Wavelength times |s - 2| is about 2.6 cells. A static mesh rings the same way at s = 2.09 (Courant 0.6). Static Sod at Courant 0.63 has L1 v 3.69e-5 against 1.40e-5 at 0.8 (N = 65536). The slowly moving shock explanation doesn't hold: exactly Lagrangian faces still give 2.1e-4.
- The rho stall is entropy noise the shock leaves in each cell. On a moving mesh gas doesn't cross faces, so it stays. Between contact and shock, L1 rho is 1.24, 1.19, 1.08, 1.01e-5 at N = 2^12, 14, 16, 18, and the entropy std is 3.09, 3.07, 3.02, 2.93e-4.
- Flattening near shocks removes it (switch, default off): at 2^18 L1 rho / v / P 1.17e-5 / 2.05e-5 / 7.17e-6 becomes 4.49e-6 / 5.08e-6 / 1.98e-6 at threshold 0.33 and 2.32e-6 / 4.36e-6 / 1.67e-6 at 0.05. Static is 6.90e-6 / 3.70e-6 / 1.46e-6. The two-pass integrator doesn't fix it. Costs are in the notes; 3D Sedov loses from flattening."
gh issue comment 9 --body "Measured on branch \`dim-1d-diag\`: the 0.037 floor is the end cell. Padding the inflow side at the same h, L1 rho on [-5, 5] at N = 4096: pad 0, 1, 2, 3, 5 gives 3.74e-2, 2.25e-2, 6.5e-3, 1.15e-3, 1.13e-3 (static 1.96e-3). 30 % more cells is enough. The crossing also needs that cell: no regularisation on the padded domain, sorts = 0, L1 1.11e-3.

A second stall appears under it: padded, L1 rho 4.4e-4 at N = 2^16 and 4.3e-4 at 2^18, the frozen entropy of #8. Flattening at 0.33 gives 3.0e-5 at 2^18 (LUNA 3.4e-5). Padding is a test only; a real inflow still needs refinement."
gh issue comment 10 --body "Measured on branch \`dim-1d-diag\`: most of this stall is the reference. At N = 2^17, flattened Courant 0.8 and the AREPO rule both sit at about 3.5e-4 in rho against LUNA 2^20, but they differ from each other by 7.0e-5 (field L1). Flattened 2^16 and 2^17 differ by 9.4e-5. The default at Courant 0.8 has 6.1e-4; the roughly 2.6e-4 above that is the frozen entropy of #8 (inference from the flattened and AREPO-rule runs). A sharper reference is still needed to quote a number. Flattening costs at low N: L1 v 2.1x, P 1.8x at N = 4096."
gh issue comment 11 --body "Measured on branch \`dim-1d-diag\`, one A100, 3D, Courant 0.3, jitter 0.1 unless said. Default 3D bits unchanged with the switches off (Sedov checksum equal to the base build, job 31919024).

Yee vortex, L1 rho against the exact average over the actual Voronoi cells, nx 64, 128, 256: one pass 2.17e-3, 1.20e-3, 5.87e-4; two passes 4.43e-4, 9.59e-5, 3.33e-5; static 4.98e-4, 6.53e-5, 1.03e-5. The same order appears at generators and centroids and with the limiter off (one pass 1.18e-3 to 5.84e-4 from nx 128 to 256), so it's the solver, not the norm or the limiter.

Uniform state at rest, jitter 0.25, t = 1, L1 rho at nx 32-256: one pass 7.1e-5, 6.2e-5, 6.3e-5, 6.0e-5, flat in N; two passes 1.7e-6 to 1.4e-6, also flat; regulariser off about 1e-8 (nx 32-128). 1D keeps it to rounding: face velocities sum exactly to dV/dt there.

Cost at 128^3 Sedov, same node: 70.7 against 55.1 M cell updates/s, hydro 15.3 to 23.7 ms per step, mesh unchanged. Sedov L1 rho is 4 % worse with two passes (0.0580 to 0.0602). The remaining two-pass floor and the two-pass order on the vortex at nx 256 (1.5) are open."
