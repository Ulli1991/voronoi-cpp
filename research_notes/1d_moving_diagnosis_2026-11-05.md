# 1D moving mesh: why it fails, diagnosis, 2026-11-05

Branch dim-1d-diag (from dim-1d-stage1 5e241b9). [M] measured, [I] inference. Scripts scripts/diag/, logs and runs
/raven/u/uli/voronoi-cpp/build-1ddiag/.

## Running notes (commit often)

1. Smooth flow [M]: exact nonlinear simple wave (scripts/diag/exp1.sh, amp 0.1, t = 0.2, Courant 0.8, N 64-4096): moving
   L1 ratio 4.0-4.3 per doubling, limiter on or off, better than static by 1.7-2.4x. Jittered start mesh (0.5 spacings): order 2.
   Galilean boost 3.3: L1 equal to 4-5 digits, static not. Entropy wave moving: exact to rounding. So: no order loss in the
   scheme on smooth flow at Courant 0.8.
2. Pure Mach 1.75 shock [M]: no ringing at 4096 or 16384. Mach 1.6556 (Sod's): rings. It is a function of Mach and Courant.
3. Shu-Osher [M]: the same h on [-15, 5] instead of [-5, 5]: L1 rho on [-5, 5], N = 4096 per 10 length: 1.13e-3 moving against
   1.96e-3 static, and 3.74e-2 moving on the narrow domain. The floor is the end cell.
4. Ringing is a beat of the shock with the time step [M], exp7 (hydro_1d, pure shock, N = 4096, s = steps per cell the shock
   crosses, in the cells' unshocked spacing). M = 1.75 C = 0.8: s = 1.9988, |dv| 1.2e-8. M = 1.7: s = 1.959, 1.6e-4, lambda 63
   cells. M = 1.6556 (Sod): s = 1.924, 2.5e-4, lambda 34. M = 1.8: s = 2.037, 1.7e-4, lambda 69. lambda * |s - 2| ~ 2.6.
   Not it (same |dv| within 4 %): regularisation, fused, limiter at cell centroids. HLL: 1.7e-4. Order 0: 2e-8.
   Half-step mesh velocity: 2.0e-4. Exactly Lagrangian faces (w = HLLC contact speed, lagr.cpp): 2.1e-4.
   lagr.cpp with w = mean cell velocity, no Voronoi code: 2.493e-4 against 2.490e-4 in the real code.
5. It is not a moving-mesh effect [M], exp12: static mesh, M = 1.6556: C = 0.8 s = 1.57 |dv| 2.7e-5; C = 0.6, s = 2.09, 2.3e-4; C = 0.4
   s = 3.13 2.8e-5. Static sits at s ~ 1.6 at C = 0.8 for any Mach (M 1.66-3 measured); moving's s grows with M and Sod lands on 1.92.
6. Flatten [M], exp8: gradients to 0 in compressions with dP/min P above z: z = 0.05: |dv| 1.1e-5 (22x less), z = 0.1: 3.3e-5.
   On the simple wave, z = 0.1, N >= 256: the same L1 to 5 digits; N = 64 worse (2.7e-3 against 4e-4).
7. Frozen entropy [M], from runs at N = 4096 and 16384 (CPU job 31916632, ref_sod.py): between contact and shock on moving Sod C = 0.8,
   std of ln(P / rho^gamma) 3.09e-4 and 3.07e-4, high-pass rms 1.41e-4 and 1.35e-4: no change with N. Static: 1.7e-5 and 6.7e-6.
   L1 rho of that region 1.24e-5 and 1.19e-5. [D] rho * (ds / gamma) * 0.8 * width = 0.2656 * 2.2e-4 * 0.8 * 0.2 = 1.2e-5: this is the size of the stall.
8. Wide flatten [M], lagr.cpp and the kernel agree (|dv| 4.09e-6, 4.10e-6 at M = 1.6556, C = 0.8, N = 4096): cost near the shock, v L1 1.04e-4 -> 1.6e-4.
9. GCL [M]: uniform state, bulk 1.7, jitter 0.98 spacings, regulariser on: L1 1e-13 at N = 1024, 1.4e-12 at 4096 (rounding).
10. Crossing [M]: Shu-Osher without regularisation: narrow, L1 rho 1.26-1.28, sorts 1-4. Wide (no grown cell in reach), sorts 0, L1 1.11e-3 at N = 4096, slightly
    better than with it (1.13e-3). The crossing needs the grown end cell.
11. Sod by N [M] (job 31917617, ref_sod.py): rho L1 of contact..shock 1.24e-5, 1.19e-5, 1.08e-5, 1.01e-5 at N = 2^12, 14, 16, 18; std of entropy 3.09, 3.07, 3.02, 2.93e-4.
    Wide flatten z = 0.05, 2^18: 2.32e-6 / 4.36e-6 / 1.67e-6 against 1.17e-5 / 2.05e-5 / 7.17e-6 off and static 6.90e-6 / 3.70e-6 / 1.46e-6.
    Static at C = 0.63, resonance predicted from exp12: v 3.69e-5 against 1.40e-5 at C = 0.8, N = 65536: LUNA's scheme rings there too.
    AREPO rule 0.3 = LUNA rule at 0.15 to 5 digits (same steps), so the fused path is not a factor.
12. 3D [M] (job 31917620, default code, Courant 0.3, jitter 0.1): vortex L1 rho nx = 32, 64, 128: moving 2.2e-3, 2.1e-3, 1.18e-3; static 3.6e-3, 5.5e-4, 7.7e-5.
    Simple wave moving 2.9e-3, 7.6e-4, 2.1e-4, 7.2e-5, static 5.6e-3, 1.4e-3, 3.3e-4, 7.9e-5. Order loss on moving 3D smooth flow is real.
13. Two-pass in 1D [M]: order 2 on the simple wave, L1 2x worse than one pass (4.1e-5 against 2.2e-5, N = 256). Ring at M = 1.6556, C = 0.8: 1.9e-4 against 2.5e-4.
14. Shu-Osher wide [M], job 31917619, L1 rho on [-5, 5]: N = 2^18 off 4.30e-4 (a second stall), wide flatten z = 0.05 2.66e-5; LUNA 3.43e-5 at the same N on the narrow norm.
15. Woodward-Colella [M], job 31917618, scripts/diag/ref_cross.py: at N = 2^17 flatten and AREPO rule both sit at 3.5e-4 against LUNA 2^20, but differ from each other by 7.0e-5 in rho,
    and flatten 2^16 from 2^17 by 9.4e-5. So the remaining stall is the reference's error. Default at 0.8 has 6.1e-4: about 2.6e-4 above that is frozen entropy.
16. dim-2d already has AREPO-ng's two flux computations (62bc77d, step_two_flux, 2D only); same structure as mine, written independently. 2D comparison belongs to that branch.
17. Measurement bug of mine: exp3d.sh wrote w3_<problem>_<nx>.npy, shared by concurrent jobs (31919021, 31919359, 31919360 from about 03:55): vortex and simple L1 of those jobs can belong to another run. Identical lines
    gave it away. Fixed (file per process); all vortex and simple numbers of those jobs are void and rerun.
18. 3D measures [M] (jobs 31920446, 31920447, norm3d.py, jitter 0.1, Courant 0.3): the moving vortex's first order is not measurement. L1 rho at nx 64, 128, 256, limiter on:
    against the exact value at the generator 2.17e-3, 1.19e-3, 5.87e-4; at the centroid 2.12e-3, 1.18e-3, 5.84e-4; against the exact average over the actual Voronoi cell 2.17e-3, 1.20e-3, 5.87e-4.
    Static, same measure: 4.98e-4, 6.53e-5, 1.03e-5. l1_3d.py always used the centroid. Piecewise-constant floor with exact averages: 1.15e-3, 5.69e-4, 2.88e-4, as LUNA's control (1.14e-3, 5.69e-4, 2.83e-4).
19. Limiter off, vortex, centroid measure [M] (jobs 31920546, 31920547): moving one-pass rho 2.16e-3, 1.18e-3, 5.84e-4 (nx 64-256), order 0.87, 1.02; two-pass 4.68e-4, 1.01e-4, 3.37e-5, order 2.2, 1.6;
    static 5.31e-4, 7.61e-5, 1.25e-5. Near lattice (jitter 1e-5) nx >= 128: static NaN at step ~70, moving no output.
20. 3D flatten thresholds [M]: 0.05 wide breaks smooth flow (simple 17x at nx 128 [job 31919021, shared file era, confirm], vortex); 0.33 wide equals off at nx 128, tube v 1.7x; 1 narrow: tube rho 1.08x, v 1.11x.
    Sedov 128^3: 0.02-0.1 wide L1 rho 0.0894 against 0.0580, peak profile 2.65 against 2.84, max rho 3.30 against 4.02, R_s the same within a bin.
21. Cost, Sedov 128^3 (job 31919023, same node): off 70.7 M cell updates/s, two-pass 55.1, flatten 63.4, both 50.5. hydro ms: 15.3, 23.7, 18.8, 27.3; mesh 7.9 in all.
22. 1D CW84 as written (0.33, steepness, one-sided): no harm on smooth flow, but Sod rho 3.97e-5 at 2^16 against 1.70e-5 off, Shu-Osher rho 9.7e-4 against 4.4e-4: it does not fix the stall.
23. Uniform state and regulariser [M] (jobs 31922277, 31922890): a state at rest, jitter 0.25, t = 1, L1 rho at nx 32-256: one-pass 7.1e-5, 6.2e-5, 6.3e-5, 6.0e-5 (flat in N); two-pass 1.7e-6, 1.6e-6, 1.5e-6, 1.4e-6; regulariser off 8.9e-9, 1.2e-8, 1.9e-8 (nx 32-128).
    Sound at jitter 0.25: the same floor in rho, v and P converge; regulariser off L1 3.6e-7, 7.0e-8 at nx 64, 128. 1D: rounding (note 9). So a uniform state is lost in 3D only through non-rigid mesh motion with start-of-step geometry.
24. Vortex, regulariser off, limiter off [M]: one-pass 1.47e-3, 9.73e-4, 6.59e-4 (nx 64-256); two-pass 7.22e-4, 4.12e-4 (64, 128), Linf rho 0.2, twice the steps. The vortex needs both the two passes and the regulariser; shear alone also costs order on one pass.
25. Matrix tables: research_notes/1d_moving_matrix_2026-11-05.txt, rows in 1d_moving_matrix_rows_2026-11-05.txt. Measures: Sod, WC, Shu-Osher field L1 of compare_1d (reconstructed); simple, steep, shock: cell means against exact cell averages.
26. Rerun alone (job 31923553): 3D flatten 0.05 wide, same numbers as job 31919021 to all digits; note 20 stands. simple nx 128 3.59e-3 against 2.08e-4, vortex 2.96e-3 against 1.18e-3.
27. Issue comments are in scripts/diag/issue_comments.sh; posting was refused by the permission system, not posted.

## Summary

Sod ringing: beat of time step and shock crossing, in the second-order step; not moving-specific. Sod rho stall, Shu-Osher second stall, part of WC: entropy noise frozen in Lagrangian cells. Shu-Osher 0.037: end cell.
WC rest: the reference. 3D moving smooth flow: first order, from start-of-step geometry under non-rigid mesh motion; two passes fix most of it. Candidate settings: 1D flatten 0.33 wide; 3D two-pass, flatten off.
