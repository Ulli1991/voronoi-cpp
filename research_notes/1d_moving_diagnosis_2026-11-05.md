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
