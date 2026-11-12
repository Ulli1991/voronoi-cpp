# Key numbers of each .ncu-rep (warp kernel): ms, instructions per cell, spill ops per cell, and stall-sample shares.
import csv, subprocess, sys
NCU = "/mpcdf/soft/SLE_15/packages/x86_64/nsight_compute/2026/ncu"
cells = 2097152
groups = {"fixed latency (wait)": ["wait"], "shared mem (short sb, mio)": ["short_scoreboard", "mio_throttle"],
          "instruction fetch (no inst, branch)": ["no_instructions", "branch_resolving"],
          "memory (long sb, lg)": ["long_scoreboard", "lg_throttle"], "issue (selected, not sel.)": ["selected", "not_selected"],
          "math pipe": ["math_pipe_throttle"], "other": ["barrier", "dispatch_stall", "drain", "imc_miss", "membar", "misc", "sleeping", "tex_throttle"]}
for rep in sys.argv[1:]:
    out = subprocess.run([NCU, "--import", rep, "--page", "raw", "--csv"], capture_output=True, text=True).stdout
    rows = list(csv.reader(out.splitlines()))
    h, r = rows[0], rows[2]
    g = lambda m: float(r[h.index(m)].replace(",", "") or 0)
    tot = sum(g("smsp__pcsamp_warps_issue_stalled_" + s) for v in groups.values() for s in v)
    shares = {k: 100 * sum(g("smsp__pcsamp_warps_issue_stalled_" + s) for s in v) / tot for k, v in groups.items()}
    spill = g("sass__inst_executed_register_spilling_mem_local_op_read") + g("sass__inst_executed_register_spilling_mem_local_op_write")
    print(rep.split("/")[-1], f"time={g('gpu__time_duration.sum'):.1f} inst/cell={g('smsp__inst_executed.sum')/cells:.0f}",
          f"spill_ops/cell={spill/cells:.0f}", " ".join(f"{k.split(' (')[0]}={v:.0f}%" for k, v in shares.items()))
