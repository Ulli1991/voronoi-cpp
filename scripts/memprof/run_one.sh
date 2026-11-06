# Sourced. One profiled run: prof <name> <n> <command...>: kp_memlog log, stdout with epoch stamps, nvidia-smi sampled.
prof() {
    local name="$1"; shift
    echo "== $name: $*"
    local log="$OUT/$name"
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader -l 1 >"$log.smi" &
    local smi=$!
    MEMLOG_FILE="$log.memlog" KOKKOS_TOOLS_LIBS="$ROOT/kp_memlog.so" MEMPROF_PROBE=1 stdbuf -oL "$@" 2>&1 \
        | perl -MTime::HiRes=time -ne 'BEGIN{$|=1} printf "%.3f %s", time, $_' >"$log.out"
    local status=${PIPESTATUS[0]}
    kill $smi 2>/dev/null; wait $smi 2>/dev/null
    echo "   exit=$status smi_max_MiB=$(awk -F, '{gsub(/ MiB/,"",$2); if ($2+0>m) m=$2+0} END{print m+0}' "$log.smi")"
    grep -hE "ERROR|failed to allocate|what\(\)" "$log.out" | head -3
}
