#!/bin/bash
# Tables of the profile of 2026-11-18 from the job outputs, on a compute node:
#   srun -p interactive -n1 -c2 --mem=8G --time=00:10:00 bash scripts/profile_analyse.sh <what> <args...>
#   nsys <sqlite> <cells> <voronoi|luna|list|clip> <a:b>   kernel timeline per step (profile_nsys.py)
#   mem <kp log> <cells> [mark regex]                    allocations (profile_memory.py)
#   ncu <csv> <cells> [windows in the csv]               Nsight Compute rows (profile_ncu.py)
#   all                                                  every sqlite, allocation log and ncu csv here, into an_*.txt
set -uo pipefail
S=/raven/u/uli/voronoi-cpp-prof/scripts
cd /raven/u/uli/voronoi-cpp-joblogs/profile-2026-11-18
what="$1"
shift
cells() { [[ "$1" == *_256-* ]] && echo 16777216 || echo 2097152; }
case "$what" in
nsys) python3 -I "$S/profile_nsys.py" "$1" "$2" "$3" --steps "$4" ;;
mem) if [[ $# -ge 3 ]]; then python3 -I "$S/profile_memory.py" "$1" "$2" --mark "$3"; else python3 -I "$S/profile_memory.py" "$1" "$2"; fi ;;
ncu) python3 -I "$S/profile_ncu.py" "$@" ;;
all)
    for f in nsys_*.sqlite; do
        tag=${f#nsys_}
        tag=${tag%.sqlite}
        n=$(cells "$tag")
        case $tag in
        vstep*) python3 -I "$S/profile_nsys.py" "$f" "$n" voronoi --steps 2:6 >"an_$tag.txt" 2>&1 ;;
        vrebuild*)
            python3 -I "$S/profile_nsys.py" "$f" "$n" clip --steps 2:9 >"an_$tag.txt" 2>&1
            python3 -I "$S/profile_nsys.py" "$f" "$n" list --steps 2:9 >>"an_$tag.txt" 2>&1
            ;;
        luna*) python3 -I "$S/profile_nsys.py" "$f" "$n" luna --steps 5:100 >"an_$tag.txt" 2>&1 ;;
        esac
    done
    for f in kp_*.log; do
        tag=${f#kp_}
        tag=${tag%.log}
        n=$(cells "$tag")
        case $tag in
        vstep*) python3 -I "$S/profile_memory.py" "$f" "$n" --mark "voronoi::snap" >"mem_an_$tag.txt" 2>&1 ;;
        vrebuild*) python3 -I "$S/profile_memory.py" "$f" "$n" >"mem_an_$tag.txt" 2>&1 ;;
        luna*) python3 -I "$S/profile_memory.py" "$f" "$n" --mark "hydro::sweep" >"mem_an_$tag.txt" 2>&1 ;;
        esac
    done
    for f in ncu_*.csv; do
        reps=1
        [[ $f == ncu_vrebuild* ]] && reps=2  # warm-up and one timed rebuild
        python3 -I "$S/profile_ncu.py" "$f" "$(cells "$f")" "$reps" >"an_${f%.csv}.txt" 2>&1
    done
    ;;
esac
