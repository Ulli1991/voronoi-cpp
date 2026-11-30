// Gate of issue #69, built only by scripts/issue69_a100.sh into a copy of Mesh<3>::update, after move_screened: the
// points written by the one quantising pass must equal the repair's former own pass (ep::snap of the positions) on
// every update of every test. Throws on any difference; at exit appends the counts to $SNAP69_LOG.
{
    struct Counts {
        long long updates = 0, points = 0;
        ~Counts() {
            if (const char* path = std::getenv("SNAP69_LOG"))
                if (std::FILE* f = std::fopen(path, "a")) {
                    std::fprintf(f, "snap69 updates=%lld points=%lld differ=0\n", updates, points);
                    std::fclose(f);
                }
        }
    };
    static Counts counts;
    ep::Points<Memory> twice("snap69_twice", n_, box_);
    ep::snap(exec_, positions_, box_, twice);
    const auto once = state_.point;
    int differ = 0;
    Kokkos::parallel_reduce(
        "snap69_check", Kokkos::RangePolicy<ExecSpace>(exec_, 0, n_),
        KOKKOS_LAMBDA(int i, int& d) {
            for (int a = 0; a < 4; ++a) d += once(i, a) != twice(i, a);
        },
        differ);
    if (differ) throw std::runtime_error("snap69: " + std::to_string(differ) + " coordinates differ");
    ++counts.updates;
    counts.points += n_;
}
