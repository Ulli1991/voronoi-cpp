// Gate of issue #69, built only by scripts/issue69_a100.sh into a copy of Mesh<3>::update, after move_screened: the
// points written by the one quantising pass must equal a separate ep::snap pass over the positions (the former second
// pass) on every update of every test. Throws on any difference; at exit appends the counts to $SNAP69_LOG.
if (snapped) {
    static long long gate_updates = 0, gate_points = 0;
    static const bool gate_registered = std::atexit([] {
        if (const char* path = std::getenv("SNAP69_LOG"))
            if (std::FILE* f = std::fopen(path, "a")) {
                std::fprintf(f, "snap69 updates=%lld points=%lld differ=0\n", gate_updates, gate_points);
                std::fclose(f);
            }
    }) == 0;
    (void)gate_registered;
    ep::Points<Memory> twice("snap69_twice", n_, box_);
    ep::snap(exec_, positions_, box_, twice);
    Kokkos::View<int, Memory> differ("snap69_differ");
    const auto once = state_.point;
    Kokkos::parallel_for(
        "snap69_check", Kokkos::RangePolicy<ExecSpace>(exec_, 0, n_), KOKKOS_LAMBDA(int i) {
            for (int a = 0; a < 4; ++a)
                if (once(i, a) != twice(i, a)) Kokkos::atomic_add(&differ(), 1);
        });
    int count = 0;
    Kokkos::deep_copy(exec_, count, differ);
    exec_.fence();
    if (count) throw std::runtime_error("snap69: " + std::to_string(count) + " coordinates differ");
    ++gate_updates;
    gate_points += n_;
} else {
    throw std::runtime_error("snap69: update did not quantise the points in its own pass");
}
