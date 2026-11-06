// A Kokkos Tools library that streams every allocation to a file as it happens,
// so a run that dies out of memory still leaves its log (kp_memory_events writes
// at finalize only). Each event: time, space, size, label, device bytes in use as
// the driver sees them (cuMemGetInfo), host RSS. A thread samples the device and
// RSS every MEMLOG_MS ms (default 100), so kernel-local memory, which no callback
// sees, shows up too. Memory bytes are read only: nothing here allocates on the device.
//   g++ -O2 -shared -fPIC kp_memlog.cpp -o kp_memlog.so -ldl -lpthread
//   KOKKOS_TOOLS_LIBS=kp_memlog.so MEMLOG_FILE=run.memlog ./program   (not with --memory)
#include <dlfcn.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

struct SpaceHandle {
    char name[64];
};

namespace {
using MemGetInfo = int (*)(std::size_t*, std::size_t*);
using CtxGet = int (*)(void**);
using CtxSet = int (*)(void*);
MemGetInfo mem_get_info = nullptr;
CtxGet ctx_get = nullptr;
CtxSet ctx_set = nullptr;
std::atomic<void*> context{nullptr};
std::FILE* out = nullptr;
std::mutex lock;
std::atomic<bool> running{false};
std::thread sampler;
std::atomic<std::int64_t> device_live{0}, host_live{0};
double start_epoch = 0;

double now() {
    using namespace std::chrono;
    return duration<double>(system_clock::now().time_since_epoch()).count();
}

std::size_t device_used() {
    if (!mem_get_info || !context.load()) return 0;
    std::size_t free = 0, total = 0;
    if (mem_get_info(&free, &total) != 0) return 0;
    return total - free;
}

// VmRSS and VmHWM in bytes.
void rss(std::uint64_t& current, std::uint64_t& high) {
    current = high = 0;
    std::FILE* f = std::fopen("/proc/self/status", "r");
    if (!f) return;
    char line[256];
    while (std::fgets(line, sizeof line, f)) {
        unsigned long long kb = 0;
        if (std::sscanf(line, "VmRSS: %llu", &kb) == 1) current = kb * 1024;
        if (std::sscanf(line, "VmHWM: %llu", &kb) == 1) high = kb * 1024;
    }
    std::fclose(f);
}

void sample_loop(int ms) {
    bool bound = false;
    while (running.load()) {
        if (!bound && context.load() && ctx_set) bound = ctx_set(context.load()) == 0;
        std::uint64_t r = 0, h = 0;
        rss(r, h);
        const std::size_t used = bound ? device_used() : 0;
        {
            std::lock_guard<std::mutex> guard(lock);
            std::fprintf(out, "S %.3f %zu %llu %llu %lld %lld\n", now() - start_epoch, used, (unsigned long long)r,
                         (unsigned long long)h, (long long)device_live.load(), (long long)host_live.load());
            std::fflush(out);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(ms));
    }
}

void event(char op, const SpaceHandle& h, const char* label, const void* ptr, std::uint64_t size) {
    const bool device = std::strcmp(h.name, "Host") != 0;
    (device ? device_live : host_live) += op == 'A' ? static_cast<std::int64_t>(size) : -static_cast<std::int64_t>(size);
    if (!context.load() && ctx_get) {
        void* c = nullptr;
        if (ctx_get(&c) == 0 && c) context.store(c);
    }
    std::size_t used = size >= (1u << 20) ? device_used() : 0;
    std::lock_guard<std::mutex> guard(lock);
    std::fprintf(out, "%c %.6f %s %llu %p %zu %s\n", op, now() - start_epoch, h.name, (unsigned long long)size, ptr, used,
                 label[0] ? label : "(none)");
    std::fflush(out);
}
}  // namespace

extern "C" {
void kokkosp_init_library(int, std::uint64_t, std::uint32_t, void*) {
    const char* path = std::getenv("MEMLOG_FILE");
    out = std::fopen(path ? path : "run.memlog", "w");
    start_epoch = now();
    std::fprintf(out, "# epoch %.6f\n", start_epoch);
    if (void* cuda = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL)) {
        mem_get_info = reinterpret_cast<MemGetInfo>(dlsym(cuda, "cuMemGetInfo_v2"));
        ctx_get = reinterpret_cast<CtxGet>(dlsym(cuda, "cuCtxGetCurrent"));
        ctx_set = reinterpret_cast<CtxSet>(dlsym(cuda, "cuCtxSetCurrent"));
    }
    const char* ms = std::getenv("MEMLOG_MS");
    running = true;
    sampler = std::thread(sample_loop, ms ? std::atoi(ms) : 100);
}
void kokkosp_finalize_library() {
    running = false;
    if (sampler.joinable()) sampler.join();
    std::fclose(out);
}
void kokkosp_allocate_data(SpaceHandle h, const char* label, const void* ptr, std::uint64_t size) { event('A', h, label, ptr, size); }
void kokkosp_deallocate_data(SpaceHandle h, const char* label, const void* ptr, std::uint64_t size) { event('D', h, label, ptr, size); }
}
