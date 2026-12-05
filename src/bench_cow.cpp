#include "weighttx/cow_store.hpp"

#include <algorithm>
#include <benchmark/benchmark.h>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <sys/resource.h>
#ifdef __APPLE__
#include <mach/mach.h>
#endif

namespace {
using Store = weighttx::CowSafetensorsStore;
using namespace weighttx;
std::filesystem::path checkpoint;

struct MemorySample {
    long faults;
    double rss;
};

MemorySample sample() {
    struct rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
#ifdef __APPLE__
    mach_task_basic_info_data_t info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    const auto status = task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                                  reinterpret_cast<task_info_t>(&info), &count);
    return {usage.ru_minflt, static_cast<double>(status == KERN_SUCCESS ? info.resident_size : usage.ru_maxrss)};
#else
    return {usage.ru_minflt, static_cast<double>(usage.ru_maxrss) * 1024};
#endif
}

void counters(benchmark::State& state, MemorySample before, MemorySample after) {
    state.counters["minor_faults"] = benchmark::Counter(after.faults - before.faults, benchmark::Counter::kAvgIterations);
    state.counters["rss_delta_bytes"] = after.rss - before.rss;
}

void BM_FullDiskReload(benchmark::State& state) {
    auto before = sample();
    for (auto _ : state) {
        Store store(checkpoint);
        std::vector<std::vector<std::byte>> weights;
        for (const auto& name : store.tensor_names()) {
            const auto raw = store.read_tensor(name).bytes;
            weights.emplace_back(raw.begin(), raw.end());
        }
        benchmark::DoNotOptimize(weights.data());
        benchmark::ClobberMemory();
    }
    counters(state, before, sample());
}

void BM_MmapInitialMap(benchmark::State& state) {
    const auto before = sample();
    for (auto _ : state) {
        Store store(checkpoint);
        benchmark::DoNotOptimize(&store);
    }
    counters(state, before, sample());
}

std::unique_ptr<Store> readout_store() {
    auto store = std::make_unique<Store>(checkpoint);
    const auto names = store->tensor_names();
    if (std::ranges::find(names, "lm_head.weight") == names.end())
        store->clone_tensor("model.embed_tokens.weight", "lm_head.weight");
    return store;
}

void BM_SingleRowEditAndRollback(benchmark::State& state) {
    auto store = readout_store();
    const auto shape = store->read_tensor("lm_head.weight").meta.shape;
    const std::vector<double> edit(shape.at(1), 0.05);
    const auto before = sample();
    for (auto _ : state) {
        store->begin_tx("row-edit");
        store->row_add_scaled("lm_head.weight", 0, edit, 1);
        store->rollback();
    }
    counters(state, before, sample());
}

void BM_CandidateSwitch(benchmark::State& state) {
    auto store = readout_store();
    const auto shape = store->read_tensor("lm_head.weight").meta.shape;
    const std::vector<double> edit(shape.at(1), 0.05);
    store->save_candidate("base");
    for (auto id : {"a", "b"}) {
        store->restore_candidate("base");
        store->begin_tx(id);
        store->row_add_scaled("lm_head.weight", 0, edit, *id == 'a' ? 1 : 2);
        store->commit();
        store->save_candidate(id);
    }
    const auto before = sample();
    bool first = true;
    for (auto _ : state) {
        store->restore_candidate(first ? "a" : "b");
        store->clear_dirty();
        first = !first;
    }
    counters(state, before, sample());
}
BENCHMARK(BM_FullDiskReload)->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_MmapInitialMap)->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_SingleRowEditAndRollback)->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_CandidateSwitch)->Unit(benchmark::kMicrosecond);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: bench_cow CHECKPOINT [Google Benchmark options]\n";
        return 2;
    }
    checkpoint = argv[1];
    std::move(argv + 2, argv + argc + 1, argv + 1);
    --argc;
    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 2;
    try {
        benchmark::RunSpecifiedBenchmarks();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    benchmark::Shutdown();
}
