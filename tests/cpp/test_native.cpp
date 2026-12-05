#include "weighttx/cow_store.hpp"
#include "weighttx/sha256.hpp"
#include "weighttx/tensor_ops.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <sys/wait.h>
#include <unistd.h>
#ifdef WEIGHTTX_WITH_GTEST
#include <gtest/gtest.h>
#endif

namespace {
using namespace weighttx;
using Json = nlohmann::json;
namespace fs = std::filesystem;

void check(bool condition, const char* detail) {
    if (!condition) throw std::runtime_error(detail);
}
template<class F> void rejects(F&& fn) {
    try { fn(); } catch (const std::exception&) { return; }
    throw std::runtime_error("expected malformed input to be rejected");
}

struct Temp {
    fs::path path;
    Temp() {
        auto name = (fs::temp_directory_path() / "weighttx-test-XXXXXX").string();
        if (!mkdtemp(name.data())) throw std::runtime_error("mkdtemp failed");
        path = name;
    }
    ~Temp() { std::error_code error; fs::remove_all(path, error); }
};

void write_checkpoint(const fs::path& path, const Json& entries, std::string bytes) {
    auto header = entries.dump();
    header.append((8 - header.size() % 8) % 8, ' ');
    std::ofstream out(path, std::ios::binary);
    for (int i = 0; i < 8; ++i) out.put(static_cast<char>(std::uint64_t(header.size()) >> (8 * i)));
    out << header << bytes;
}
void fixture(const fs::path& path) {
    write_checkpoint(path, {
        {"f32", {{"dtype", "F32"}, {"shape", {2, 2}}, {"data_offsets", {0, 16}}}},
        {"bf", {{"dtype", "BF16"}, {"shape", {2, 2}}, {"data_offsets", {16, 24}}}},
        {"f16", {{"dtype", "F16"}, {"shape", {2, 2}}, {"data_offsets", {24, 32}}}},
    }, std::string(32, '\0'));
}

std::string bytes(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}
double at(const CowSafetensorsStore& store, const std::string& name, std::size_t index) {
    const auto value = store.read_tensor(name);
    return element(value.bytes, value.meta.dtype, index);
}

void parser() {
    Temp dir;
    const auto path = dir.path / "a.safetensors";
    fixture(path);
    write_checkpoint(dir.path / "b.safetensors", {
        {"last", {{"dtype", "U16"}, {"shape", {2}}, {"data_offsets", {0, 4}}}},
    }, std::string(4, '\0'));
    std::ofstream(dir.path / "model.safetensors.index.json")
        << R"({"weight_map":{"bf":"a.safetensors","f16":"a.safetensors","f32":"a.safetensors","last":"b.safetensors"}})";
    const auto index = parse_checkpoint(dir.path);
    check(index.size() == 4 && index.at("bf").first == index.at("f32").first,
          "shared shard mapping was not reused");
    check(index.at("last").second.nbytes == 4, "wrong shard byte count");
    for (const auto& [shape, offsets] : std::vector<std::pair<Json, Json>>{
             {{2, 2}, {0, 7}}, {{2, 2}, {8, 0}}, {{-2, 2}, {0, 8}},
             {{2, 2}, {0, 10}}, {{UINT64_MAX, 256}, {0, 8}}}) {
        write_checkpoint(path, {{"bad", {{"dtype", "BF16"}, {"shape", shape}, {"data_offsets", offsets}}}},
                         std::string(8, '\0'));
        rejects([&] { parse_checkpoint(path); });
    }
    std::ofstream(path, std::ios::binary | std::ios::trunc) << "short";
    rejects([&] { parse_checkpoint(path); });
    write_checkpoint(path, {
        {"left", {{"dtype", "BF16"}, {"shape", {2}}, {"data_offsets", {0, 4}}}},
        {"right", {{"dtype", "BF16"}, {"shape", {3}}, {"data_offsets", {2, 8}}}},
    }, std::string(8, '\0'));
    rejects([&] { parse_checkpoint(path); });
}

void cow_transactions() {
    Temp dir;
    const auto source = dir.path / "model.safetensors";
    fixture(source);
    const auto original = sha256(bytes(source));
    CowSafetensorsStore store(source);
    const std::array vector{2.0, 4.0};
    store.begin_tx("rollback");
    for (auto name : {"bf", "f16", "f32"}) store.row_add_scaled(name, 1, vector, 1);
    check(sha256(bytes(source)) == original, "copy-on-write changed disk bytes");
    check(at(store, "bf", 3) == 4, "row patch not visible");
    store.rollback();
    check(store.dirty_tensors().empty(), "rollback must clear transaction dirties");
    for (auto name : {"bf", "f16", "f32"})
        check(std::ranges::all_of(store.read_tensor(name).bytes, [](auto byte) { return byte == std::byte{0}; }),
              "rollback did not restore exact bytes");

    store.clone_tensor("bf", "head");
    store.clear_dirty();
    store.save_candidate("base");
    for (const auto& [id, tensor] : std::array{
             std::pair{"a", "head"}, std::pair{"b", "f16"}, std::pair{"c", "f32"}}) {
        store.restore_candidate("base");
        store.begin_tx(id);
        store.row_add_scaled(tensor, 0, vector, 1);
        const auto stats = store.commit();
        check(stats.num_changed_elements == 2 && stats.linf_norm == 4 && stats.sha256_after.size() == 64,
              "wrong patch statistics");
        store.save_candidate(id);
        store.clear_dirty();
    }
    for (const auto& [id, dirty] : std::vector<std::pair<std::string, std::vector<std::string>>>{
             {"a", {"f32", "head"}}, {"b", {"f16", "head"}},
             {"c", {"f16", "f32"}}, {"a", {"f32", "head"}}}) {
        store.restore_candidate(id);
        check(store.dirty_tensors() == dirty, "wrong candidate dirty union");
        const std::string previous = id == "a" ? "head" : id == "b" ? "f16" : "f32";
        for (const auto name : {"head", "f16", "f32"})
            check(at(store, name, 1) == (name == previous ? 4 : 0), "wrong candidate bytes");
        check(at(store, "bf", 1) == 0, "clone polluted input embedding");
        store.clear_dirty();
    }

    const auto output = dir.path / "export.safetensors";
    store.export_safetensors(output);
    CowSafetensorsStore exported(output);
    check(at(exported, "head", 1) == 4 && at(exported, "bf", 1) == 0, "bad export");
    rejects([&] { store.export_safetensors(source); });
    check(sha256(bytes(source)) == original, "export overwrote source");
}

void tensor_ops() {
    Temp dir;
    const auto path = dir.path / "model.safetensors";
    fixture(path);
    CowSafetensorsStore store(path);
    const std::array value_one{1.0, 1.0};
    const std::array increments{1.0 / 256, 3.0 / 256};
    store.begin_tx("kernels");
    store.row_add_scaled("bf", 0, value_one, 1);
    store.row_add_scaled("bf", 0, increments, 1);
    check(at(store, "bf", 0) == 1 && at(store, "bf", 1) == 1 + 2.0 / 128, "wrong BF16 ties-to-even");
    const std::array u{1.0, 2.0};
    const std::array v{3.0, 4.0};
    store.rank1_update("f32", u, v, 0.5);
    const std::array<std::size_t, 1> row{1}, col{0};
    const std::array delta{7.0};
    store.apply_submatrix_patch("f32", row, col, delta);
    check(at(store, "f32", 0) == 1.5 && at(store, "f32", 2) == 10, "wrong patch arithmetic");
    rejects([&] { store.row_add_scaled("f32", 2, v, 1); });
    rejects([&] { store.begin_tx("nested"); });
    store.rollback();
}

void wal_recovery() {
    Temp dir;
    const auto checkpoint = dir.path / "model.safetensors";
    const auto log = dir.path / "wal.jsonl";
    fixture(checkpoint);
    {
        CowSafetensorsStore store(checkpoint, log);
        store.begin_tx("completed");
        store.row_add_scaled("bf", 0, std::array{1.0, 1.0}, 1);
        store.commit();
    }
    const auto child = fork();
    check(child >= 0, "could not fork audit test");
    if (!child) {
        CowSafetensorsStore store(checkpoint, log);
        store.begin_tx("abrupt");
        store.row_add_scaled("f16", 0, std::array{1.0, 1.0}, 1);
        std::ofstream(log, std::ios::app) << "{torn";
        _exit(0);
    }
    int status = 0;
    check(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0, "child failed");
    auto audit = replay_audit(log);
    check(audit.committed == 1 && audit.open_transaction == "abrupt" && audit.incomplete_tail, "audit lost abrupt transaction");
    {
        CowSafetensorsStore recovered(checkpoint, log);
        check(at(recovered, "f16", 0) == 0, "abrupt edit leaked into checkpoint");
    }
    audit = replay_audit(log);
    check(audit.rolled_back == 1 && audit.open_transaction.empty() && !audit.incomplete_tail, "recovery did not close audit");
    auto contents = bytes(log);
    contents.replace(contents.find("completed"), 9, "tampering");
    std::ofstream(log, std::ios::trunc) << contents;
    rejects([&] { replay_audit(log); });
}
}

#ifdef WEIGHTTX_WITH_GTEST
TEST(CheckpointParser, SingleShardedAndInvalid) { parser(); }
TEST(CowStore, DiskIsolationRollbackAndCandidates) { cow_transactions(); }
TEST(TensorOps, PrecisionAndSparseOperators) { tensor_ops(); }
TEST(WriteAheadLog, AbruptExitAndTamper) { wal_recovery(); }
#else
int main() {
    parser();
    cow_transactions();
    tensor_ops();
    wal_recovery();
    std::puts("4 native verification cases passed");
}
#endif
