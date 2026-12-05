#include "weighttx/cow_store.hpp"
#include "weighttx/sha256.hpp"
#include "weighttx/tensor_ops.hpp"

#include <algorithm>
#include <cmath>
#include <fcntl.h>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <system_error>
#include <unistd.h>

namespace weighttx {
using Json = nlohmann::json;
namespace fs = std::filesystem;

std::span<std::byte> CowSafetensorsStore::Tensor::bytes() {
    if (mapping) return mapping->bytes().subspan(meta.offset, meta.nbytes);
    return owned;
}
std::span<const std::byte> CowSafetensorsStore::Tensor::bytes() const {
    if (mapping) return mapping->bytes().subspan(meta.offset, meta.nbytes);
    return owned;
}
CowSafetensorsStore::CowSafetensorsStore(const fs::path& checkpoint, const fs::path& wal_path, bool prefetch) {
    for (auto& [name, entry] : parse_checkpoint(checkpoint, prefetch))
        tensors_.emplace(name, Tensor{std::move(entry.first), std::move(entry.second), {}});
    if (!wal_path.empty()) wal_ = std::make_unique<Wal>(wal_path);
}

void CowSafetensorsStore::audit(std::string_view op, const PatchStats& stats, std::string_view snapshot) {
    if (wal_) wal_->append(op, tx_, stats, snapshot);
}
void CowSafetensorsStore::record_patch(const std::string& name) {
    if (!wal_) return;
    PatchStats stats;
    stats.tensors_touched.push_back(name);
    audit("PATCH", stats);
}
void CowSafetensorsStore::clone_tensor(const std::string& source, const std::string& destination, bool replace) {
    if (in_transaction() || base_.contains(destination) || source == destination ||
        (!replace && tensors_.contains(destination)) || destination.empty() || destination == "__metadata__")
        throw std::invalid_argument("cannot clone to this tensor name or during a transaction");
    const auto view = read_tensor(source);
    auto meta = view.meta;
    meta.offset = 0;
    PatchStats stats;
    stats.tensors_touched.push_back(destination);
    Sha256 hash;
    hash.update(view.bytes);
    stats.sha256_after = hash.finish();
    Tensor clone{nullptr, std::move(meta), Bytes(view.bytes.begin(), view.bytes.end())};
    auto existing = tensors_.extract(destination);
    const bool already_dirty = dirty_.contains(destination);
    try {
        tensors_.emplace(destination, std::move(clone));
        dirty_.insert(destination);
        audit("CLONE", stats);
    } catch (...) {
        if (!already_dirty) dirty_.erase(destination);
        tensors_.erase(destination);
        if (!existing.empty()) tensors_.insert(std::move(existing));
        throw;
    }
}
void CowSafetensorsStore::begin_tx(std::string id) {
    if (in_transaction() || id.empty()) throw std::invalid_argument("invalid or nested transaction");
    auto pending = dirty_;
    if (wal_) wal_->append("TX_BEGIN", id);
    tx_.swap(id);
    dirty_before_tx_.swap(pending);
}
TensorView CowSafetensorsStore::read_tensor(const std::string& name) const {
    const auto& tensor = tensors_.at(name);
    return {tensor.meta, tensor.bytes()};
}
MutableTensorView CowSafetensorsStore::mutable_tensor(const std::string& name) {
    if (!in_transaction()) throw std::logic_error("mutation requires an active transaction");
    auto& tensor = tensors_.at(name);
    const auto bytes = tensor.bytes();
    if (!base_.contains(name)) base_.emplace(name, Bytes(bytes.begin(), bytes.end()));
    if (!undo_.contains(name)) undo_.emplace(name, Bytes(bytes.begin(), bytes.end()));
    dirty_.insert(name);
    return {tensor.meta, bytes};
}
void CowSafetensorsStore::write_tensor_bytes(const std::string& name, std::span<const std::byte> bytes) {
    if (bytes.size() != read_tensor(name).bytes.size()) throw std::invalid_argument("tensor byte count mismatch");
    std::ranges::copy(bytes, mutable_tensor(name).bytes.begin());
    record_patch(name);
}
void CowSafetensorsStore::row_add_scaled(const std::string& name, std::size_t row, std::span<const double> v, double scale) {
    row_add(mutable_tensor(name), row, v, scale);
    record_patch(name);
}
void CowSafetensorsStore::rank1_update(const std::string& name, std::span<const double> u,
                                      std::span<const double> v, double alpha) {
    rank1_add(mutable_tensor(name), u, v, alpha);
    record_patch(name);
}
void CowSafetensorsStore::apply_submatrix_patch(const std::string& name, std::span<const std::size_t> rows,
                                               std::span<const std::size_t> cols, std::span<const double> delta) {
    submatrix_add(mutable_tensor(name), rows, cols, delta);
    record_patch(name);
}
std::size_t CowSafetensorsStore::parameter_count() const {
    std::size_t result = 0;
    for (const auto& [name, tensor] : tensors_) result += tensor.meta.nbytes / dtype_size(tensor.meta.dtype);
    return result;
}
PatchStats CowSafetensorsStore::summarize(const Patch& baseline, const std::set<std::string>& names) const {
    PatchStats result;
    result.total_elements = parameter_count();
    Sha256 hash;
    for (const auto& name : names) {
        const auto view = read_tensor(name);
        const auto stats = diff_stats(baseline.at(name), view.bytes, view.meta.dtype);
        if (!stats.num_changed_elements) continue;
        result.tensors_touched.push_back(name);
        result.num_changed_elements += stats.num_changed_elements;
        result.l2_norm = std::hypot(result.l2_norm, stats.l2_norm);
        result.linf_norm = std::max(result.linf_norm, stats.linf_norm);
        result.max_rel_change = std::max(result.max_rel_change, stats.max_rel_change);
        hash.update(std::to_string(name.size()) + ":" + name + ":" + std::to_string(view.bytes.size()) + ":");
        hash.update(view.bytes);
    }
    result.sha256_after = hash.finish();
    return result;
}
PatchStats CowSafetensorsStore::candidate_stats() const {
    if (in_transaction()) throw std::logic_error("candidate stats require committed weights");
    return summarize(base_, modified_);
}
PatchStats CowSafetensorsStore::pending_stats() const {
    if (!in_transaction()) throw std::logic_error("pending stats require an active transaction");
    std::set<std::string> touched;
    for (const auto& [name, _] : undo_) touched.insert(name);
    return summarize(undo_, touched);
}
PatchStats CowSafetensorsStore::commit() {
    if (!in_transaction()) throw std::logic_error("no active transaction");
    auto next = modified_;
    std::set<std::string> touched;
    for (const auto& [name, bytes] : undo_) {
        touched.insert(name);
        if (std::ranges::equal(base_.at(name), read_tensor(name).bytes)) next.erase(name);
        else next.insert(name);
    }
    auto stats = summarize(undo_, touched);
    audit("TX_COMMIT", stats);
    modified_.swap(next);
    undo_.clear();
    dirty_before_tx_.clear();
    tx_.clear();
    return stats;
}
std::vector<std::string> CowSafetensorsStore::rollback() {
    if (!in_transaction()) throw std::logic_error("no active transaction");
    PatchStats stats;
    for (const auto& [name, bytes] : undo_) stats.tensors_touched.push_back(name);
    audit("TX_ROLLBACK", stats);
    for (const auto& [name, bytes] : undo_) std::ranges::copy(bytes, tensors_.at(name).bytes().begin());
    dirty_.swap(dirty_before_tx_);
    dirty_before_tx_.clear();
    undo_.clear();
    tx_.clear();
    return stats.tensors_touched;
}
void CowSafetensorsStore::save_candidate(const std::string& id) {
    if (in_transaction() || id.empty() || snapshots_.contains(id)) throw std::invalid_argument("invalid candidate name or state");
    Patch candidate;
    for (const auto& name : modified_) {
        const auto bytes = read_tensor(name).bytes;
        candidate.emplace(name, Bytes(bytes.begin(), bytes.end()));
    }
    auto entry = snapshots_.emplace(id, std::move(candidate)).first;
    try {
        audit("SNAPSHOT_SAVE", {}, id);
    } catch (...) {
        snapshots_.erase(entry);
        throw;
    }
}
void CowSafetensorsStore::drop_candidate(const std::string& id) {
    if (in_transaction() || !snapshots_.contains(id)) throw std::invalid_argument("invalid candidate removal");
    audit("SNAPSHOT_DROP", {}, id);
    snapshots_.erase(id);
}
void CowSafetensorsStore::restore_candidate(const std::string& id) {
    if (in_transaction()) throw std::logic_error("cannot restore during an active transaction");
    const auto& target = snapshots_.at(id);
    auto touched = modified_;
    std::set<std::string> next;
    for (const auto& [name, _] : target) {
        touched.insert(name);
        next.insert(name);
    }
    auto pending = dirty_;
    pending.insert(touched.begin(), touched.end());
    PatchStats stats;
    stats.tensors_touched.assign(touched.begin(), touched.end());
    audit("SNAPSHOT_RESTORE", stats, id);
    for (const auto& name : touched) {
        const auto& bytes = target.contains(name) ? target.at(name) : base_.at(name);
        std::ranges::copy(bytes, tensors_.at(name).bytes().begin());
    }
    modified_.swap(next);
    dirty_.swap(pending);
}
std::vector<std::string> CowSafetensorsStore::dirty_tensors() const { return {dirty_.begin(), dirty_.end()}; }
std::vector<std::string> CowSafetensorsStore::tensor_names() const {
    std::vector<std::string> names;
    names.reserve(tensors_.size());
    for (const auto& [name, _] : tensors_) names.push_back(name);
    return names;
}
void CowSafetensorsStore::export_safetensors(const fs::path& path) const {
    if (in_transaction()) throw std::logic_error("export requires committed weights");
    Json header = Json::object();
    std::vector<const Tensor*> ordered;
    for (const auto& [name, tensor] : tensors_) ordered.push_back(&tensor);
    std::ranges::stable_sort(ordered, [](const Tensor* a, const Tensor* b) {
        return dtype_size(a->meta.dtype) > dtype_size(b->meta.dtype);
    });
    std::map<const Tensor*, std::string> names;
    for (const auto& [name, tensor] : tensors_) names.emplace(&tensor, name);
    std::size_t offset = 0;
    for (const auto* tensor : ordered) {
        const auto next = offset + tensor->meta.nbytes;
        header[names.at(tensor)] = {{"dtype", dtype_name(tensor->meta.dtype)}, {"shape", tensor->meta.shape},
                                    {"data_offsets", {offset, next}}};
        offset = next;
    }
    auto json = header.dump();
    json.append((8 - json.size() % 8) % 8, ' ');
    if (json.size() > 100'000'000) throw std::runtime_error("export header too large");
    auto temporary = path.string() + ".XXXXXX";
    const int fd = mkstemp(temporary.data());
    if (fd < 0) throw std::system_error(errno, std::generic_category(), "create export file");
    auto emit = [&](const void* data, std::size_t n) {
        auto* p = static_cast<const char*>(data);
        while (n) {
            const auto count = write(fd, p, std::min<std::size_t>(n, 1U << 30));
            if (count < 0 && errno == EINTR) continue;
            if (count <= 0) throw std::system_error(errno, std::generic_category(), "write export");
            p += count;
            n -= static_cast<std::size_t>(count);
        }
    };
    try {
        unsigned char length[8]{};
        for (unsigned i = 0; i < 8; ++i) length[i] = static_cast<unsigned char>(std::uint64_t(json.size()) >> (8 * i));
        emit(length, 8);
        emit(json.data(), json.size());
        for (const auto* tensor : ordered) emit(tensor->bytes().data(), tensor->meta.nbytes);
        if (fsync(fd) || link(temporary.c_str(), path.c_str()))
            throw std::system_error(errno, std::generic_category(), "publish export");
    } catch (...) {
        close(fd);
        unlink(temporary.c_str());
        throw;
    }
    close(fd);
    unlink(temporary.c_str());
}
}
