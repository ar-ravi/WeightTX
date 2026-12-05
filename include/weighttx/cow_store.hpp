#pragma once

#include "weighttx/safetensors_parser.hpp"
#include "weighttx/wal.hpp"
#include <set>

namespace weighttx {
class CowSafetensorsStore {
public:
    explicit CowSafetensorsStore(const std::filesystem::path& checkpoint,
                                 const std::filesystem::path& wal_path = {}, bool prefetch = false);
    void clone_tensor(const std::string& source, const std::string& destination, bool replace = false);
    void begin_tx(std::string id);
    PatchStats commit();
    std::vector<std::string> rollback();
    TensorView read_tensor(const std::string& name) const;
    MutableTensorView mutable_tensor(const std::string& name);
    void write_tensor_bytes(const std::string& name, std::span<const std::byte> bytes);
    void row_add_scaled(const std::string& name, std::size_t row, std::span<const double> v, double scale);
    void rank1_update(const std::string& name, std::span<const double> u, std::span<const double> v, double alpha);
    void apply_submatrix_patch(const std::string& name, std::span<const std::size_t> rows,
                               std::span<const std::size_t> cols, std::span<const double> delta);
    void save_candidate(const std::string& id);
    void drop_candidate(const std::string& id);
    void restore_candidate(const std::string& id);
    void export_safetensors(const std::filesystem::path& path) const;
    std::vector<std::string> tensor_names() const;
    std::vector<std::string> dirty_tensors() const;
    void clear_dirty() { dirty_.clear(); }
    bool in_transaction() const { return !tx_.empty(); }
    std::size_t parameter_count() const;
    PatchStats candidate_stats() const;
    PatchStats pending_stats() const;

private:
    using Bytes = std::vector<std::byte>;
    using Patch = std::map<std::string, Bytes>;
    struct Tensor {
        std::shared_ptr<Mapping> mapping;
        TensorMeta meta;
        Bytes owned;
        std::span<std::byte> bytes();
        std::span<const std::byte> bytes() const;
    };
    std::map<std::string, Tensor> tensors_;
    Patch base_;
    Patch undo_;
    std::map<std::string, Patch> snapshots_;
    std::set<std::string> modified_;
    std::set<std::string> dirty_;
    std::set<std::string> dirty_before_tx_;
    std::string tx_;
    std::unique_ptr<Wal> wal_;
    void audit(std::string_view op, const PatchStats& stats = {}, std::string_view snapshot = {});
    PatchStats summarize(const Patch& baseline, const std::set<std::string>& names) const;
    void record_patch(const std::string& name);
};
}
