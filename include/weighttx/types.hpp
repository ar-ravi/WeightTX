#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace weighttx {
enum class DType { bf16, f16, f32, f64, i32, u16 };
DType parse_dtype(std::string_view name);
std::string_view dtype_name(DType dtype);
std::size_t dtype_size(DType dtype);

struct TensorMeta {
    DType dtype;
    std::vector<std::size_t> shape;
    std::size_t offset;
    std::size_t nbytes;
};
struct TensorView {
    const TensorMeta& meta;
    std::span<const std::byte> bytes;
};
struct MutableTensorView {
    const TensorMeta& meta;
    std::span<std::byte> bytes;
};
struct PatchStats {
    std::size_t num_changed_elements{};
    std::size_t total_elements{};
    double l2_norm{};
    double linf_norm{};
    double max_rel_change{};
    std::vector<std::string> tensors_touched;
    std::string sha256_after;
};
}
