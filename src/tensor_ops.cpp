#include "weighttx/tensor_ops.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>

namespace weighttx {
namespace {
template<typename T> T load(std::span<const std::byte> bytes, std::size_t i) {
    T value;
    std::memcpy(&value, bytes.data() + i * sizeof(T), sizeof(T));
    return value;
}
template<typename T> void put(std::span<std::byte> bytes, std::size_t i, T value) {
    std::memcpy(bytes.data() + i * sizeof(T), &value, sizeof(T));
}

std::uint16_t encode_bf16(float value) {
    auto bits = std::bit_cast<std::uint32_t>(value);
    if (std::isnan(value)) return static_cast<std::uint16_t>((bits >> 16) | 0x40);
    return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

void add(MutableTensorView tensor, std::size_t i, double delta) {
    if (delta == 0) return;
    const auto candidate = element(tensor.bytes, tensor.meta.dtype, i) + delta;
    switch (tensor.meta.dtype) {
        case DType::bf16: put(tensor.bytes, i, encode_bf16(static_cast<float>(candidate))); break;
        case DType::f16: put(tensor.bytes, i, static_cast<_Float16>(candidate)); break;
        case DType::f32: put(tensor.bytes, i, static_cast<float>(candidate)); break;
        case DType::f64: put(tensor.bytes, i, candidate); break;
        default: throw std::invalid_argument("edit operators require floating point weights");
    }
}

void check_matrix(MutableTensorView tensor) {
    if (tensor.meta.shape.size() != 2 || tensor.meta.dtype == DType::i32 || tensor.meta.dtype == DType::u16)
        throw std::invalid_argument("edit requires a floating point matrix");
}
void check_values(std::span<const double> values, double scale) {
    if (!std::isfinite(scale) || !std::ranges::all_of(values, [](double value) { return std::isfinite(value); }))
        throw std::invalid_argument("edit requires finite inputs");
}
}

double element(std::span<const std::byte> bytes, DType dtype, std::size_t i) {
    if (i >= bytes.size() / dtype_size(dtype)) throw std::out_of_range("tensor element");
    switch (dtype) {
        case DType::bf16:
            return std::bit_cast<float>(static_cast<std::uint32_t>(load<std::uint16_t>(bytes, i)) << 16);
        case DType::f16: return load<_Float16>(bytes, i);
        case DType::f32: return load<float>(bytes, i);
        case DType::f64: return load<double>(bytes, i);
        case DType::i32: return load<std::int32_t>(bytes, i);
        case DType::u16: return load<std::uint16_t>(bytes, i);
    }
    throw std::invalid_argument("invalid dtype");
}

void row_add(MutableTensorView tensor, std::size_t row, std::span<const double> vector, double scale) {
    check_matrix(tensor);
    const auto width = tensor.meta.shape[1];
    if (row >= tensor.meta.shape[0] || vector.size() != width) throw std::invalid_argument("row shape mismatch");
    check_values(vector, scale);
    for (std::size_t col = 0; col < width; ++col) add(tensor, row * width + col, scale * vector[col]);
}

void rank1_add(MutableTensorView tensor, std::span<const double> u, std::span<const double> v, double alpha) {
    check_matrix(tensor);
    if (u.size() != tensor.meta.shape[0] || v.size() != tensor.meta.shape[1])
        throw std::invalid_argument("rank-one patch shape mismatch");
    check_values(u, alpha);
    check_values(v, alpha);
    for (std::size_t i = 0; i < u.size(); ++i)
        for (std::size_t j = 0; j < v.size(); ++j) add(tensor, i * v.size() + j, alpha * u[i] * v[j]);
}

void submatrix_add(MutableTensorView tensor, std::span<const std::size_t> rows,
                   std::span<const std::size_t> cols, std::span<const double> delta) {
    check_matrix(tensor);
    const auto width = tensor.meta.shape[1];
    if (std::set(rows.begin(), rows.end()).size() != rows.size() ||
        std::set(cols.begin(), cols.end()).size() != cols.size() ||
        std::ranges::any_of(rows, [&](auto index) { return index >= tensor.meta.shape[0]; }) ||
        std::ranges::any_of(cols, [&](auto index) { return index >= width; }) ||
        (!rows.empty() && cols.size() > delta.size() / rows.size()) ||
        delta.size() != rows.size() * cols.size())
        throw std::invalid_argument("invalid submatrix indices or delta shape");
    check_values(delta, 1);
    for (std::size_t i = 0; i < rows.size(); ++i)
        for (std::size_t j = 0; j < cols.size(); ++j) add(tensor, rows[i] * width + cols[j], delta[i * cols.size() + j]);
}

PatchStats diff_stats(std::span<const std::byte> before, std::span<const std::byte> after, DType dtype) {
    const auto width = dtype_size(dtype);
    if (before.size() != after.size() || before.size() % width) throw std::invalid_argument("diff size mismatch");
    PatchStats stats;
    stats.total_elements = before.size() / width;
    double squares = 0;
    for (std::size_t i = 0; i < stats.total_elements; ++i) {
        if (std::memcmp(before.data() + i * width, after.data() + i * width, width) == 0) continue;
        ++stats.num_changed_elements;
        const auto previous = element(before, dtype, i);
        const auto current = element(after, dtype, i);
        const auto magnitude = previous == current ? 0.0 : std::abs(current - previous);
        if (!std::isfinite(magnitude)) throw std::domain_error("patch changed a non-finite weight");
        squares += magnitude * magnitude;
        stats.linf_norm = std::max(stats.linf_norm, magnitude);
        stats.max_rel_change = std::max(stats.max_rel_change, magnitude / std::max(std::abs(previous), 1e-12));
    }
    stats.l2_norm = std::sqrt(squares);
    return stats;
}
}
