#pragma once

#include "weighttx/types.hpp"

namespace weighttx {
void row_add(MutableTensorView tensor, std::size_t row, std::span<const double> vector, double scale);
void rank1_add(MutableTensorView tensor, std::span<const double> u, std::span<const double> v, double alpha);
void submatrix_add(MutableTensorView tensor, std::span<const std::size_t> rows,
                   std::span<const std::size_t> cols, std::span<const double> delta);
PatchStats diff_stats(std::span<const std::byte> before, std::span<const std::byte> after, DType dtype);
double element(std::span<const std::byte> bytes, DType dtype, std::size_t index);
}
