#pragma once

#include "weighttx/types.hpp"
#include <filesystem>
#include <map>
#include <memory>

namespace weighttx {
class Mapping {
public:
    explicit Mapping(const std::filesystem::path& path, bool prefetch = false);
    ~Mapping();
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
    std::span<std::byte> bytes() const { return {data_, size_}; }

private:
    std::byte* data_{};
    std::size_t size_{};
};

using TensorIndex = std::map<std::string, std::pair<std::shared_ptr<Mapping>, TensorMeta>>;
TensorIndex parse_checkpoint(const std::filesystem::path& path, bool prefetch = false);
}
