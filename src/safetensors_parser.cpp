#include "weighttx/safetensors_parser.hpp"

#include <algorithm>
#include <array>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>

namespace weighttx {
using Json = nlohmann::json;
namespace fs = std::filesystem;
namespace {
constexpr std::array<std::string_view, 6> names{"BF16", "F16", "F32", "F64", "I32", "U16"};
constexpr std::array<std::size_t, 6> sizes{2, 2, 4, 8, 4, 2};

std::size_t size_field(const Json& value) {
    if (!value.is_number_unsigned())
        throw std::runtime_error("expected an unsigned safetensors integer");
    return value.get<std::size_t>();
}

TensorIndex parse_shard(const fs::path& path, bool prefetch) {
    auto mapping = std::make_shared<Mapping>(path, prefetch);
    const auto bytes = mapping->bytes();
    if (bytes.size() < 8) throw std::runtime_error("missing safetensors header length");
    std::uint64_t length = 0;
    for (unsigned i = 0; i < 8; ++i)
        length |= std::uint64_t(std::to_integer<unsigned char>(bytes[i])) << (8 * i);
    if (!length || length > 100'000'000 || length > bytes.size() - 8)
        throw std::runtime_error("invalid safetensors header length");

    std::vector<std::string> keys;
    const auto* header = reinterpret_cast<const char*>(bytes.data() + 8);
    const auto json = Json::parse(header, header + length,
        [&keys](int depth, Json::parse_event_t event, Json& value) {
            if (depth == 1 && event == Json::parse_event_t::key)
                keys.push_back(value.get<std::string>());
            return true;
        });
    if (!json.is_object() || keys.size() != json.size())
        throw std::runtime_error("invalid or duplicate safetensors header entries");

    const auto data_base = static_cast<std::size_t>(8 + length);
    TensorIndex result;
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    for (const auto& [name, value] : json.items()) {
        if (name == "__metadata__") continue;
        const auto dtype = parse_dtype(value.at("dtype").get<std::string>());
        const auto& dimensions = value.at("shape");
        const auto& offsets = value.at("data_offsets");
        if (!dimensions.is_array() || !offsets.is_array() || offsets.size() != 2)
            throw std::runtime_error("invalid shape or data offsets for " + name);
        std::vector<std::size_t> shape;
        for (const auto& dimension : dimensions) shape.push_back(size_field(dimension));
        auto expected = dtype_size(dtype);
        if (std::ranges::find(shape, 0) != shape.end()) expected = 0;
        else {
            for (const auto dim : shape) {
                if (dim > std::numeric_limits<std::size_t>::max() / expected)
                    throw std::runtime_error("tensor size overflow for " + name);
                expected *= dim;
            }
        }
        const auto first = size_field(offsets[0]);
        const auto last = size_field(offsets[1]);
        if (first > last || last > bytes.size() - data_base || last - first != expected)
            throw std::runtime_error("invalid data range for " + name);
        if (expected) spans.emplace_back(first, last);
        result.emplace(name, std::pair{mapping, TensorMeta{dtype, std::move(shape), data_base + first, expected}});
    }
    std::ranges::sort(spans);
    std::size_t end = 0;
    for (const auto& [first, last] : spans) {
        if (first != end) throw std::runtime_error("overlapping tensor ranges or gap in data");
        end = last;
    }
    if (end != bytes.size() - data_base) throw std::runtime_error("unexpected trailing checkpoint bytes");
    return result;
}
}

DType parse_dtype(std::string_view name) {
    const auto position = std::ranges::find(names, name);
    if (position == names.end()) throw std::runtime_error("unsupported dtype: " + std::string(name));
    return static_cast<DType>(position - names.begin());
}
std::string_view dtype_name(DType dtype) { return names.at(static_cast<std::size_t>(dtype)); }
std::size_t dtype_size(DType dtype) { return sizes.at(static_cast<std::size_t>(dtype)); }

Mapping::Mapping(const fs::path& path, bool prefetch) {
    const auto fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::system_error(errno, std::generic_category(), path.string());
    struct stat info{};
    if (fstat(fd, &info) || !S_ISREG(info.st_mode) || info.st_size <= 0) {
        close(fd);
        throw std::runtime_error("empty or unreadable checkpoint: " + path.string());
    }
    size_ = static_cast<std::size_t>(info.st_size);
    auto* mapped = mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    const auto error = errno;
    close(fd);
    if (mapped == MAP_FAILED) throw std::system_error(error, std::generic_category(), "mmap");
    data_ = static_cast<std::byte*>(mapped);
    if (prefetch) (void)madvise(data_, size_, MADV_WILLNEED);
}
Mapping::~Mapping() { if (data_) munmap(data_, size_); }

TensorIndex parse_checkpoint(const fs::path& input, bool prefetch) {
    auto path = input;
    if (fs::is_directory(path)) {
        const auto index = path / "model.safetensors.index.json";
        path = fs::exists(index) ? index : path / "model.safetensors";
    }
    if (!path.filename().string().ends_with(".index.json")) return parse_shard(path, prefetch);

    std::ifstream file(path);
    auto index = Json::parse(file);
    const auto& weight_map = index.at("weight_map");
    if (!weight_map.is_object()) throw std::runtime_error("invalid weight_map");
    std::map<std::string, TensorIndex> shards;
    TensorIndex result;
    for (const auto& [name, value] : weight_map.items()) {
        const auto shard = value.get<std::string>();
        if (fs::path(shard).filename() != shard || !shard.ends_with(".safetensors"))
            throw std::runtime_error("invalid shard filename");
        if (!shards.contains(shard)) shards.emplace(shard, parse_shard(path.parent_path() / shard, prefetch));
        result.emplace(name, shards.at(shard).at(name));
    }
    return result;
}
}
