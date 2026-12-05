#pragma once

#include "weighttx/types.hpp"
#include <filesystem>

namespace weighttx {
struct Audit {
    std::size_t records{};
    std::size_t committed{};
    std::size_t rolled_back{};
    std::string head;
    std::string open_transaction;
    std::size_t complete_bytes{};
    bool incomplete_tail{};
};
Audit replay_audit(const std::filesystem::path& path);

class Wal {
public:
    explicit Wal(const std::filesystem::path& path);
    ~Wal();
    Wal(const Wal&) = delete;
    Wal& operator=(const Wal&) = delete;
    void append(std::string_view op, std::string_view tx, const PatchStats& stats = {},
                std::string_view snapshot = {});

private:
    int fd_{-1};
    std::size_t sequence_{};
    std::string head_;
};
}
