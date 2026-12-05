#include "weighttx/wal.hpp"
#include "weighttx/sha256.hpp"

#include <chrono>
#include <fcntl.h>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <sys/file.h>
#include <sys/resource.h>
#include <system_error>
#include <unistd.h>
#ifdef __APPLE__
#include <mach/mach.h>
#endif

namespace weighttx {
using Json = nlohmann::json;
namespace {
std::size_t rss_bytes() {
#ifdef __APPLE__
    mach_task_basic_info_data_t info{};
    mach_msg_type_number_t size = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                  reinterpret_cast<task_info_t>(&info), &size) == KERN_SUCCESS)
        return info.resident_size;
#endif
    struct rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage)) return 0;
#ifdef __APPLE__
    return static_cast<std::size_t>(usage.ru_maxrss);
#else
    return static_cast<std::size_t>(usage.ru_maxrss) * 1024;
#endif
}
}

Audit replay_audit(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("could not read WAL");
    Audit audit;
    std::string line;
    while (std::getline(file, line)) {
        if (file.eof()) {
            audit.incomplete_tail = true;
            break;
        }
        const auto record = Json::parse(line);
        auto payload = record.at("payload");
        const auto hash = record.at("sha256").get<std::string>();
        if (payload.at("seq_id") != audit.records + 1 ||
            payload.at("previous_sha256") != audit.head || sha256(payload.dump()) != hash)
            throw std::runtime_error("WAL sequence or hash-chain mismatch");
        const auto op = payload.at("op").get<std::string>();
        const auto tx = payload.at("tx_id").get<std::string>();
        if (op == "TX_BEGIN") {
            if (tx.empty() || !audit.open_transaction.empty()) throw std::runtime_error("invalid WAL begin");
            audit.open_transaction = tx;
        } else if (op == "PATCH" || op == "TX_COMMIT" || op == "TX_ROLLBACK") {
            if (tx.empty() || tx != audit.open_transaction) throw std::runtime_error("invalid WAL transaction");
            if (op == "TX_COMMIT") ++audit.committed;
            if (op == "TX_ROLLBACK") ++audit.rolled_back;
            if (op != "PATCH") audit.open_transaction.clear();
        } else if (op != "SNAPSHOT_SAVE" && op != "SNAPSHOT_RESTORE" && op != "SNAPSHOT_DROP" && op != "CLONE") {
            throw std::runtime_error("unrecognized WAL operation");
        } else if (!audit.open_transaction.empty() || !tx.empty()) {
            throw std::runtime_error("WAL candidate operation during transaction");
        }
        audit.head = hash;
        ++audit.records;
        audit.complete_bytes += line.size() + 1;
    }
    if (file.bad()) throw std::runtime_error("could not read WAL");
    return audit;
}

Wal::Wal(const std::filesystem::path& path) {
    fd_ = open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
    if (fd_ < 0) throw std::system_error(errno, std::generic_category(), "open WAL");
    try {
        if (flock(fd_, LOCK_EX | LOCK_NB)) throw std::system_error(errno, std::generic_category(), "lock WAL");
        const auto audit = replay_audit(path);
        head_ = audit.head;
        sequence_ = audit.records;
        if (audit.incomplete_tail && ftruncate(fd_, static_cast<off_t>(audit.complete_bytes)))
            throw std::system_error(errno, std::generic_category(), "truncate torn WAL record");
        if (!audit.open_transaction.empty()) append("TX_ROLLBACK", audit.open_transaction);
    } catch (...) {
        close(fd_);
        throw;
    }
}
Wal::~Wal() { close(fd_); }

void Wal::append(std::string_view op, std::string_view tx, const PatchStats& stats, std::string_view snapshot) {
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    const Json payload{
        {"seq_id", sequence_ + 1}, {"previous_sha256", head_},
        {"timestamp_ns", std::chrono::duration_cast<std::chrono::nanoseconds>(now).count()},
        {"op", op}, {"tx_id", tx}, {"snapshot", snapshot},
        {"tensors_touched", stats.tensors_touched}, {"sha256_after", stats.sha256_after},
        {"patch_stats", {{"num_changed_elements", stats.num_changed_elements}, {"total_elements", stats.total_elements},
                         {"l2_norm", stats.l2_norm}, {"linf_norm", stats.linf_norm}, {"max_rel_change", stats.max_rel_change}}},
        {"rss_bytes", rss_bytes()}};
    auto hash = sha256(payload.dump());
    const auto line = Json{{"payload", payload}, {"sha256", hash}}.dump() + '\n';
    const auto offset = lseek(fd_, 0, SEEK_END);
    if (offset < 0) throw std::system_error(errno, std::generic_category(), "WAL offset");
    try {
        for (std::size_t written = 0; written < line.size();) {
            const auto count = write(fd_, line.data() + written, line.size() - written);
            if (count < 0 && errno == EINTR) continue;
            if (count <= 0) throw std::system_error(errno, std::generic_category(), "append WAL");
            written += static_cast<std::size_t>(count);
        }
        if ((op == "TX_COMMIT" || op == "TX_ROLLBACK") && fsync(fd_))
            throw std::system_error(errno, std::generic_category(), "sync WAL");
    } catch (...) {
        (void)ftruncate(fd_, offset);
        throw;
    }
    head_.swap(hash);
    ++sequence_;
}
}
