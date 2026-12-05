#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#ifdef __APPLE__
#include <CommonCrypto/CommonDigest.h>
#else
#include <openssl/evp.h>
#include <memory>
#endif

namespace weighttx {
class Sha256 {
public:
#ifdef __APPLE__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    Sha256() { CC_SHA256_Init(&context_); }
    void update(std::span<const std::byte> bytes) {
        while (!bytes.empty()) {
            const auto count = std::min<std::size_t>(bytes.size(), 1U << 30);
            CC_SHA256_Update(&context_, bytes.data(), static_cast<CC_LONG>(count));
            bytes = bytes.subspan(count);
        }
    }
#else
    Sha256() : context_(EVP_MD_CTX_new(), EVP_MD_CTX_free) {
        if (!context_ || EVP_DigestInit_ex(context_.get(), EVP_sha256(), nullptr) != 1)
            throw std::runtime_error("SHA-256 initialization failed");
    }
    void update(std::span<const std::byte> bytes) {
        if (EVP_DigestUpdate(context_.get(), bytes.data(), bytes.size()) != 1)
            throw std::runtime_error("SHA-256 update failed");
    }
#endif
    void update(std::string_view value) { update(std::as_bytes(std::span(value))); }
    std::string finish() {
        std::array<unsigned char, 32> bytes{};
#ifdef __APPLE__
        CC_SHA256_Final(bytes.data(), &context_);
#else
        if (EVP_DigestFinal_ex(context_.get(), bytes.data(), nullptr) != 1)
            throw std::runtime_error("SHA-256 finalization failed");
#endif
        constexpr std::string_view hex = "0123456789abcdef";
        std::string result;
        result.reserve(64);
        for (auto byte : bytes) {
            result += hex[byte >> 4];
            result += hex[byte & 15];
        }
        return result;
    }
private:
#ifdef __APPLE__
    CC_SHA256_CTX context_{};
#pragma clang diagnostic pop
#else
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> context_;
#endif
};
inline std::string sha256(std::string_view value) {
    Sha256 hash;
    hash.update(value);
    return hash.finish();
}
}
