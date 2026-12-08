#pragma once

#include "carbide/types.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef CARBIDE_USE_SYCL
#include <sycl/sycl.hpp>
#endif

namespace carbide {

// ============================================================================
// Static VRAM Arena Allocator (Section 7.1)
// Pre-allocates all weights, paged KV-cache pools, and activation scratchpads
// at startup with 256-byte alignment. Zero allocations/frees during decode.
// ============================================================================
class StaticArena {
public:
    StaticArena() = default;
    ~StaticArena() { release(); }

    StaticArena(const StaticArena&) = delete;
    StaticArena& operator=(const StaticArena&) = delete;

    StaticArena(StaticArena&& other) noexcept
        : base_(other.base_), capacity_(other.capacity_), offset_(other.offset_)
#ifdef CARBIDE_USE_SYCL
        , queue_(other.queue_), is_device_(other.is_device_)
#endif
    {
        other.base_ = nullptr;
        other.capacity_ = 0;
        other.offset_ = 0;
    }

    void init_host(size_t capacity_bytes) {
        release();
        capacity_ = align_up(capacity_bytes, b60::ALIGN_BYTES);
        if (capacity_ == 0) return;
        void* ptr = nullptr;
        if (posix_memalign(&ptr, b60::ALIGN_BYTES, capacity_) != 0 || !ptr) {
            throw std::runtime_error("StaticArena: posix_memalign failed for " + std::to_string(capacity_) + " bytes");
        }
        std::memset(ptr, 0, capacity_);
        base_ = static_cast<uint8_t*>(ptr);
        offset_ = 0;
#ifdef CARBIDE_USE_SYCL
        is_device_ = false;
#endif
    }

#ifdef CARBIDE_USE_SYCL
    void init_device(sycl::queue& q, size_t capacity_bytes) {
        release();
        queue_ = &q;
        is_device_ = true;
        capacity_ = align_up(capacity_bytes, b60::ALIGN_BYTES);
        if (capacity_ == 0) return;
        base_ = static_cast<uint8_t*>(sycl::aligned_alloc_device(b60::ALIGN_BYTES, capacity_, q));
        if (!base_) {
            throw std::runtime_error("StaticArena: sycl::aligned_alloc_device failed for " + std::to_string(capacity_) + " bytes");
        }
        q.memset(base_, 0, capacity_).wait();
        offset_ = 0;
    }
#endif

    void release() {
        if (!base_) return;
#ifdef CARBIDE_USE_SYCL
        if (is_device_ && queue_) {
            sycl::free(base_, *queue_);
        } else {
            std::free(base_);
        }
#else
        std::free(base_);
#endif
        base_ = nullptr;
        capacity_ = 0;
        offset_ = 0;
    }

    template <typename T>
    T* alloc(size_t count, size_t alignment = b60::ALIGN_BYTES) {
        size_t bytes = count * sizeof(T);
        size_t aligned_off = align_up(offset_, alignment);
        if (aligned_off + bytes > capacity_) {
            throw std::runtime_error(
                "StaticArena out of memory: requested " + std::to_string(bytes) +
                " bytes at offset " + std::to_string(aligned_off) +
                " / capacity " + std::to_string(capacity_));
        }
        T* ptr = reinterpret_cast<T*>(base_ + aligned_off);
        offset_ = aligned_off + bytes;
        return ptr;
    }

    void reset() { offset_ = 0; }
    size_t used_bytes() const { return offset_; }
    size_t capacity_bytes() const { return capacity_; }
    uint8_t* base_ptr() const { return base_; }

    static constexpr size_t align_up(size_t v, size_t align) {
        return (v + align - 1) & ~(align - 1);
    }

private:
    uint8_t* base_     = nullptr;
    size_t   capacity_ = 0;
    size_t   offset_   = 0;
#ifdef CARBIDE_USE_SYCL
    sycl::queue* queue_ = nullptr;
    bool is_device_     = false;
#endif
};

} // namespace carbide
