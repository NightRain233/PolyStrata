#pragma once

#include <cstddef>
#include <cstdint>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::poly {

/// Temporary host buffer for large load/repack/dequant staging allocations.
///
/// On macOS 26/27, XZone malloc can retain freed magazine pages for allocations >= 256 KiB in
/// process `phys_footprint` after model load completes. Backing allocations >= 256 KiB with
/// anonymous `mmap` + `munmap` returns pages to XNU synchronously on release while keeping
/// smaller allocations on `std::vector` to avoid syscall overhead.
///
/// On non-Apple platforms this is a thin wrapper over `std::vector<T>`.
template <typename T>
class TempMmapBuf {
    static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>,
                  "TempMmapBuf requires a trivially copyable and destructible element type");

public:
    static constexpr size_t kMmapThresholdBytes = size_t(256) << 10;

    TempMmapBuf() noexcept = default;

    explicit TempMmapBuf(size_t count) { resize_discard(count); }

    ~TempMmapBuf() noexcept { release(); }

    TempMmapBuf(const TempMmapBuf&) = delete;
    TempMmapBuf& operator=(const TempMmapBuf&) = delete;

    TempMmapBuf(TempMmapBuf&& other) noexcept
        :
#if defined(__APPLE__)
          mmap_ptr_(std::exchange(other.mmap_ptr_, nullptr)),
          mmap_bytes_(std::exchange(other.mmap_bytes_, 0)),
          size_(std::exchange(other.size_, 0)),
#endif
          small_(std::move(other.small_)) {
    }

    TempMmapBuf& operator=(TempMmapBuf&& other) noexcept {
        if (this != &other) {
            release();
#if defined(__APPLE__)
            mmap_ptr_ = std::exchange(other.mmap_ptr_, nullptr);
            mmap_bytes_ = std::exchange(other.mmap_bytes_, 0);
            size_ = std::exchange(other.size_, 0);
#endif
            small_ = std::move(other.small_);
        }
        return *this;
    }

    /// Resizes the buffer to `count` elements, discarding any prior contents when growing or switching
    /// storage classes. Freshly mapped/allocated storage is zero-initialized.
    void resize_discard(size_t count) {
        if (count > SIZE_MAX / sizeof(T)) throw std::bad_alloc();
#if defined(__APPLE__)
        const size_t need_bytes = count * sizeof(T);
        if (mmap_ptr_ != nullptr) {
            if (need_bytes <= mmap_bytes_) {
                size_ = count;
                return;
            }
            unmap_only();
        }
        if (need_bytes >= kMmapThresholdBytes) {
            small_.clear();
            small_.shrink_to_fit();
            const size_t mapped = page_round_up(need_bytes);
            if (mapped == 0) throw std::bad_alloc();
            void* p = ::mmap(nullptr, mapped, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (p == MAP_FAILED) throw std::bad_alloc();
            mmap_ptr_ = static_cast<T*>(p);
            mmap_bytes_ = mapped;
            size_ = count;
            return;
        }
        small_.resize(count);
        size_ = count;
#else
        small_.resize(count);
#endif
    }

    void release() noexcept {
#if defined(__APPLE__)
        unmap_only();
        size_ = 0;
#endif
        small_.clear();
        small_.shrink_to_fit();
    }

    T* data() noexcept {
#if defined(__APPLE__)
        return mmap_ptr_ ? mmap_ptr_ : small_.data();
#else
        return small_.data();
#endif
    }

    const T* data() const noexcept {
#if defined(__APPLE__)
        return mmap_ptr_ ? mmap_ptr_ : small_.data();
#else
        return small_.data();
#endif
    }

    size_t size() const noexcept {
#if defined(__APPLE__)
        return size_;
#else
        return small_.size();
#endif
    }

    bool empty() const noexcept { return size() == 0; }

    T& operator[](size_t i) noexcept { return data()[i]; }
    const T& operator[](size_t i) const noexcept { return data()[i]; }

    T* begin() noexcept { return data(); }
    T* end() noexcept { return data() + size(); }
    const T* begin() const noexcept { return data(); }
    const T* end() const noexcept { return data() + size(); }

    bool is_mmap() const noexcept {
#if defined(__APPLE__)
        return mmap_ptr_ != nullptr;
#else
        return false;
#endif
    }

private:
#if defined(__APPLE__)
    static size_t page_round_up(size_t bytes) noexcept {
        static const size_t ps = []() noexcept -> size_t {
            const long v = ::sysconf(_SC_PAGESIZE);
            return (v > 0) ? size_t(v) : size_t(16384);
        }();
        const size_t rem = bytes % ps;
        if (rem == 0) return bytes;
        const size_t add = ps - rem;
        if (bytes > SIZE_MAX - add) return 0;
        return bytes + add;
    }

    void unmap_only() noexcept {
        if (mmap_ptr_ != nullptr) {
            (void) ::munmap(mmap_ptr_, mmap_bytes_);
            mmap_ptr_ = nullptr;
            mmap_bytes_ = 0;
        }
        size_ = 0;
    }

    T* mmap_ptr_ = nullptr;
    size_t mmap_bytes_ = 0;
    size_t size_ = 0;
#endif
    std::vector<T> small_;
};

}  // namespace strata::poly
