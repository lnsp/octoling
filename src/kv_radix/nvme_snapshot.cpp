#include "octoling/radix_pool.hpp"

#include <cerrno>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace octoling {

namespace {

constexpr uint32_t kSnapshotMagic   = 0x58524C46u; // "FLRX"
constexpr uint32_t kSnapshotVersion = 1u;

struct alignas(8) RadixIndexDiskHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t kv_format;
    uint32_t precision_profile;
    uint64_t model_fingerprint;
    uint64_t node_count;
    uint64_t anchor_count;
    uint64_t block_k_bytes;
    uint64_t block_v_bytes;
    uint64_t block_scale_bytes;
    uint64_t kv_slab_file_bytes;
    uint64_t anchors_file_bytes;
    uint64_t records_crc64;
    uint64_t header_crc64; // CRC-64/XZ over header with this field zeroed
    uint64_t reserved[4];
};
static_assert(sizeof(RadixIndexDiskHeader) == 128);

struct alignas(8) RadixNodeDiskRecord {
    uint8_t  hash[32];
    uint8_t  parent_hash[32];
    int32_t  tokens[kKVPageTokens];
    uint32_t depth_blocks;
    int32_t  anchor_index; // -1 if no anchor attached
    uint64_t last_access_tick;
    uint64_t k_file_offset;       // 16 KiB-aligned offset in kv_slab.bin
    uint64_t v_file_offset;       // 16 KiB-aligned offset in kv_slab.bin
    uint64_t k_scale_file_offset; // Offset in kv_slab.bin (0 in BF16)
    uint64_t v_scale_file_offset; // Offset in kv_slab.bin (0 in BF16)
};
static_assert(sizeof(RadixNodeDiskRecord) == 368);

struct alignas(8) AnchorDiskRecord {
    uint8_t  node_hash[32];
    uint32_t seq_len;
    uint32_t swa_write_pos;
    uint32_t kv_format;
    uint32_t reserved0;
    uint64_t swa_k_offset;
    uint64_t swa_k_bytes;
    uint64_t swa_v_offset;
    uint64_t swa_v_bytes;
    uint64_t swa_ks_offset;
    uint64_t swa_ks_bytes;
    uint64_t swa_vs_offset;
    uint64_t swa_vs_bytes;
    uint64_t sconv_offset;
    uint64_t sconv_bytes;
    uint64_t attnres_offset;
    uint64_t attnres_bytes;
    uint64_t data_crc64;
};
static_assert(sizeof(AnchorDiskRecord) == 152);

class ScopedFd {
public:
    explicit ScopedFd(int fd = -1) noexcept : fd_(fd) {}
    ~ScopedFd() { close(); }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;

    [[nodiscard]] int get() const noexcept { return fd_; }
    [[nodiscard]] bool valid() const noexcept { return fd_ >= 0; }
    void close() noexcept {
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

private:
    int fd_ = -1;
};

void enable_nocache(int fd) noexcept {
#ifdef F_NOCACHE
    (void)::fcntl(fd, F_NOCACHE, 1);
#else
    (void)fd;
#endif
}

Status pwrite_all(int fd, const void* src, size_t len, uint64_t offset) {
    const auto* ptr = static_cast<const uint8_t*>(src);
    size_t written = 0;
    while (written < len) {
        const ssize_t n = ::pwrite(fd, ptr + written, len - written,
                                   static_cast<off_t>(offset + written));
        if (n < 0) {
            if (errno == EINTR) continue;
            return make_error(ErrorCode::IoError,
                              std::string("pwrite(F_NOCACHE) failed: ") + std::strerror(errno));
        }
        written += static_cast<size_t>(n);
    }
    return {};
}

Status pread_all(int fd, void* dst, size_t len, uint64_t offset) {
    auto* ptr = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < len) {
        const ssize_t n = ::pread(fd, ptr + got, len - got,
                                  static_cast<off_t>(offset + got));
        if (n < 0) {
            if (errno == EINTR) continue;
            return make_error(ErrorCode::IoError,
                              std::string("pread(F_NOCACHE) failed: ") + std::strerror(errno));
        }
        if (n == 0) {
            return make_error(ErrorCode::IoError, "Unexpected EOF during pread(F_NOCACHE)");
        }
        got += static_cast<size_t>(n);
    }
    return {};
}

uint64_t compute_header_crc(RadixIndexDiskHeader hdr) noexcept {
    hdr.header_crc64 = 0;
    return compute_crc64_xz(std::span<const uint8_t>(
        reinterpret_cast<const uint8_t*>(&hdr), sizeof(hdr)));
}

// Coalesced DMA load descriptor (merges adjacent file & buffer offsets for peak NVMe throughput)
struct DmaSpan {
    uint64_t file_offset = 0;
    size_t   dst_offset  = 0;
    size_t   bytes       = 0;
};

void append_coalesced_span(std::vector<DmaSpan>& spans,
                           uint64_t file_off,
                           size_t dst_off,
                           size_t bytes)
{
    if (bytes == 0) return;
    if (!spans.empty()) {
        DmaSpan& last = spans.back();
        if (last.file_offset + last.bytes == file_off &&
            last.dst_offset + last.bytes == dst_off) {
            last.bytes += bytes;
            return;
        }
    }
    spans.push_back(DmaSpan{file_off, dst_off, bytes});
}

} // namespace

// =============================================================================
// NvmeSnapshotStore
// =============================================================================

NvmeSnapshotStore::NvmeSnapshotStore(std::filesystem::path snapshot_dir)
    : snapshot_dir_(std::move(snapshot_dir))
{}

NvmeSnapshotStore::~NvmeSnapshotStore() {
    {
        std::lock_guard<std::mutex> lock(worker_mu_);
        stopping_ = true;
    }
    worker_cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
}

void NvmeSnapshotStore::start_worker_if_needed() {
    std::lock_guard<std::mutex> lock(worker_mu_);
    if (!worker_started_) {
        worker_started_ = true;
        worker_ = std::thread([this]() { worker_loop(); });
    }
}

void NvmeSnapshotStore::worker_loop() {
    for (;;) {
        std::function<void()> task;
        {
            std::unique_lock<std::mutex> lock(worker_mu_);
            worker_cv_.wait(lock, [this]() { return stopping_ || !tasks_.empty(); });
            if (stopping_ && tasks_.empty()) {
                return;
            }
            task = std::move(tasks_.front());
            tasks_.pop_front();
        }
        task();
    }
}

bool NvmeSnapshotStore::has_valid_snapshot() const noexcept {
    std::error_code ec;
    return std::filesystem::is_regular_file(snapshot_dir_ / "radix_index.bin", ec) &&
           std::filesystem::is_regular_file(snapshot_dir_ / "kv_slab.bin", ec);
}

Result<NvmeSnapshotStats> NvmeSnapshotStore::save_sync(RadixPrefixPool& pool) {
    const auto t0 = std::chrono::steady_clock::now();

    std::error_code ec;
    std::filesystem::create_directories(snapshot_dir_, ec);
    if (ec) {
        return make_error(ErrorCode::IoError,
                          "Failed to create snapshot directory: " + ec.message());
    }

    // Retain all exported Global KV blocks atomically across the entire save so concurrent
    // LRU eviction cannot reclaim or overwrite any physical block mid-pwrite.
    const PinnedRadixSnapshot pinned_snapshot = pool.export_pinned_snapshot();
    const auto& views = pinned_snapshot.views();
    KVCacheManager& kv = pool.kv_cache();
    const KVFormat fmt = kv.format();
    const size_t blk_k_bytes = kv_global_k_block_bytes(fmt);
    const size_t blk_v_bytes = kv_global_v_block_bytes(fmt);
    const size_t blk_s_bytes = kv_global_scale_block_bytes(fmt);

    const std::filesystem::path idx_tmp  = snapshot_dir_ / "radix_index.bin.tmp";
    const std::filesystem::path slab_tmp = snapshot_dir_ / "kv_slab.bin.tmp";
    const std::filesystem::path anc_tmp  = snapshot_dir_ / "anchors.bin.tmp";

    // Plan exact 16 KiB-aligned plane layout in kv_slab.bin:
    //   [K planes contiguous] | [V planes contiguous] | [K scales contiguous] | [V scales contiguous]
    const size_t n = views.size();
    const uint64_t k_region_off  = 0u;
    const uint64_t v_region_off  = align_up(k_region_off + n * blk_k_bytes, kPageSize);
    const uint64_t ks_region_off = align_up(v_region_off + n * blk_v_bytes, kPageSize);
    const uint64_t vs_region_off = (blk_s_bytes > 0)
                                       ? align_up(ks_region_off + n * blk_s_bytes, kPageSize)
                                       : ks_region_off;
    const uint64_t total_slab_bytes = (blk_s_bytes > 0)
                                          ? align_up(vs_region_off + n * blk_s_bytes, kPageSize)
                                          : align_up(v_region_off + n * blk_v_bytes, kPageSize);

    // 1. Write bulk KV slab (F_NOCACHE)
    {
        ScopedFd fd(::open(slab_tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644));
        if (!fd.valid()) {
            return make_error(ErrorCode::IoError,
                              "Failed to open kv_slab.bin.tmp: " + std::string(std::strerror(errno)));
        }
        enable_nocache(fd.get());

        for (size_t i = 0; i < n; ++i) {
            const int32_t bid = views[i].physical_block_id;
            const uint8_t* kp = kv.global_k_block_ptr(bid);
            const uint8_t* vp = kv.global_v_block_ptr(bid);
            if (!kp || !vp) {
                return make_error(ErrorCode::Unsupported,
                                  "Cannot save KV snapshot from non-host-readable Private buffer");
            }
            if (auto st = pwrite_all(fd.get(), kp, blk_k_bytes, k_region_off + i * blk_k_bytes); !st) {
                return std::unexpected(st.error());
            }
            if (auto st = pwrite_all(fd.get(), vp, blk_v_bytes, v_region_off + i * blk_v_bytes); !st) {
                return std::unexpected(st.error());
            }
            if (blk_s_bytes > 0) {
                const uint8_t* ksp = kv.global_k_scale_block_ptr(bid);
                const uint8_t* vsp = kv.global_v_scale_block_ptr(bid);
                if (!ksp || !vsp) {
                    return make_error(ErrorCode::RuntimeError, "Missing T1 scale pointers during save");
                }
                if (auto st = pwrite_all(fd.get(), ksp, blk_s_bytes, ks_region_off + i * blk_s_bytes); !st) {
                    return std::unexpected(st.error());
                }
                if (auto st = pwrite_all(fd.get(), vsp, blk_s_bytes, vs_region_off + i * blk_s_bytes); !st) {
                    return std::unexpected(st.error());
                }
            }
        }
        if (total_slab_bytes > 0 && ::ftruncate(fd.get(), static_cast<off_t>(total_slab_bytes)) != 0) {
            return make_error(ErrorCode::IoError, "ftruncate kv_slab.bin.tmp failed");
        }
        (void)::fsync(fd.get());
    }

    // 2. Write Anchor Snapshots (F_NOCACHE) & build disk records
    std::vector<RadixNodeDiskRecord> node_records;
    node_records.reserve(n);
    std::vector<AnchorDiskRecord> anchor_records;
    uint64_t anchor_cursor = 0;

    {
        ScopedFd afd(::open(anc_tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644));
        if (!afd.valid()) {
            return make_error(ErrorCode::IoError,
                              "Failed to open anchors.bin.tmp: " + std::string(std::strerror(errno)));
        }
        enable_nocache(afd.get());

        for (size_t i = 0; i < n; ++i) {
            const auto& v = views[i];
            RadixNodeDiskRecord nr{};
            std::memcpy(nr.hash, v.hash.bytes.data(), 32);
            std::memcpy(nr.parent_hash, v.parent_hash.bytes.data(), 32);
            std::memcpy(nr.tokens, v.tokens.data(), sizeof(nr.tokens));
            nr.depth_blocks = v.depth_blocks;
            nr.anchor_index = -1;
            nr.last_access_tick = v.last_access_tick;
            nr.k_file_offset = k_region_off + i * blk_k_bytes;
            nr.v_file_offset = v_region_off + i * blk_v_bytes;
            nr.k_scale_file_offset = (blk_s_bytes > 0) ? (ks_region_off + i * blk_s_bytes) : 0u;
            nr.v_scale_file_offset = (blk_s_bytes > 0) ? (vs_region_off + i * blk_s_bytes) : 0u;

            if (v.anchor != nullptr) {
                const AnchorSnapshot& anc = *v.anchor;
                nr.anchor_index = static_cast<int32_t>(anchor_records.size());

                AnchorDiskRecord ar{};
                std::memcpy(ar.node_hash, v.hash.bytes.data(), 32);
                ar.seq_len = anc.seq_len;
                ar.swa_write_pos = anc.swa_write_pos;
                ar.kv_format = static_cast<uint32_t>(anc.kv_format);

                uint64_t crc = 0;
                auto write_chunk = [&](const void* ptr, size_t sz, uint64_t& off_out, uint64_t& sz_out) -> Status {
                    anchor_cursor = align_up(anchor_cursor, kPageSize);
                    off_out = anchor_cursor;
                    sz_out = sz;
                    if (sz > 0) {
                        auto st = pwrite_all(afd.get(), ptr, sz, anchor_cursor);
                        if (!st) return st;
                        crc = compute_crc64_xz(
                            std::span<const uint8_t>(static_cast<const uint8_t*>(ptr), sz), crc);
                        anchor_cursor += sz;
                    }
                    return {};
                };

                if (auto st = write_chunk(anc.swa_k_payload.data(), anc.swa_k_payload.size(),
                                          ar.swa_k_offset, ar.swa_k_bytes); !st) return std::unexpected(st.error());
                if (auto st = write_chunk(anc.swa_v_payload.data(), anc.swa_v_payload.size(),
                                          ar.swa_v_offset, ar.swa_v_bytes); !st) return std::unexpected(st.error());
                if (auto st = write_chunk(anc.swa_k_scales.data(), anc.swa_k_scales.size(),
                                          ar.swa_ks_offset, ar.swa_ks_bytes); !st) return std::unexpected(st.error());
                if (auto st = write_chunk(anc.swa_v_scales.data(), anc.swa_v_scales.size(),
                                          ar.swa_vs_offset, ar.swa_vs_bytes); !st) return std::unexpected(st.error());
                if (auto st = write_chunk(anc.sconv_states.data(), anc.sconv_states.size(),
                                          ar.sconv_offset, ar.sconv_bytes); !st) return std::unexpected(st.error());
                if (auto st = write_chunk(anc.attnres_prior_blocks.data(), kAttnResPriorPassBytes,
                                          ar.attnres_offset, ar.attnres_bytes); !st) return std::unexpected(st.error());

                ar.data_crc64 = crc;
                anchor_records.push_back(ar);
            }
            node_records.push_back(nr);
        }
        anchor_cursor = align_up(anchor_cursor, kPageSize);
        if (anchor_cursor > 0 && ::ftruncate(afd.get(), static_cast<off_t>(anchor_cursor)) != 0) {
            return make_error(ErrorCode::IoError, "ftruncate anchors.bin.tmp failed");
        }
        (void)::fsync(afd.get());
    }

    // 3. Write Radix metadata index (CPU pwrite with F_NOCACHE + CRC-64)
    uint64_t rec_crc = 0;
    if (!node_records.empty()) {
        rec_crc = compute_crc64_xz(std::span<const uint8_t>(
            reinterpret_cast<const uint8_t*>(node_records.data()),
            node_records.size() * sizeof(RadixNodeDiskRecord)), rec_crc);
    }
    if (!anchor_records.empty()) {
        rec_crc = compute_crc64_xz(std::span<const uint8_t>(
            reinterpret_cast<const uint8_t*>(anchor_records.data()),
            anchor_records.size() * sizeof(AnchorDiskRecord)), rec_crc);
    }

    RadixIndexDiskHeader hdr{};
    hdr.magic              = kSnapshotMagic;
    hdr.version            = kSnapshotVersion;
    hdr.kv_format          = static_cast<uint32_t>(fmt);
    hdr.precision_profile  = static_cast<uint32_t>(pool.config().precision_profile);
    hdr.model_fingerprint  = pool.config().model_fingerprint;
    hdr.node_count         = node_records.size();
    hdr.anchor_count       = anchor_records.size();
    hdr.block_k_bytes      = blk_k_bytes;
    hdr.block_v_bytes      = blk_v_bytes;
    hdr.block_scale_bytes  = blk_s_bytes;
    hdr.kv_slab_file_bytes = total_slab_bytes;
    hdr.anchors_file_bytes = anchor_cursor;
    hdr.records_crc64      = rec_crc;
    hdr.header_crc64       = compute_header_crc(hdr);

    const uint64_t metadata_bytes =
        sizeof(hdr) +
        node_records.size() * sizeof(RadixNodeDiskRecord) +
        anchor_records.size() * sizeof(AnchorDiskRecord);

    {
        ScopedFd ifd(::open(idx_tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644));
        if (!ifd.valid()) {
            return make_error(ErrorCode::IoError,
                              "Failed to open radix_index.bin.tmp: " + std::string(std::strerror(errno)));
        }
        enable_nocache(ifd.get());

        uint64_t off = 0;
        if (auto st = pwrite_all(ifd.get(), &hdr, sizeof(hdr), off); !st) return std::unexpected(st.error());
        off += sizeof(hdr);
        if (!node_records.empty()) {
            const size_t nb = node_records.size() * sizeof(RadixNodeDiskRecord);
            if (auto st = pwrite_all(ifd.get(), node_records.data(), nb, off); !st) return std::unexpected(st.error());
            off += nb;
        }
        if (!anchor_records.empty()) {
            const size_t ab = anchor_records.size() * sizeof(AnchorDiskRecord);
            if (auto st = pwrite_all(ifd.get(), anchor_records.data(), ab, off); !st) return std::unexpected(st.error());
        }
        (void)::fsync(ifd.get());
    }

    // Atomic rename into final paths (slabs first, index last as commit marker)
    std::filesystem::rename(slab_tmp, snapshot_dir_ / "kv_slab.bin", ec);
    if (ec) return make_error(ErrorCode::IoError, "rename kv_slab.bin failed: " + ec.message());
    std::filesystem::rename(anc_tmp, snapshot_dir_ / "anchors.bin", ec);
    if (ec) return make_error(ErrorCode::IoError, "rename anchors.bin failed: " + ec.message());
    std::filesystem::rename(idx_tmp, snapshot_dir_ / "radix_index.bin", ec);
    if (ec) return make_error(ErrorCode::IoError, "rename radix_index.bin failed: " + ec.message());

    const auto t1 = std::chrono::steady_clock::now();
    NvmeSnapshotStats stats;
    stats.nodes_processed = node_records.size();
    stats.anchors_processed = anchor_records.size();
    stats.metadata_bytes = metadata_bytes;
    stats.kv_slab_bytes = total_slab_bytes;
    stats.anchor_bytes = anchor_cursor;
    stats.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    stats.used_metal_io_queue = false;
    return stats;
}

std::future<Result<NvmeSnapshotStats>> NvmeSnapshotStore::save_async(RadixPrefixPool& pool) {
    start_worker_if_needed();
    auto prom = std::make_shared<std::promise<Result<NvmeSnapshotStats>>>();
    auto fut = prom->get_future();
    {
        std::lock_guard<std::mutex> lock(worker_mu_);
        tasks_.emplace_back([this, &pool, prom]() {
            prom->set_value(save_sync(pool));
        });
    }
    worker_cv_.notify_one();
    return fut;
}

Result<NvmeSnapshotStats> NvmeSnapshotStore::load_sync(
    RadixPrefixPool& pool,
    Metal4Device* device,
    MetalIOQueue* io_queue)
{
    const auto t0 = std::chrono::steady_clock::now();

    const std::filesystem::path idx_path  = snapshot_dir_ / "radix_index.bin";
    const std::filesystem::path slab_path = snapshot_dir_ / "kv_slab.bin";
    const std::filesystem::path anc_path  = snapshot_dir_ / "anchors.bin";

    // 1. Load & CRC-verify radix_index.bin via CPU pread(F_NOCACHE), validating all untrusted sizes
    KVCacheManager& kv = pool.kv_cache();
    const KVFormat fmt = kv.format();
    const size_t blk_k_bytes = kv_global_k_block_bytes(fmt);
    const size_t blk_v_bytes = kv_global_v_block_bytes(fmt);
    const size_t blk_s_bytes = kv_global_scale_block_bytes(fmt);
    const size_t swa_plane_bytes = kv_swa_plane_bytes_per_seq(fmt);
    const size_t swa_scale_bytes = kv_swa_scale_plane_bytes_per_seq(fmt);

    RadixIndexDiskHeader hdr{};
    std::vector<RadixNodeDiskRecord> node_records;
    std::vector<AnchorDiskRecord> anchor_records;

    auto get_file_size = [](int fd) -> Result<uint64_t> {
        struct stat st {};
        if (::fstat(fd, &st) != 0 || st.st_size < 0) {
            return make_error(ErrorCode::IoError,
                              std::string("fstat() failed on snapshot file: ") + std::strerror(errno));
        }
        return static_cast<uint64_t>(st.st_size);
    };

    {
        ScopedFd ifd(::open(idx_path.c_str(), O_RDONLY));
        if (!ifd.valid()) {
            return make_error(ErrorCode::NotFound,
                              "Snapshot index not found at " + idx_path.string());
        }
        enable_nocache(ifd.get());

        auto idx_sz_res = get_file_size(ifd.get());
        if (!idx_sz_res) return std::unexpected(idx_sz_res.error());
        const uint64_t idx_file_size = *idx_sz_res;
        if (idx_file_size < sizeof(hdr)) {
            return make_error(ErrorCode::IoError, "Snapshot index file truncated below header size");
        }

        if (auto st = pread_all(ifd.get(), &hdr, sizeof(hdr), 0); !st) {
            return std::unexpected(st.error());
        }
        if (hdr.magic != kSnapshotMagic || hdr.version != kSnapshotVersion) {
            return make_error(ErrorCode::IoError, "Invalid radix snapshot magic/version");
        }
        if (hdr.header_crc64 != compute_header_crc(hdr)) {
            return make_error(ErrorCode::IoError, "Radix snapshot header CRC-64 mismatch");
        }

        if (static_cast<KVFormat>(hdr.kv_format) != fmt) {
            return make_error(ErrorCode::InvalidArgument, "Snapshot KVFormat does not match active KVCacheManager");
        }
        if (static_cast<PrecisionProfile>(hdr.precision_profile) != pool.config().precision_profile ||
            hdr.model_fingerprint != pool.config().model_fingerprint) {
            return make_error(ErrorCode::InvalidArgument,
                              "Snapshot precision profile or model fingerprint mismatch");
        }
        if (hdr.block_k_bytes != blk_k_bytes ||
            hdr.block_v_bytes != blk_v_bytes ||
            hdr.block_scale_bytes != blk_s_bytes) {
            return make_error(ErrorCode::IoError,
                              "Snapshot block geometry (block_k/v/scale_bytes) does not match KVCacheManager");
        }
        if (hdr.node_count > kv.total_blocks()) {
            return make_error(ErrorCode::OutOfMemory,
                              "Snapshot node_count exceeds KVCacheManager total_blocks capacity");
        }
        if (hdr.anchor_count > hdr.node_count) {
            return make_error(ErrorCode::IoError, "Snapshot anchor_count exceeds node_count");
        }

        // Overflow-safe validation of index record byte spans against actual file size BEFORE resize()
        if (hdr.node_count > (UINT64_MAX - sizeof(hdr)) / sizeof(RadixNodeDiskRecord)) {
            return make_error(ErrorCode::IoError, "Snapshot node_count byte-size overflow");
        }
        const uint64_t node_bytes = hdr.node_count * sizeof(RadixNodeDiskRecord);
        if (hdr.anchor_count > (UINT64_MAX - sizeof(hdr) - node_bytes) / sizeof(AnchorDiskRecord)) {
            return make_error(ErrorCode::IoError, "Snapshot anchor_count byte-size overflow");
        }
        const uint64_t anchor_bytes = hdr.anchor_count * sizeof(AnchorDiskRecord);
        if (sizeof(hdr) + node_bytes + anchor_bytes > idx_file_size) {
            return make_error(ErrorCode::IoError,
                              "Snapshot index file smaller than declared node/anchor records");
        }

        node_records.resize(static_cast<size_t>(hdr.node_count));
        anchor_records.resize(static_cast<size_t>(hdr.anchor_count));

        uint64_t off = sizeof(hdr);
        if (!node_records.empty()) {
            const size_t nb = static_cast<size_t>(node_bytes);
            if (auto st = pread_all(ifd.get(), node_records.data(), nb, off); !st) {
                return std::unexpected(st.error());
            }
            off += nb;
        }
        if (!anchor_records.empty()) {
            const size_t ab = static_cast<size_t>(anchor_bytes);
            if (auto st = pread_all(ifd.get(), anchor_records.data(), ab, off); !st) {
                return std::unexpected(st.error());
            }
        }

        uint64_t crc = 0;
        if (!node_records.empty()) {
            crc = compute_crc64_xz(std::span<const uint8_t>(
                reinterpret_cast<const uint8_t*>(node_records.data()),
                node_records.size() * sizeof(RadixNodeDiskRecord)), crc);
        }
        if (!anchor_records.empty()) {
            crc = compute_crc64_xz(std::span<const uint8_t>(
                reinterpret_cast<const uint8_t*>(anchor_records.data()),
                anchor_records.size() * sizeof(AnchorDiskRecord)), crc);
        }
        if (crc != hdr.records_crc64) {
            return make_error(ErrorCode::IoError, "Radix snapshot records CRC-64 mismatch");
        }
    }

    // Validate actual kv_slab.bin and anchors.bin file sizes & every record's offsets/alignment BEFORE allocating
    uint64_t slab_file_size = 0;
    {
        struct stat st {};
        if (::stat(slab_path.c_str(), &st) != 0 || st.st_size < 0) {
            return make_error(ErrorCode::IoError, "Failed to stat kv_slab.bin");
        }
        slab_file_size = static_cast<uint64_t>(st.st_size);
        if (slab_file_size < hdr.kv_slab_file_bytes) {
            return make_error(ErrorCode::IoError, "kv_slab.bin smaller than header kv_slab_file_bytes");
        }
    }

    uint64_t anchors_file_size = 0;
    if (!anchor_records.empty()) {
        struct stat st {};
        if (::stat(anc_path.c_str(), &st) != 0 || st.st_size < 0) {
            return make_error(ErrorCode::IoError, "Failed to stat anchors.bin");
        }
        anchors_file_size = static_cast<uint64_t>(st.st_size);
        if (anchors_file_size < hdr.anchors_file_bytes) {
            return make_error(ErrorCode::IoError, "anchors.bin smaller than header anchors_file_bytes");
        }
    }

    auto check_range = [](uint64_t off, uint64_t sz, uint64_t file_sz, uint64_t align) -> bool {
        if (align > 0 && (off % align) != 0) return false;
        if (off > file_sz || sz > file_sz - off) return false;
        return true;
    };

    for (const auto& nr : node_records) {
        if (nr.depth_blocks == 0 || nr.depth_blocks > kv.config().max_pages_per_seq) {
            return make_error(ErrorCode::IoError, "Snapshot node depth_blocks out of range");
        }
        if (nr.anchor_index < -1 ||
            (nr.anchor_index >= 0 && static_cast<uint64_t>(nr.anchor_index) >= hdr.anchor_count)) {
            return make_error(ErrorCode::IoError, "Snapshot node anchor_index out of range");
        }
        if (!check_range(nr.k_file_offset, blk_k_bytes, slab_file_size, kPageSize) ||
            !check_range(nr.v_file_offset, blk_v_bytes, slab_file_size, kPageSize)) {
            return make_error(ErrorCode::IoError,
                              "Snapshot node K/V file offset unaligned (16 KiB) or out of bounds");
        }
        if (blk_s_bytes > 0) {
            if (!check_range(nr.k_scale_file_offset, blk_s_bytes, slab_file_size, blk_s_bytes) ||
                !check_range(nr.v_scale_file_offset, blk_s_bytes, slab_file_size, blk_s_bytes)) {
                return make_error(ErrorCode::IoError,
                                  "Snapshot node scale file offset unaligned or out of bounds");
            }
        }
    }

    for (const auto& ar : anchor_records) {
        if (static_cast<KVFormat>(ar.kv_format) != fmt) {
            return make_error(ErrorCode::IoError, "Snapshot AnchorDiskRecord KVFormat mismatch");
        }
        if (ar.swa_k_bytes != swa_plane_bytes ||
            ar.swa_v_bytes != swa_plane_bytes ||
            ar.swa_ks_bytes != swa_scale_bytes ||
            ar.swa_vs_bytes != swa_scale_bytes ||
            ar.sconv_bytes != kSConvBytesPerSeq ||
            ar.attnres_bytes != kAttnResPriorPassBytes) {
            return make_error(ErrorCode::IoError,
                              "Snapshot AnchorDiskRecord section sizes do not match active KV geometry");
        }
        if (!check_range(ar.swa_k_offset, ar.swa_k_bytes, anchors_file_size, kPageSize) ||
            !check_range(ar.swa_v_offset, ar.swa_v_bytes, anchors_file_size, kPageSize) ||
            !check_range(ar.swa_ks_offset, ar.swa_ks_bytes, anchors_file_size, kPageSize) ||
            !check_range(ar.swa_vs_offset, ar.swa_vs_bytes, anchors_file_size, kPageSize) ||
            !check_range(ar.sconv_offset, ar.sconv_bytes, anchors_file_size, kPageSize) ||
            !check_range(ar.attnres_offset, ar.attnres_bytes, anchors_file_size, kPageSize)) {
            return make_error(ErrorCode::IoError,
                              "Snapshot AnchorDiskRecord chunk offset unaligned (16 KiB) or out of bounds");
        }
    }

    // 2. Allocate physical Global KV blocks for all restored nodes
    std::vector<int32_t> alloc_blocks;
    alloc_blocks.reserve(node_records.size());
    auto rollback_blocks = [&]() {
        for (int32_t bid : alloc_blocks) {
            (void)kv.release_block(bid);
        }
    };

    for (size_t i = 0; i < node_records.size(); ++i) {
        auto bid = kv.allocate_block();
        if (!bid) {
            rollback_blocks();
            return std::unexpected(bid.error());
        }
        alloc_blocks.push_back(*bid);
    }

    // 3. Build coalesced DMA spans for bulk KV slab reload
    std::vector<DmaSpan> k_spans, v_spans, ks_spans, vs_spans;
    for (size_t i = 0; i < node_records.size(); ++i) {
        const auto& nr = node_records[i];
        const int32_t bid = alloc_blocks[i];
        append_coalesced_span(k_spans, nr.k_file_offset, kv.global_k_block_offset(bid), blk_k_bytes);
        append_coalesced_span(v_spans, nr.v_file_offset, kv.global_v_block_offset(bid), blk_v_bytes);
        if (blk_s_bytes > 0) {
            append_coalesced_span(ks_spans, nr.k_scale_file_offset, kv.global_scale_block_offset(bid), blk_s_bytes);
            append_coalesced_span(vs_spans, nr.v_scale_file_offset, kv.global_scale_block_offset(bid), blk_s_bytes);
        }
    }

    bool used_metal_io = false;
    if (!node_records.empty()) {
        if (device != nullptr && device->valid() && io_queue != nullptr && io_queue->valid() &&
            kv.is_metal_backed()) {
            // GPU-direct DMA bulk KV reload via MTLIOCommandQueue + MTLIOFileHandle
            auto fh_res = device->open_io_file(slab_path);
            if (!fh_res) {
                rollback_blocks();
                return std::unexpected(fh_res.error());
            }
            auto batch_res = io_queue->begin_batch();
            if (!batch_res) {
                rollback_blocks();
                return std::unexpected(batch_res.error());
            }

            IOCommandBuffer& cb = *batch_res;
            for (const auto& s : k_spans) {
                cb.load_buffer(*fh_res, s.file_offset, kv.global_k_buffer().metal_buffer(), s.dst_offset, s.bytes);
            }
            for (const auto& s : v_spans) {
                cb.load_buffer(*fh_res, s.file_offset, kv.global_v_buffer().metal_buffer(), s.dst_offset, s.bytes);
            }
            for (const auto& s : ks_spans) {
                cb.load_buffer(*fh_res, s.file_offset, kv.global_k_scale_buffer().metal_buffer(), s.dst_offset, s.bytes);
            }
            for (const auto& s : vs_spans) {
                cb.load_buffer(*fh_res, s.file_offset, kv.global_v_scale_buffer().metal_buffer(), s.dst_offset, s.bytes);
            }
            cb.commit();
            cb.wait_until_completed();
            if (cb.status() != IOStatus::Complete) {
                rollback_blocks();
                return make_error(ErrorCode::IoError,
                                  "MTLIOCommandQueue bulk KV reload failed: " + cb.error_message());
            }
            used_metal_io = true;
        } else {
            // CPU pread(F_NOCACHE) fallback for sandbox / mock-buffer / Shared-host mode
            auto* k_base = static_cast<uint8_t*>(kv.global_k_buffer().host_ptr());
            auto* v_base = static_cast<uint8_t*>(kv.global_v_buffer().host_ptr());
            auto* ks_base = static_cast<uint8_t*>(kv.global_k_scale_buffer().host_ptr());
            auto* vs_base = static_cast<uint8_t*>(kv.global_v_scale_buffer().host_ptr());
            if (!k_base || !v_base || (blk_s_bytes > 0 && (!ks_base || !vs_base))) {
                rollback_blocks();
                return make_error(
                    ErrorCode::Unsupported,
                    "Cannot reload KV snapshot into non-host-accessible Private buffers without active MetalIOQueue");
            }

            ScopedFd sfd(::open(slab_path.c_str(), O_RDONLY));
            if (!sfd.valid()) {
                rollback_blocks();
                return make_error(ErrorCode::IoError, "Failed to open kv_slab.bin for reload");
            }
            enable_nocache(sfd.get());

            for (const auto& s : k_spans) {
                if (auto st = pread_all(sfd.get(), k_base + s.dst_offset, s.bytes, s.file_offset); !st) {
                    rollback_blocks();
                    return std::unexpected(st.error());
                }
            }
            for (const auto& s : v_spans) {
                if (auto st = pread_all(sfd.get(), v_base + s.dst_offset, s.bytes, s.file_offset); !st) {
                    rollback_blocks();
                    return std::unexpected(st.error());
                }
            }
            for (const auto& s : ks_spans) {
                if (auto st = pread_all(sfd.get(), ks_base + s.dst_offset, s.bytes, s.file_offset); !st) {
                    rollback_blocks();
                    return std::unexpected(st.error());
                }
            }
            for (const auto& s : vs_spans) {
                if (auto st = pread_all(sfd.get(), vs_base + s.dst_offset, s.bytes, s.file_offset); !st) {
                    rollback_blocks();
                    return std::unexpected(st.error());
                }
            }
        }
    }

    // 4. Reload Anchor Snapshots (SWA tail + 192x SConv + AttnRes) via pread(F_NOCACHE)
    std::vector<std::shared_ptr<const AnchorSnapshot>> restored_anchors;
    restored_anchors.reserve(anchor_records.size());
    if (!anchor_records.empty()) {
        ScopedFd afd(::open(anc_path.c_str(), O_RDONLY));
        if (!afd.valid()) {
            rollback_blocks();
            return make_error(ErrorCode::IoError, "Failed to open anchors.bin for reload");
        }
        enable_nocache(afd.get());

        for (const auto& ar : anchor_records) {
            auto anc = std::make_shared<AnchorSnapshot>();
            std::memcpy(anc->node_hash.bytes.data(), ar.node_hash, 32);
            anc->seq_len = ar.seq_len;
            anc->swa_write_pos = ar.swa_write_pos;
            anc->kv_format = static_cast<KVFormat>(ar.kv_format);

            uint64_t crc = 0;
            auto read_vec = [&](std::vector<uint8_t>& dst, uint64_t off, uint64_t sz) -> Status {
                dst.resize(static_cast<size_t>(sz));
                if (sz > 0) {
                    if (auto st = pread_all(afd.get(), dst.data(), static_cast<size_t>(sz), off); !st) {
                        return st;
                    }
                    crc = compute_crc64_xz(dst, crc);
                }
                return {};
            };

            if (auto st = read_vec(anc->swa_k_payload, ar.swa_k_offset, ar.swa_k_bytes); !st) {
                rollback_blocks(); return std::unexpected(st.error());
            }
            if (auto st = read_vec(anc->swa_v_payload, ar.swa_v_offset, ar.swa_v_bytes); !st) {
                rollback_blocks(); return std::unexpected(st.error());
            }
            if (auto st = read_vec(anc->swa_k_scales, ar.swa_ks_offset, ar.swa_ks_bytes); !st) {
                rollback_blocks(); return std::unexpected(st.error());
            }
            if (auto st = read_vec(anc->swa_v_scales, ar.swa_vs_offset, ar.swa_vs_bytes); !st) {
                rollback_blocks(); return std::unexpected(st.error());
            }
            if (auto st = read_vec(anc->sconv_states, ar.sconv_offset, ar.sconv_bytes); !st) {
                rollback_blocks(); return std::unexpected(st.error());
            }
            if (auto st = pread_all(afd.get(), anc->attnres_prior_blocks.data(),
                                    kAttnResPriorPassBytes, ar.attnres_offset); !st) {
                rollback_blocks(); return std::unexpected(st.error());
            }
            crc = compute_crc64_xz(std::span<const uint8_t>(
                reinterpret_cast<const uint8_t*>(anc->attnres_prior_blocks.data()),
                kAttnResPriorPassBytes), crc);

            if (crc != ar.data_crc64) {
                rollback_blocks();
                return make_error(ErrorCode::IoError, "AnchorSnapshot CRC-64 integrity check failed");
            }
            restored_anchors.push_back(std::move(anc));
        }
    }

    // 5. Populate RadixPrefixPool in topological order (transferring ownership of alloc_blocks)
    for (size_t i = 0; i < node_records.size(); ++i) {
        const auto& nr = node_records[i];
        BlockHash h{}, ph{};
        std::memcpy(h.bytes.data(), nr.hash, 32);
        std::memcpy(ph.bytes.data(), nr.parent_hash, 32);

        std::shared_ptr<const AnchorSnapshot> anc;
        if (nr.anchor_index >= 0 && static_cast<size_t>(nr.anchor_index) < restored_anchors.size()) {
            anc = restored_anchors[static_cast<size_t>(nr.anchor_index)];
        }
        std::span<const TokenId, kKVPageTokens> toks(nr.tokens, kKVPageTokens);
        auto st = pool.insert_restored_node(h, ph, toks, alloc_blocks[i],
                                            nr.depth_blocks, nr.last_access_tick, std::move(anc));
        if (!st) {
            for (size_t j = i; j < alloc_blocks.size(); ++j) {
                (void)kv.release_block(alloc_blocks[j]);
            }
            return std::unexpected(st.error());
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    NvmeSnapshotStats stats;
    stats.nodes_processed = node_records.size();
    stats.anchors_processed = anchor_records.size();
    stats.metadata_bytes =
        sizeof(hdr) +
        node_records.size() * sizeof(RadixNodeDiskRecord) +
        anchor_records.size() * sizeof(AnchorDiskRecord);
    stats.kv_slab_bytes = hdr.kv_slab_file_bytes;
    stats.anchor_bytes = hdr.anchors_file_bytes;
    stats.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    stats.used_metal_io_queue = used_metal_io;
    return stats;
}

std::future<Result<NvmeSnapshotStats>> NvmeSnapshotStore::load_async(
    RadixPrefixPool& pool,
    Metal4Device* device,
    MetalIOQueue* io_queue)
{
    start_worker_if_needed();
    auto prom = std::make_shared<std::promise<Result<NvmeSnapshotStats>>>();
    auto fut = prom->get_future();
    {
        std::lock_guard<std::mutex> lock(worker_mu_);
        tasks_.emplace_back([this, &pool, device, io_queue, prom]() {
            prom->set_value(load_sync(pool, device, io_queue));
        });
    }
    worker_cv_.notify_one();
    return fut;
}

} // namespace octoling
