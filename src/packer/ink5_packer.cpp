#include "octoling/ink5_format.hpp"
#include "octoling/ink5_loader.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <set>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

#include <fmt/format.h>
#include <simdjson.h>

namespace octoling {

// =============================================================================
// 1. Packet Packing / Unpacking & Quantization Primitives
// =============================================================================
namespace {

inline void pack_nvfp4_tile_32x64(
    const uint8_t* w_packed, const uint8_t* scales_e4m3,
    uint32_t k_half, uint32_t k_blocks,
    const uint32_t row_indices[32], uint32_t k_blk, uint8_t* dst_pkt) noexcept
{
    uint8_t* dst_w = dst_pkt;
    uint8_t* dst_s = dst_pkt + 1024;
    const size_t w_col_off = static_cast<size_t>(k_blk) * 32;
    const size_t s_col_off = static_cast<size_t>(k_blk) * 4;
    for (uint32_t lr = 0; lr < 32; ++lr) {
        const size_t r = row_indices[lr];
        std::memcpy(dst_w + lr * 32, w_packed + r * k_half + w_col_off, 32);
        std::memcpy(dst_s + lr * 4, scales_e4m3 + r * k_blocks + s_col_off, 4);
    }
}

inline void unpack_nvfp4_tile_32x64(
    const uint8_t* src_pkt, uint32_t k_half, uint32_t k_blocks,
    const uint32_t row_indices[32], uint32_t k_blk,
    uint8_t* w_packed_out, uint8_t* scales_e4m3_out) noexcept
{
    const uint8_t* src_w = src_pkt;
    const uint8_t* src_s = src_pkt + 1024;
    const size_t w_col_off = static_cast<size_t>(k_blk) * 32;
    const size_t s_col_off = static_cast<size_t>(k_blk) * 4;
    for (uint32_t lr = 0; lr < 32; ++lr) {
        const size_t r = row_indices[lr];
        std::memcpy(w_packed_out + r * k_half + w_col_off, src_w + lr * 32, 32);
        std::memcpy(scales_e4m3_out + r * k_blocks + s_col_off, src_s + lr * 4, 4);
    }
}

inline void pack_mxfp8_tile_64x64(
    const uint8_t* w_fp8, const uint8_t* scales_ue8m0,
    uint32_t k_dim, uint32_t k_blocks,
    const uint32_t row_indices[64], uint32_t k_blk, uint8_t* dst_pkt) noexcept
{
    uint8_t* dst_w = dst_pkt;
    uint8_t* dst_s = dst_pkt + 4096;
    const size_t w_col_off = static_cast<size_t>(k_blk) * 64;
    const size_t s_col_off = static_cast<size_t>(k_blk) * 2;
    for (uint32_t lr = 0; lr < 64; ++lr) {
        const size_t r = row_indices[lr];
        std::memcpy(dst_w + lr * 64, w_fp8 + r * k_dim + w_col_off, 64);
        std::memcpy(dst_s + lr * 2, scales_ue8m0 + r * k_blocks + s_col_off, 2);
    }
}

inline void unpack_mxfp8_tile_64x64(
    const uint8_t* src_pkt, uint32_t k_dim, uint32_t k_blocks,
    const uint32_t row_indices[64], uint32_t k_blk,
    uint8_t* w_fp8_out, uint8_t* scales_ue8m0_out) noexcept
{
    const uint8_t* src_w = src_pkt;
    const uint8_t* src_s = src_pkt + 4096;
    const size_t w_col_off = static_cast<size_t>(k_blk) * 64;
    const size_t s_col_off = static_cast<size_t>(k_blk) * 2;
    for (uint32_t lr = 0; lr < 64; ++lr) {
        const size_t r = row_indices[lr];
        std::memcpy(w_fp8_out + r * k_dim + w_col_off, src_w + lr * 64, 64);
        std::memcpy(scales_ue8m0_out + r * k_blocks + s_col_off, src_s + lr * 2, 2);
    }
}

inline void quantize_int8_g64_row_block(const float vals[64], int8_t* q_out, uint16_t* scale_f16_out) noexcept {
    float max_abs = 0.0f;
    for (int i = 0; i < 64; ++i) {
        const float a = std::fabs(vals[i]);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs == 0.0f) {
        std::memset(q_out, 0, 64);
        *scale_f16_out = 0;
        return;
    }
    const uint16_t s_f16 = f32_to_f16(max_abs / 127.0f);
    const float s = f16_to_f32(s_f16);
    *scale_f16_out = s_f16;
    if (s <= 0.0f) {
        std::memset(q_out, 0, 64);
        return;
    }
    const float inv_s = 1.0f / s;
    for (int i = 0; i < 64; ++i) {
        float q = std::nearbyintf(vals[i] * inv_s);
        if (q > 127.0f)  q = 127.0f;
        if (q < -127.0f) q = -127.0f;
        q_out[i] = static_cast<int8_t>(q);
    }
}

inline void quantize_w4_g64_row_block(const float vals[64], uint8_t* q_packed_out, uint16_t* scale_f16_out) noexcept {
    float max_abs = 0.0f;
    for (int i = 0; i < 64; ++i) {
        const float a = std::fabs(vals[i]);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs == 0.0f) {
        std::memset(q_packed_out, 0, 32);
        *scale_f16_out = 0;
        return;
    }
    const uint16_t s_f16 = f32_to_f16(max_abs / 7.0f);
    const float s = f16_to_f32(s_f16);
    *scale_f16_out = s_f16;
    if (s <= 0.0f) {
        std::memset(q_packed_out, 0, 32);
        return;
    }
    const float inv_s = 1.0f / s;
    for (int i = 0; i < 32; ++i) {
        float q0 = std::nearbyintf(vals[i * 2 + 0] * inv_s);
        float q1 = std::nearbyintf(vals[i * 2 + 1] * inv_s);
        if (q0 > 7.0f)  q0 = 7.0f;
        if (q0 < -7.0f) q0 = -7.0f;
        if (q1 > 7.0f)  q1 = 7.0f;
        if (q1 < -7.0f) q1 = -7.0f;
        const uint8_t lo = static_cast<uint8_t>(static_cast<int8_t>(q0)) & 0x0Fu;
        const uint8_t hi = static_cast<uint8_t>(static_cast<int8_t>(q1)) & 0x0Fu;
        q_packed_out[i] = static_cast<uint8_t>(lo | (hi << 4));
    }
}

inline int8_t sign_extend_i4(uint8_t nibble) noexcept {
    const uint8_t v = nibble & 0x0Fu;
    return (v & 0x08u) ? static_cast<int8_t>(v | 0xF0u) : static_cast<int8_t>(v);
}

} // namespace

Status pack_nvfp4_32x64_w13(
    const uint8_t* w_packed, const uint8_t* scales_e4m3,
    uint32_t n_half, uint32_t k_dim, uint8_t* dst, size_t dst_bytes) noexcept
{
    if ((n_half % 32u) != 0 || (k_dim % 64u) != 0) {
        return make_error(ErrorCode::InvalidArgument, "NVFP4 w13 dims must be multiples of (32, 64)");
    }
    const uint32_t n_tiles = n_half / 32u;
    const uint32_t k_tiles = k_dim / 64u;
    const size_t needed = static_cast<size_t>(n_tiles) * k_tiles * 2u * INK5_NVFP4_PKT_BYTES;
    if (dst_bytes < needed) {
        return make_error(ErrorCode::InvalidArgument, "NVFP4 w13 dst buffer too small");
    }
    const uint32_t k_half   = k_dim / 2u;
    const uint32_t k_blocks = k_dim / 16u;
    size_t out_off = 0;
    for (uint32_t nb = 0; nb < n_tiles; ++nb) {
        uint32_t gate_rows[32], up_rows[32];
        for (uint32_t lr = 0; lr < 32; ++lr) {
            const uint32_t r = nb * 32u + lr;
            gate_rows[lr] = 2u * r;      // Raw HF w13[0::2] = Gate
            up_rows[lr]   = 2u * r + 1u; // Raw HF w13[1::2] = Up
        }
        for (uint32_t kb = 0; kb < k_tiles; ++kb) {
            pack_nvfp4_tile_32x64(w_packed, scales_e4m3, k_half, k_blocks, gate_rows, kb, dst + out_off);
            out_off += INK5_NVFP4_PKT_BYTES;
            pack_nvfp4_tile_32x64(w_packed, scales_e4m3, k_half, k_blocks, up_rows, kb, dst + out_off);
            out_off += INK5_NVFP4_PKT_BYTES;
        }
    }
    return {};
}

Status unpack_nvfp4_32x64_w13(
    const uint8_t* src, size_t src_bytes,
    uint32_t n_half, uint32_t k_dim, uint8_t* w_packed_out, uint8_t* scales_e4m3_out) noexcept
{
    if ((n_half % 32u) != 0 || (k_dim % 64u) != 0) {
        return make_error(ErrorCode::InvalidArgument, "NVFP4 w13 dims must be multiples of (32, 64)");
    }
    const uint32_t n_tiles = n_half / 32u;
    const uint32_t k_tiles = k_dim / 64u;
    const size_t needed = static_cast<size_t>(n_tiles) * k_tiles * 2u * INK5_NVFP4_PKT_BYTES;
    if (src_bytes < needed) {
        return make_error(ErrorCode::InvalidArgument, "NVFP4 w13 src buffer too small");
    }
    const uint32_t k_half   = k_dim / 2u;
    const uint32_t k_blocks = k_dim / 16u;
    size_t in_off = 0;
    for (uint32_t nb = 0; nb < n_tiles; ++nb) {
        uint32_t gate_rows[32], up_rows[32];
        for (uint32_t lr = 0; lr < 32; ++lr) {
            const uint32_t r = nb * 32u + lr;
            gate_rows[lr] = 2u * r;
            up_rows[lr]   = 2u * r + 1u;
        }
        for (uint32_t kb = 0; kb < k_tiles; ++kb) {
            unpack_nvfp4_tile_32x64(src + in_off, k_half, k_blocks, gate_rows, kb, w_packed_out, scales_e4m3_out);
            in_off += INK5_NVFP4_PKT_BYTES;
            unpack_nvfp4_tile_32x64(src + in_off, k_half, k_blocks, up_rows, kb, w_packed_out, scales_e4m3_out);
            in_off += INK5_NVFP4_PKT_BYTES;
        }
    }
    return {};
}

Status pack_nvfp4_32x64_w2(
    const uint8_t* w_packed, const uint8_t* scales_e4m3,
    uint32_t n_dim, uint32_t k_dim, uint8_t* dst, size_t dst_bytes) noexcept
{
    if ((n_dim % 32u) != 0 || (k_dim % 64u) != 0) {
        return make_error(ErrorCode::InvalidArgument, "NVFP4 w2 dims must be multiples of (32, 64)");
    }
    const uint32_t n_tiles = n_dim / 32u;
    const uint32_t k_tiles = k_dim / 64u;
    const size_t needed = static_cast<size_t>(n_tiles) * k_tiles * INK5_NVFP4_PKT_BYTES;
    if (dst_bytes < needed) {
        return make_error(ErrorCode::InvalidArgument, "NVFP4 w2 dst buffer too small");
    }
    const uint32_t k_half   = k_dim / 2u;
    const uint32_t k_blocks = k_dim / 16u;
    size_t out_off = 0;
    for (uint32_t nb = 0; nb < n_tiles; ++nb) {
        uint32_t rows[32];
        for (uint32_t lr = 0; lr < 32; ++lr) rows[lr] = nb * 32u + lr;
        for (uint32_t kb = 0; kb < k_tiles; ++kb) {
            pack_nvfp4_tile_32x64(w_packed, scales_e4m3, k_half, k_blocks, rows, kb, dst + out_off);
            out_off += INK5_NVFP4_PKT_BYTES;
        }
    }
    return {};
}

Status unpack_nvfp4_32x64_w2(
    const uint8_t* src, size_t src_bytes,
    uint32_t n_dim, uint32_t k_dim, uint8_t* w_packed_out, uint8_t* scales_e4m3_out) noexcept
{
    if ((n_dim % 32u) != 0 || (k_dim % 64u) != 0) {
        return make_error(ErrorCode::InvalidArgument, "NVFP4 w2 dims must be multiples of (32, 64)");
    }
    const uint32_t n_tiles = n_dim / 32u;
    const uint32_t k_tiles = k_dim / 64u;
    const size_t needed = static_cast<size_t>(n_tiles) * k_tiles * INK5_NVFP4_PKT_BYTES;
    if (src_bytes < needed) {
        return make_error(ErrorCode::InvalidArgument, "NVFP4 w2 src buffer too small");
    }
    const uint32_t k_half   = k_dim / 2u;
    const uint32_t k_blocks = k_dim / 16u;
    size_t in_off = 0;
    for (uint32_t nb = 0; nb < n_tiles; ++nb) {
        uint32_t rows[32];
        for (uint32_t lr = 0; lr < 32; ++lr) rows[lr] = nb * 32u + lr;
        for (uint32_t kb = 0; kb < k_tiles; ++kb) {
            unpack_nvfp4_tile_32x64(src + in_off, k_half, k_blocks, rows, kb, w_packed_out, scales_e4m3_out);
            in_off += INK5_NVFP4_PKT_BYTES;
        }
    }
    return {};
}

Status pack_mxfp8_64x64_w13(
    const uint8_t* w_fp8, const uint8_t* scales_ue8m0,
    uint32_t n_half, uint32_t k_dim, uint8_t* dst, size_t dst_bytes) noexcept
{
    if ((n_half % 64u) != 0 || (k_dim % 64u) != 0) {
        return make_error(ErrorCode::InvalidArgument, "MXFP8 w13 dims must be multiples of (64, 64)");
    }
    const uint32_t n_tiles = n_half / 64u;
    const uint32_t k_tiles = k_dim / 64u;
    const size_t needed = static_cast<size_t>(n_tiles) * k_tiles * 2u * INK5_MXFP8_PKT_BYTES;
    if (dst_bytes < needed) {
        return make_error(ErrorCode::InvalidArgument, "MXFP8 w13 dst buffer too small");
    }
    const uint32_t k_blocks = k_dim / 32u;
    size_t out_off = 0;
    for (uint32_t nb = 0; nb < n_tiles; ++nb) {
        uint32_t gate_rows[64], up_rows[64];
        for (uint32_t lr = 0; lr < 64; ++lr) {
            const uint32_t r = nb * 64u + lr;
            gate_rows[lr] = 2u * r;      // Raw HF w13[0::2] = Gate
            up_rows[lr]   = 2u * r + 1u; // Raw HF w13[1::2] = Up
        }
        for (uint32_t kb = 0; kb < k_tiles; ++kb) {
            pack_mxfp8_tile_64x64(w_fp8, scales_ue8m0, k_dim, k_blocks, gate_rows, kb, dst + out_off);
            out_off += INK5_MXFP8_PKT_BYTES;
            pack_mxfp8_tile_64x64(w_fp8, scales_ue8m0, k_dim, k_blocks, up_rows, kb, dst + out_off);
            out_off += INK5_MXFP8_PKT_BYTES;
        }
    }
    return {};
}

Status unpack_mxfp8_64x64_w13(
    const uint8_t* src, size_t src_bytes,
    uint32_t n_half, uint32_t k_dim, uint8_t* w_fp8_out, uint8_t* scales_ue8m0_out) noexcept
{
    if ((n_half % 64u) != 0 || (k_dim % 64u) != 0) {
        return make_error(ErrorCode::InvalidArgument, "MXFP8 w13 dims must be multiples of (64, 64)");
    }
    const uint32_t n_tiles = n_half / 64u;
    const uint32_t k_tiles = k_dim / 64u;
    const size_t needed = static_cast<size_t>(n_tiles) * k_tiles * 2u * INK5_MXFP8_PKT_BYTES;
    if (src_bytes < needed) {
        return make_error(ErrorCode::InvalidArgument, "MXFP8 w13 src buffer too small");
    }
    const uint32_t k_blocks = k_dim / 32u;
    size_t in_off = 0;
    for (uint32_t nb = 0; nb < n_tiles; ++nb) {
        uint32_t gate_rows[64], up_rows[64];
        for (uint32_t lr = 0; lr < 64; ++lr) {
            const uint32_t r = nb * 64u + lr;
            gate_rows[lr] = 2u * r;
            up_rows[lr]   = 2u * r + 1u;
        }
        for (uint32_t kb = 0; kb < k_tiles; ++kb) {
            unpack_mxfp8_tile_64x64(src + in_off, k_dim, k_blocks, gate_rows, kb, w_fp8_out, scales_ue8m0_out);
            in_off += INK5_MXFP8_PKT_BYTES;
            unpack_mxfp8_tile_64x64(src + in_off, k_dim, k_blocks, up_rows, kb, w_fp8_out, scales_ue8m0_out);
            in_off += INK5_MXFP8_PKT_BYTES;
        }
    }
    return {};
}

Status pack_mxfp8_64x64_w2(
    const uint8_t* w_fp8, const uint8_t* scales_ue8m0,
    uint32_t n_dim, uint32_t k_dim, uint8_t* dst, size_t dst_bytes) noexcept
{
    if ((n_dim % 64u) != 0 || (k_dim % 64u) != 0) {
        return make_error(ErrorCode::InvalidArgument, "MXFP8 w2 dims must be multiples of (64, 64)");
    }
    const uint32_t n_tiles = n_dim / 64u;
    const uint32_t k_tiles = k_dim / 64u;
    const size_t needed = static_cast<size_t>(n_tiles) * k_tiles * INK5_MXFP8_PKT_BYTES;
    if (dst_bytes < needed) {
        return make_error(ErrorCode::InvalidArgument, "MXFP8 w2 dst buffer too small");
    }
    const uint32_t k_blocks = k_dim / 32u;
    size_t out_off = 0;
    for (uint32_t nb = 0; nb < n_tiles; ++nb) {
        uint32_t rows[64];
        for (uint32_t lr = 0; lr < 64; ++lr) rows[lr] = nb * 64u + lr;
        for (uint32_t kb = 0; kb < k_tiles; ++kb) {
            pack_mxfp8_tile_64x64(w_fp8, scales_ue8m0, k_dim, k_blocks, rows, kb, dst + out_off);
            out_off += INK5_MXFP8_PKT_BYTES;
        }
    }
    return {};
}

Status unpack_mxfp8_64x64_w2(
    const uint8_t* src, size_t src_bytes,
    uint32_t n_dim, uint32_t k_dim, uint8_t* w_fp8_out, uint8_t* scales_ue8m0_out) noexcept
{
    if ((n_dim % 64u) != 0 || (k_dim % 64u) != 0) {
        return make_error(ErrorCode::InvalidArgument, "MXFP8 w2 dims must be multiples of (64, 64)");
    }
    const uint32_t n_tiles = n_dim / 64u;
    const uint32_t k_tiles = k_dim / 64u;
    const size_t needed = static_cast<size_t>(n_tiles) * k_tiles * INK5_MXFP8_PKT_BYTES;
    if (src_bytes < needed) {
        return make_error(ErrorCode::InvalidArgument, "MXFP8 w2 src buffer too small");
    }
    const uint32_t k_blocks = k_dim / 32u;
    size_t in_off = 0;
    for (uint32_t nb = 0; nb < n_tiles; ++nb) {
        uint32_t rows[64];
        for (uint32_t lr = 0; lr < 64; ++lr) rows[lr] = nb * 64u + lr;
        for (uint32_t kb = 0; kb < k_tiles; ++kb) {
            unpack_mxfp8_tile_64x64(src + in_off, k_dim, k_blocks, rows, kb, w_fp8_out, scales_ue8m0_out);
            in_off += INK5_MXFP8_PKT_BYTES;
        }
    }
    return {};
}

Status quantize_pack_int8_g64_from_f32(
    const float* src_f32, uint32_t rows, uint32_t cols, bool interleaved_gate_up,
    uint8_t* dst, size_t dst_bytes) noexcept
{
    if ((rows % 64u) != 0 || (cols % 64u) != 0 || (interleaved_gate_up && (rows % 128u) != 0)) {
        return make_error(ErrorCode::InvalidArgument, "INT8-g64 dims invalid for 64x64 packets");
    }
    const uint32_t k_tiles = cols / 64u;
    const size_t needed = static_cast<size_t>(rows / 64u) * k_tiles * INK5_INT8_G64_PKT_BYTES;
    if (dst_bytes < needed) {
        return make_error(ErrorCode::InvalidArgument, "INT8-g64 dst buffer too small");
    }

    auto emit_tile = [&](const uint32_t row_ids[64], uint32_t kb, uint8_t* pkt) {
        auto* q_dst = reinterpret_cast<int8_t*>(pkt);
        auto* s_dst = reinterpret_cast<uint16_t*>(pkt + 4096);
        for (uint32_t lr = 0; lr < 64; ++lr) {
            const float* rptr = src_f32 + static_cast<size_t>(row_ids[lr]) * cols + static_cast<size_t>(kb) * 64;
            quantize_int8_g64_row_block(rptr, q_dst + lr * 64, &s_dst[lr]);
        }
    };

    size_t out_off = 0;
    if (interleaved_gate_up) {
        const uint32_t n_half = rows / 2u;
        for (uint32_t nb = 0; nb < n_half / 64u; ++nb) {
            uint32_t gate_rows[64], up_rows[64];
            for (uint32_t lr = 0; lr < 64; ++lr) {
                const uint32_t r = nb * 64u + lr;
                gate_rows[lr] = 2u * r;
                up_rows[lr]   = 2u * r + 1u;
            }
            for (uint32_t kb = 0; kb < k_tiles; ++kb) {
                emit_tile(gate_rows, kb, dst + out_off);
                out_off += INK5_INT8_G64_PKT_BYTES;
                emit_tile(up_rows, kb, dst + out_off);
                out_off += INK5_INT8_G64_PKT_BYTES;
            }
        }
    } else {
        for (uint32_t nb = 0; nb < rows / 64u; ++nb) {
            uint32_t r_ids[64];
            for (uint32_t lr = 0; lr < 64; ++lr) r_ids[lr] = nb * 64u + lr;
            for (uint32_t kb = 0; kb < k_tiles; ++kb) {
                emit_tile(r_ids, kb, dst + out_off);
                out_off += INK5_INT8_G64_PKT_BYTES;
            }
        }
    }
    return {};
}

Status quantize_pack_int8_g64_from_bf16(
    const uint16_t* src_bf16, uint32_t rows, uint32_t cols, uint32_t valid_rows,
    bool interleaved_gate_up, uint8_t* dst, size_t dst_bytes) noexcept
{
    if ((rows % 64u) != 0 || (cols % 64u) != 0 || (interleaved_gate_up && (rows % 128u) != 0)) {
        return make_error(ErrorCode::InvalidArgument, "INT8-g64 BF16 dims invalid");
    }
    const uint32_t k_tiles = cols / 64u;
    const size_t needed = static_cast<size_t>(rows / 64u) * k_tiles * INK5_INT8_G64_PKT_BYTES;
    if (dst_bytes < needed) {
        return make_error(ErrorCode::InvalidArgument, "INT8-g64 BF16 dst buffer too small");
    }

    auto emit_tile = [&](const uint32_t row_ids[64], uint32_t kb, uint8_t* pkt) {
        auto* q_dst = reinterpret_cast<int8_t*>(pkt);
        auto* s_dst = reinterpret_cast<uint16_t*>(pkt + 4096);
        float tmp[64];
        for (uint32_t lr = 0; lr < 64; ++lr) {
            const uint32_t r = row_ids[lr];
            if (r >= valid_rows) {
                std::memset(q_dst + lr * 64, 0, 64);
                s_dst[lr] = 0;
            } else {
                const uint16_t* rptr = src_bf16 + static_cast<size_t>(r) * cols + static_cast<size_t>(kb) * 64;
                for (int i = 0; i < 64; ++i) tmp[i] = bf16_to_f32(rptr[i]);
                quantize_int8_g64_row_block(tmp, q_dst + lr * 64, &s_dst[lr]);
            }
        }
    };

    size_t out_off = 0;
    if (interleaved_gate_up) {
        const uint32_t n_half = rows / 2u;
        for (uint32_t nb = 0; nb < n_half / 64u; ++nb) {
            uint32_t gate_rows[64], up_rows[64];
            for (uint32_t lr = 0; lr < 64; ++lr) {
                const uint32_t r = nb * 64u + lr;
                gate_rows[lr] = 2u * r;
                up_rows[lr]   = 2u * r + 1u;
            }
            for (uint32_t kb = 0; kb < k_tiles; ++kb) {
                emit_tile(gate_rows, kb, dst + out_off);
                out_off += INK5_INT8_G64_PKT_BYTES;
                emit_tile(up_rows, kb, dst + out_off);
                out_off += INK5_INT8_G64_PKT_BYTES;
            }
        }
    } else {
        for (uint32_t nb = 0; nb < rows / 64u; ++nb) {
            uint32_t r_ids[64];
            for (uint32_t lr = 0; lr < 64; ++lr) r_ids[lr] = nb * 64u + lr;
            for (uint32_t kb = 0; kb < k_tiles; ++kb) {
                emit_tile(r_ids, kb, dst + out_off);
                out_off += INK5_INT8_G64_PKT_BYTES;
            }
        }
    }
    return {};
}

Status quantize_pack_int8_g64_from_mxfp8(
    const uint8_t* w_fp8, const uint8_t* scales_ue8m0,
    uint32_t rows, uint32_t cols, bool interleaved_gate_up,
    uint8_t* dst, size_t dst_bytes) noexcept
{
    if ((rows % 64u) != 0 || (cols % 64u) != 0 || (interleaved_gate_up && (rows % 128u) != 0)) {
        return make_error(ErrorCode::InvalidArgument, "INT8-g64 from MXFP8 dims invalid");
    }
    const uint32_t k_tiles  = cols / 64u;
    const uint32_t k_blocks = cols / 32u;
    const size_t needed = static_cast<size_t>(rows / 64u) * k_tiles * INK5_INT8_G64_PKT_BYTES;
    if (dst_bytes < needed) {
        return make_error(ErrorCode::InvalidArgument, "INT8-g64 from MXFP8 dst buffer too small");
    }

    auto emit_tile = [&](const uint32_t row_ids[64], uint32_t kb, uint8_t* pkt) {
        auto* q_dst = reinterpret_cast<int8_t*>(pkt);
        auto* s_dst = reinterpret_cast<uint16_t*>(pkt + 4096);
        float tmp[64];
        for (uint32_t lr = 0; lr < 64; ++lr) {
            const size_t r = row_ids[lr];
            const uint8_t* wptr = w_fp8 + r * cols + static_cast<size_t>(kb) * 64;
            const uint8_t* sptr = scales_ue8m0 + r * k_blocks + static_cast<size_t>(kb) * 2;
            const float s0 = ue8m0_to_f32(sptr[0]);
            const float s1 = ue8m0_to_f32(sptr[1]);
            for (int i = 0; i < 32; ++i) tmp[i]      = fp8_e4m3fn_to_f32(wptr[i])      * s0;
            for (int i = 0; i < 32; ++i) tmp[32 + i] = fp8_e4m3fn_to_f32(wptr[32 + i]) * s1;
            quantize_int8_g64_row_block(tmp, q_dst + lr * 64, &s_dst[lr]);
        }
    };

    size_t out_off = 0;
    if (interleaved_gate_up) {
        const uint32_t n_half = rows / 2u;
        for (uint32_t nb = 0; nb < n_half / 64u; ++nb) {
            uint32_t gate_rows[64], up_rows[64];
            for (uint32_t lr = 0; lr < 64; ++lr) {
                const uint32_t r = nb * 64u + lr;
                gate_rows[lr] = 2u * r;
                up_rows[lr]   = 2u * r + 1u;
            }
            for (uint32_t kb = 0; kb < k_tiles; ++kb) {
                emit_tile(gate_rows, kb, dst + out_off);
                out_off += INK5_INT8_G64_PKT_BYTES;
                emit_tile(up_rows, kb, dst + out_off);
                out_off += INK5_INT8_G64_PKT_BYTES;
            }
        }
    } else {
        for (uint32_t nb = 0; nb < rows / 64u; ++nb) {
            uint32_t r_ids[64];
            for (uint32_t lr = 0; lr < 64; ++lr) r_ids[lr] = nb * 64u + lr;
            for (uint32_t kb = 0; kb < k_tiles; ++kb) {
                emit_tile(r_ids, kb, dst + out_off);
                out_off += INK5_INT8_G64_PKT_BYTES;
            }
        }
    }
    return {};
}

Status dequantize_int8_g64_to_f32(
    const uint8_t* src, size_t src_bytes, uint32_t rows, uint32_t cols,
    bool interleaved_gate_up, float* dst_f32) noexcept
{
    if ((rows % 64u) != 0 || (cols % 64u) != 0 || (interleaved_gate_up && (rows % 128u) != 0)) {
        return make_error(ErrorCode::InvalidArgument, "INT8-g64 dequant dims invalid");
    }
    const uint32_t k_tiles = cols / 64u;
    const size_t needed = static_cast<size_t>(rows / 64u) * k_tiles * INK5_INT8_G64_PKT_BYTES;
    if (src_bytes < needed) {
        return make_error(ErrorCode::InvalidArgument, "INT8-g64 dequant src buffer too small");
    }

    auto read_tile = [&](const uint8_t* pkt, uint32_t row_base, uint32_t kb) {
        const auto* q_src = reinterpret_cast<const int8_t*>(pkt);
        const auto* s_src = reinterpret_cast<const uint16_t*>(pkt + 4096);
        for (uint32_t lr = 0; lr < 64; ++lr) {
            const float s = f16_to_f32(s_src[lr]);
            float* out = dst_f32 + static_cast<size_t>(row_base + lr) * cols + static_cast<size_t>(kb) * 64;
            for (int i = 0; i < 64; ++i) {
                out[i] = static_cast<float>(q_src[lr * 64 + i]) * s;
            }
        }
    };

    size_t in_off = 0;
    if (interleaved_gate_up) {
        const uint32_t n_half = rows / 2u;
        for (uint32_t nb = 0; nb < n_half / 64u; ++nb) {
            for (uint32_t kb = 0; kb < k_tiles; ++kb) {
                read_tile(src + in_off, nb * 64u, kb);
                in_off += INK5_INT8_G64_PKT_BYTES;
                read_tile(src + in_off, n_half + nb * 64u, kb);
                in_off += INK5_INT8_G64_PKT_BYTES;
            }
        }
    } else {
        for (uint32_t nb = 0; nb < rows / 64u; ++nb) {
            for (uint32_t kb = 0; kb < k_tiles; ++kb) {
                read_tile(src + in_off, nb * 64u, kb);
                in_off += INK5_INT8_G64_PKT_BYTES;
            }
        }
    }
    return {};
}

Status quantize_pack_w4_g64_from_bf16(
    const uint16_t* src_bf16, uint32_t rows, uint32_t cols,
    uint8_t* dst, size_t dst_bytes) noexcept
{
    if ((rows % 64u) != 0 || (cols % 64u) != 0) {
        return make_error(ErrorCode::InvalidArgument, "W4-g64 dims must be multiples of (64, 64)");
    }
    const uint32_t n_tiles = rows / 64u;
    const uint32_t k_tiles = cols / 64u;
    const size_t needed = static_cast<size_t>(n_tiles) * k_tiles * INK5_W4_G64_PKT_BYTES;
    if (dst_bytes < needed) {
        return make_error(ErrorCode::InvalidArgument, "W4-g64 dst buffer too small");
    }

    size_t out_off = 0;
    float tmp[64];
    for (uint32_t nb = 0; nb < n_tiles; ++nb) {
        for (uint32_t kb = 0; kb < k_tiles; ++kb) {
            uint8_t* pkt = dst + out_off;
            uint8_t* q_dst = pkt;
            auto* s_dst = reinterpret_cast<uint16_t*>(pkt + 2048);
            for (uint32_t lr = 0; lr < 64; ++lr) {
                const uint16_t* rptr = src_bf16 + static_cast<size_t>(nb * 64u + lr) * cols
                                     + static_cast<size_t>(kb) * 64;
                for (int i = 0; i < 64; ++i) tmp[i] = bf16_to_f32(rptr[i]);
                quantize_w4_g64_row_block(tmp, q_dst + lr * 32, &s_dst[lr]);
            }
            out_off += INK5_W4_G64_PKT_BYTES;
        }
    }
    return {};
}

Status dequantize_w4_g64_to_f32(
    const uint8_t* src, size_t src_bytes, uint32_t rows, uint32_t cols,
    float* dst_f32) noexcept
{
    if ((rows % 64u) != 0 || (cols % 64u) != 0) {
        return make_error(ErrorCode::InvalidArgument, "W4-g64 dequant dims must be multiples of (64, 64)");
    }
    const uint32_t n_tiles = rows / 64u;
    const uint32_t k_tiles = cols / 64u;
    const size_t needed = static_cast<size_t>(n_tiles) * k_tiles * INK5_W4_G64_PKT_BYTES;
    if (src_bytes < needed) {
        return make_error(ErrorCode::InvalidArgument, "W4-g64 dequant src buffer too small");
    }

    size_t in_off = 0;
    for (uint32_t nb = 0; nb < n_tiles; ++nb) {
        for (uint32_t kb = 0; kb < k_tiles; ++kb) {
            const uint8_t* pkt = src + in_off;
            const uint8_t* q_src = pkt;
            const auto* s_src = reinterpret_cast<const uint16_t*>(pkt + 2048);
            for (uint32_t lr = 0; lr < 64; ++lr) {
                const float s = f16_to_f32(s_src[lr]);
                float* out = dst_f32 + static_cast<size_t>(nb * 64u + lr) * cols + static_cast<size_t>(kb) * 64;
                for (int i = 0; i < 32; ++i) {
                    const uint8_t byte = q_src[lr * 32 + i];
                    out[i * 2 + 0] = static_cast<float>(sign_extend_i4(byte & 0x0Fu)) * s;
                    out[i * 2 + 1] = static_cast<float>(sign_extend_i4((byte >> 4) & 0x0Fu)) * s;
                }
            }
            in_off += INK5_W4_G64_PKT_BYTES;
        }
    }
    return {};
}

Status quantize_pack_arena3_row_wide_from_nvfp4(
    const uint8_t* w_packed, const uint8_t* scales_e4m3, float outer_scale,
    uint32_t rows, uint32_t cols, bool split_even_odd_gate_up,
    uint8_t* dst, size_t dst_bytes) noexcept
{
    if ((cols % 16u) != 0 || (split_even_odd_gate_up && (rows % 2u) != 0)) {
        return make_error(ErrorCode::InvalidArgument, "Arena 3 row-wide INT8 dims invalid");
    }
    if (!std::isfinite(outer_scale)) {
        return make_error(ErrorCode::InvalidArgument, "Arena 3 outer_scale is non-finite");
    }
    const size_t weight_bytes = static_cast<size_t>(rows) * cols;
    const size_t scale_bytes  = static_cast<size_t>(rows) * sizeof(float);
    if (dst_bytes < weight_bytes + scale_bytes) {
        return make_error(ErrorCode::InvalidArgument, "Arena 3 dst buffer too small");
    }

    auto* q_dst = reinterpret_cast<int8_t*>(dst);
    auto* s_dst = reinterpret_cast<float*>(dst + weight_bytes);
    const uint32_t k_half   = cols / 2u;
    const uint32_t k_blocks = cols / 16u;
    const uint32_t n_half   = rows / 2u;

    for (uint32_t out_r = 0; out_r < rows; ++out_r) {
        uint32_t src_r = out_r;
        if (split_even_odd_gate_up) {
            src_r = (out_r < n_half) ? (2u * out_r) : (2u * (out_r - n_half) + 1u);
        }
        const uint8_t* wp = w_packed + static_cast<size_t>(src_r) * k_half;
        const uint8_t* sp = scales_e4m3 + static_cast<size_t>(src_r) * k_blocks;
        // Pass 1 (zero-allocation): compute row max_abs directly from NVFP4 blocks
        float max_abs = 0.0f;
        for (uint32_t b = 0; b < k_blocks; ++b) {
            const float sc = fp8_e4m3fn_to_f32(sp[b]) * outer_scale;
            for (uint32_t j = 0; j < 8; ++j) {
                const uint8_t byte = wp[b * 8u + j];
                const float v0 = fp4_e2m1_to_f32(byte & 0x0Fu) * sc;
                const float v1 = fp4_e2m1_to_f32((byte >> 4) & 0x0Fu) * sc;
                max_abs = std::max(max_abs, std::max(std::fabs(v0), std::fabs(v1)));
            }
        }
        int8_t* qr = q_dst + static_cast<size_t>(out_r) * cols;
        if (max_abs == 0.0f || !std::isfinite(max_abs)) {
            std::memset(qr, 0, cols);
            s_dst[out_r] = 0.0f;
        } else {
            const float s = max_abs / 127.0f;
            const float inv_s = 1.0f / s;
            s_dst[out_r] = s;
            // Pass 2 (zero-allocation): symmetric INT8 quantize directly to output row
            for (uint32_t b = 0; b < k_blocks; ++b) {
                const float sc = fp8_e4m3fn_to_f32(sp[b]) * outer_scale;
                for (uint32_t j = 0; j < 8; ++j) {
                    const uint8_t byte = wp[b * 8u + j];
                    float q0 = std::nearbyintf((fp4_e2m1_to_f32(byte & 0x0Fu) * sc) * inv_s);
                    float q1 = std::nearbyintf((fp4_e2m1_to_f32((byte >> 4) & 0x0Fu) * sc) * inv_s);
                    if (q0 > 127.0f)  q0 = 127.0f;
                    if (q0 < -127.0f) q0 = -127.0f;
                    if (q1 > 127.0f)  q1 = 127.0f;
                    if (q1 < -127.0f) q1 = -127.0f;
                    qr[b * 16u + j * 2u + 0u] = static_cast<int8_t>(q0);
                    qr[b * 16u + j * 2u + 1u] = static_cast<int8_t>(q1);
                }
            }
        }
    }
    return {};
}

Status dequantize_arena3_row_wide_to_f32(
    const uint8_t* src, size_t src_bytes, uint32_t rows, uint32_t cols,
    float* dst_f32) noexcept
{
    const size_t weight_bytes = static_cast<size_t>(rows) * cols;
    const size_t scale_bytes  = static_cast<size_t>(rows) * sizeof(float);
    if (src_bytes < weight_bytes + scale_bytes) {
        return make_error(ErrorCode::InvalidArgument, "Arena 3 dequant src buffer too small");
    }
    const auto* q_src = reinterpret_cast<const int8_t*>(src);
    const auto* s_src = reinterpret_cast<const float*>(src + weight_bytes);
    for (uint32_t r = 0; r < rows; ++r) {
        const float s = s_src[r];
        const int8_t* qr = q_src + static_cast<size_t>(r) * cols;
        float* out = dst_f32 + static_cast<size_t>(r) * cols;
        for (uint32_t k = 0; k < cols; ++k) {
            out[k] = static_cast<float>(qr[k]) * s;
        }
    }
    return {};
}

// =============================================================================
// 2. Streaming Safetensors Reader (mmap + simdjson)
// =============================================================================
namespace {

struct SafetensorSlice {
    const uint8_t* data       = nullptr;
    size_t         byte_size  = 0;
    std::string    dtype;
    std::vector<uint32_t> shape;
};

class MappedSafetensors {
public:
    MappedSafetensors() = default;
    ~MappedSafetensors() { close(); }

    MappedSafetensors(const MappedSafetensors&) = delete;
    MappedSafetensors& operator=(const MappedSafetensors&) = delete;

    MappedSafetensors(MappedSafetensors&& o) noexcept
        : fd_(o.fd_), base_(o.base_), size_(o.size_), data_start_(o.data_start_),
          tensors_(std::move(o.tensors_)) {
        o.fd_ = -1; o.base_ = nullptr; o.size_ = 0; o.data_start_ = 0;
    }

    void close() noexcept {
        if (base_ != nullptr && size_ > 0) {
            ::munmap(base_, size_);
            base_ = nullptr;
            size_ = 0;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        tensors_.clear();
    }

    Status open(const std::string& path) {
        close();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            return make_error(ErrorCode::IoError,
                fmt::format("Failed to open safetensors '{}': {}", path, std::strerror(errno)));
        }
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size < 16) {
            return make_error(ErrorCode::IoError, fmt::format("Invalid safetensors size '{}'", path));
        }
        size_ = static_cast<size_t>(st.st_size);
        void* m = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (m == MAP_FAILED) {
            return make_error(ErrorCode::IoError,
                fmt::format("mmap failed for '{}': {}", path, std::strerror(errno)));
        }
        base_ = static_cast<uint8_t*>(m);

        uint64_t header_len = 0;
        std::memcpy(&header_len, base_, sizeof(uint64_t));
        if (8ULL + header_len > size_) {
            return make_error(ErrorCode::InvalidArgument, fmt::format("Corrupt safetensors header in '{}'", path));
        }
        data_start_ = 8u + static_cast<size_t>(header_len);

        simdjson::dom::parser parser;
        simdjson::padded_string padded(reinterpret_cast<const char*>(base_ + 8), static_cast<size_t>(header_len));
        simdjson::dom::element root;
        if (auto err = parser.parse(padded).get(root); err) {
            return make_error(ErrorCode::InvalidArgument,
                fmt::format("simdjson failed parsing safetensors header '{}': {}", path, simdjson::error_message(err)));
        }
        simdjson::dom::object obj;
        if (auto err = root.get_object().get(obj); err) {
            return make_error(ErrorCode::InvalidArgument, "Safetensors header root is not an object");
        }

        for (auto [key, val] : obj) {
            if (key == "__metadata__") continue;
            simdjson::dom::object tobj;
            if (val.get_object().get(tobj)) continue;

            std::string_view dt_sv;
            simdjson::dom::array shp_arr, off_arr;
            if (tobj["dtype"].get_string().get(dt_sv) ||
                tobj["shape"].get_array().get(shp_arr) ||
                tobj["data_offsets"].get_array().get(off_arr)) {
                return make_error(ErrorCode::InvalidArgument,
                    fmt::format("Malformed tensor entry '{}' in '{}'", key, path));
            }
            uint64_t s_off = 0, e_off = 0;
            size_t idx = 0;
            for (auto elem : off_arr) {
                uint64_t v = 0;
                if (elem.get_uint64().get(v)) {
                    return make_error(ErrorCode::InvalidArgument, "Bad data_offsets entry");
                }
                if (idx == 0) s_off = v;
                else if (idx == 1) e_off = v;
                ++idx;
            }
            if (idx != 2 || e_off < s_off || data_start_ + e_off > size_) {
                return make_error(ErrorCode::InvalidArgument,
                    fmt::format("Out-of-bounds data_offsets for '{}'", key));
            }
            SafetensorSlice sl{};
            sl.data      = base_ + data_start_ + s_off;
            sl.byte_size = static_cast<size_t>(e_off - s_off);
            sl.dtype     = std::string(dt_sv);
            for (auto dim_el : shp_arr) {
                uint64_t d = 0;
                if (dim_el.get_uint64().get(d)) {
                    return make_error(ErrorCode::InvalidArgument, "Bad shape dimension");
                }
                sl.shape.push_back(static_cast<uint32_t>(d));
            }
            tensors_.emplace(std::string(key), std::move(sl));
        }
        return {};
    }

    [[nodiscard]] const SafetensorSlice* find(const std::string& name) const noexcept {
        auto it = tensors_.find(name);
        return (it == tensors_.end()) ? nullptr : &it->second;
    }

    [[nodiscard]] const std::unordered_map<std::string, SafetensorSlice>& all() const noexcept {
        return tensors_;
    }

private:
    int      fd_         = -1;
    uint8_t* base_       = nullptr;
    size_t   size_       = 0;
    size_t   data_start_ = 0;
    std::unordered_map<std::string, SafetensorSlice> tensors_;
};

Status pwrite_all(int fd, const void* buf, size_t len, uint64_t offset) noexcept {
    const auto* p = static_cast<const uint8_t*>(buf);
    size_t written = 0;
    while (written < len) {
        const ssize_t n = ::pwrite(fd, p + written, len - written, static_cast<off_t>(offset + written));
        if (n < 0) {
            if (errno == EINTR) continue;
            return make_error(ErrorCode::IoError,
                fmt::format("pwrite failed at offset 0x{:x}: {}", offset + written, std::strerror(errno)));
        }
        written += static_cast<size_t>(n);
    }
    return {};
}

Result<std::vector<uint8_t>> slurp_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return make_error(ErrorCode::IoError, fmt::format("Failed to open '{}'", path));
    }
    const auto sz = ifs.tellg();
    if (sz < 0) return make_error(ErrorCode::IoError, fmt::format("Failed to stat '{}'", path));
    std::vector<uint8_t> out(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(out.data()), sz)) {
        return make_error(ErrorCode::IoError, fmt::format("Failed to read '{}'", path));
    }
    return out;
}

Result<Ink5ModelConfig> parse_model_config_json(const std::vector<uint8_t>& cfg_bytes, uint32_t tap_mode) {
    Ink5ModelConfig cfg = Ink5ModelConfig::default_inkling2_mini();
    cfg.mtp_tap_index_mode = tap_mode;

    simdjson::dom::parser parser;
    simdjson::padded_string padded(reinterpret_cast<const char*>(cfg_bytes.data()), cfg_bytes.size());
    simdjson::dom::element root;
    if (auto err = parser.parse(padded).get(root); err) {
        return make_error(ErrorCode::InvalidArgument,
            fmt::format("Failed to parse config.json: {}", simdjson::error_message(err)));
    }

    auto read_u32 = [](simdjson::dom::object obj, std::string_view key, uint32_t& dst) {
        uint64_t v = 0;
        if (!obj[key].get_uint64().get(v)) dst = static_cast<uint32_t>(v);
    };
    auto read_f32 = [](simdjson::dom::object obj, std::string_view key, float& dst) {
        double v = 0.0;
        if (!obj[key].get_double().get(v)) dst = static_cast<float>(v);
    };

    simdjson::dom::object root_obj;
    if (root.get_object().get(root_obj)) {
        return make_error(ErrorCode::InvalidArgument, "config.json root is not an object");
    }
    read_u32(root_obj, "eos_token_id", cfg.eos_token_id);

    simdjson::dom::object tc;
    if (!root_obj["text_config"].get_object().get(tc)) {
        read_u32(tc, "hidden_size", cfg.hidden_size);
        read_u32(tc, "num_hidden_layers", cfg.num_physical_layers);
        read_u32(tc, "vocab_size", cfg.vocab_size);
        read_u32(tc, "unpadded_vocab_size", cfg.unpadded_vocab_size);
        read_u32(tc, "num_attention_heads", cfg.num_attention_heads);
        read_u32(tc, "num_key_value_heads", cfg.num_kv_heads);
        read_u32(tc, "head_dim", cfg.head_dim);
        read_u32(tc, "d_rel", cfg.d_rel);
        read_u32(tc, "rel_extent", cfg.rel_extent);
        read_u32(tc, "sliding_window_size", cfg.sliding_window_size);
        read_u32(tc, "sconv_kernel_size", cfg.sconv_kernel_size);
        read_u32(tc, "n_layers_per_attn_res_block", cfg.n_layers_per_attn_res_blk);
        read_u32(tc, "n_routed_experts", cfg.n_routed_experts);
        read_u32(tc, "num_experts_per_tok", cfg.num_experts_per_tok);
        read_u32(tc, "intermediate_size", cfg.intermediate_size);
        read_u32(tc, "model_max_length", cfg.model_max_length);
        read_u32(tc, "log_scaling_n_floor", cfg.log_scaling_n_floor);
        read_f32(tc, "rms_norm_eps", cfg.rms_norm_eps);
        read_f32(tc, "qk_l2_clip_threshold", cfg.qk_l2_clip_threshold);
        read_f32(tc, "rel_l2_clip_threshold", cfg.rel_l2_clip_threshold);
        read_f32(tc, "log_scaling_alpha", cfg.log_scaling_alpha);
        read_f32(tc, "final_logit_softcapping", cfg.final_logit_softcapping);
        read_f32(tc, "mlp_gate_softcap", cfg.mlp_gate_softcap);
        read_f32(tc, "mlp_up_softcap", cfg.mlp_up_softcap);
        read_f32(tc, "route_scale", cfg.route_scale);

        simdjson::dom::array local_ids;
        if (!tc["local_layer_ids"].get_array().get(local_ids)) {
            uint32_t lmask = 0;
            for (auto el : local_ids) {
                uint64_t id = 0;
                if (!el.get_uint64().get(id) && id < 32) lmask |= (1u << id);
            }
            const uint32_t all_mask = (cfg.num_physical_layers >= 32)
                ? 0xFFFFFFFFu
                : ((1u << cfg.num_physical_layers) - 1u);
            cfg.local_layer_mask  = lmask;
            cfg.global_layer_mask = all_mask & (~lmask);
        }

        simdjson::dom::object lc;
        if (!tc["loop_config"].get_object().get(lc)) {
            read_u32(lc, "core_start", cfg.core_start);
            read_u32(lc, "core_end", cfg.core_end);
            read_u32(lc, "num_passes", cfg.num_passes);
            read_u32(lc, "gate_rank", cfg.gate_rank);
        }
        cfg.num_logical_visits = cfg.core_start
                               + (cfg.core_end - cfg.core_start) * cfg.num_passes
                               + (cfg.num_physical_layers - cfg.core_end);
        cfg.padded_lm_head_vocab = static_cast<uint32_t>(align_up(cfg.vocab_size, 128));
        if (cfg.unpadded_vocab_size < cfg.special_token_start + cfg.special_token_count) {
            cfg.special_token_start = (cfg.unpadded_vocab_size > 16) ? (cfg.unpadded_vocab_size - 16) : 0;
            cfg.special_token_count = cfg.unpadded_vocab_size - cfg.special_token_start;
        }
    }

    simdjson::dom::object vc;
    if (!root_obj["vision_config"].get_object().get(vc)) {
        read_u32(vc, "num_hidden_layers", cfg.vision_num_layers);
        read_u32(vc, "hidden_size", cfg.vision_hidden_size);
        read_u32(vc, "num_attention_heads", cfg.vision_num_heads);
        read_u32(vc, "native_patch_size", cfg.vision_native_patch_size);
        read_u32(vc, "adapter_merge_size", cfg.vision_adapter_merge_size);
        read_u32(vc, "projection_hidden_dim", cfg.vision_proj_hidden_dim);
        read_u32(vc, "posemb_grid_size", cfg.vision_posemb_grid_size);
        read_u32(vc, "temporal_patch_size", cfg.vision_temporal_patch_size);
        read_f32(vc, "layer_norm_eps", cfg.vision_layer_norm_eps);
    }

    simdjson::dom::object mc;
    if (!root_obj["mtp_config"].get_object().get(mc)) {
        read_u32(mc, "num_hidden_layers", cfg.mtp_num_layers);
        read_u32(mc, "intermediate_size", cfg.mtp_intermediate_size);
        read_u32(mc, "block_size", cfg.mtp_block_size);
        read_u32(mc, "markov_rank", cfg.mtp_markov_rank);
        read_u32(mc, "sliding_window_size", cfg.mtp_sliding_window_size);
        read_f32(mc, "rope_theta", cfg.mtp_rope_theta);
        simdjson::dom::array mloc;
        if (!mc["local_layer_ids"].get_array().get(mloc)) {
            uint32_t mm = 0;
            for (auto el : mloc) {
                uint64_t id = 0;
                if (!el.get_uint64().get(id) && id < 32) mm |= (1u << id);
            }
            cfg.mtp_local_layer_mask = mm;
        }
        simdjson::dom::array tarr;
        if (!mc["target_layer_ids"].get_array().get(tarr)) {
            size_t ti = 0;
            for (auto el : tarr) {
                uint64_t id = 0;
                if (!el.get_uint64().get(id) && ti < 4) cfg.mtp_target_layer_ids[ti++] = static_cast<uint32_t>(id);
            }
        }
    }

    return cfg;
}

// Build Top-32k vocabulary selection pinning all 60 special/tool tokens [199998..200057]
// plus ASCII / JSON delimiters from tokenizer.json, filling remainder with lowest-ID BPE tokens.
struct Top32kSelection {
    std::vector<uint32_t> lut;    // exact top_k_rows (multiple of 64; 32,768 on Inkling 2 Mini)
    std::vector<uint32_t> bitmap; // INK5_TOP32K_BITMAP_WORDS (6,272 u32s = 25,088 B)
};

Top32kSelection build_top32k_selection(const std::string& model_dir, const Ink5ModelConfig& cfg) {
    const uint32_t valid_vocab = cfg.unpadded_vocab_size;
    const uint32_t target_k    = std::min<uint32_t>(
        INK5_TOP32K_VOCAB, static_cast<uint32_t>((valid_vocab / 64u) * 64u));

    std::set<uint32_t> pinned;

    // 1. Unconditionally pin ALL special/tool/image tokens [special_token_start .. unpadded_vocab_size)
    //    On Inkling 2 Mini: ALL 60 tokens 199,998..200,057 (EOS 200006, <|end_message|> 200010, image 200054, etc.)
    for (uint32_t id = cfg.special_token_start;
         id < cfg.special_token_start + cfg.special_token_count && id < valid_vocab; ++id) {
        pinned.insert(id);
    }

    // 2. Pin ASCII single-character & JSON structural tokens if tokenizer.json is present
    const std::string tok_path = model_dir + "/tokenizer.json";
    if (std::filesystem::exists(tok_path)) {
        if (auto tok_bytes = slurp_file(tok_path); tok_bytes) {
            simdjson::dom::parser parser;
            simdjson::padded_string padded(reinterpret_cast<const char*>(tok_bytes->data()), tok_bytes->size());
            simdjson::dom::element root;
            if (!parser.parse(padded).get(root)) {
                simdjson::dom::object vocab;
                if (!root["model"]["vocab"].get_object().get(vocab)) {
                    static const std::unordered_set<std::string_view> kJsonTokens = {
                        "{", "}", "[", "]", ":", ",", "\"", "\\", "/", "-", ".", "_",
                        "true", "false", "null", "Ċ", "č", "ĉ", "Ġ",
                        "Ġ{", "Ġ}", "Ġ[", "Ġ]", "Ġ:", "Ġ\"", "\",", "\":", "},", "],",
                        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
                    };
                    for (auto [tok_str, id_el] : vocab) {
                        uint64_t tid = 0;
                        if (id_el.get_uint64().get(tid) || tid >= valid_vocab) continue;
                        if (tok_str.size() == 1 || kJsonTokens.count(tok_str) > 0) {
                            pinned.insert(static_cast<uint32_t>(tid));
                        }
                    }
                }
            }
        }
    }

    // 3. Fill remaining slots up to target_k with lowest-rank (highest-frequency) BPE tokens in [0..valid_vocab)
    for (uint32_t id = 0; id < valid_vocab && pinned.size() < target_k; ++id) {
        pinned.insert(id);
    }

    Top32kSelection sel;
    sel.lut.reserve(target_k);
    for (uint32_t id : pinned) {
        if (sel.lut.size() >= target_k) break;
        sel.lut.push_back(id);
    }
    // Pad with 0 only if synthetic mini-vocab < 64
    while (sel.lut.size() < target_k) {
        sel.lut.push_back(0);
    }

    const size_t bmp_words = std::max<size_t>(
        INK5_TOP32K_BITMAP_WORDS,
        align_up((static_cast<size_t>(valid_vocab) + 31u) / 32u * 4u, INK5_CACHELINE_BYTES) / 4u);
    sel.bitmap.assign(bmp_words, 0u);
    for (uint32_t id : sel.lut) {
        if (id < valid_vocab) {
            sel.bitmap[id >> 5] |= (1u << (id & 31u));
        }
    }
    return sel;
}

enum class JobKind : uint8_t {
    RawCopy,
    PrecompNvfp4OuterScale,
    AttnInt8G64,
    LmHeadPaddedBf16,
    LmHeadPaddedInt8G64,
    MtpW4G64,
    Top32kHeadW4G64,
    BufferCopy,
    ExpertNvfp4W13,
    ExpertNvfp4W2,
    ExpertMxfp8W13,
    ExpertMxfp8W2,
    ExpertCodaInt8G64W13,
    ExpertCodaInt8G64W2,
    Arena3MirrorW13,
    Arena3MirrorW2,
};

struct PackJob {
    JobKind        kind          = JobKind::RawCopy;
    uint32_t       arena_id      = 0;
    uint64_t       arena_offset  = 0;
    uint64_t       byte_size     = 0;
    const uint8_t* src0          = nullptr; // primary weights / tensor
    const uint8_t* src1          = nullptr; // scales or denom
    const uint8_t* src2          = nullptr; // amax
    uint32_t       dim0          = 0;       // rows / expert_idx / n_half
    uint32_t       dim1          = 0;       // cols / k_dim
    uint32_t       dim2          = 0;       // valid_rows or num_experts
    float          scalar_f32    = 0.0f;    // outer_scale / denom
    std::vector<uint8_t> inline_bytes;      // for derived LUT/bitmap
};

Ink5TensorRecord make_record(
    std::string_view name, uint32_t arena_id, uint32_t dtype_fmt,
    uint64_t arena_off, uint64_t byte_size,
    const std::vector<uint32_t>& shp, uint32_t q_group, uint32_t flags)
{
    Ink5TensorRecord r{};
    const size_t n = std::min(name.size(), sizeof(r.name) - 1);
    std::memcpy(r.name, name.data(), n);
    r.name[n]          = '\0';
    r.arena_id         = arena_id;
    r.dtype_format     = dtype_fmt;
    r.arena_offset     = arena_off;
    r.byte_size        = byte_size;
    for (size_t i = 0; i < std::min<size_t>(4, shp.size()); ++i) r.shape[i] = shp[i];
    r.quant_group_size = q_group;
    r.flags            = flags;
    return r;
}

uint32_t hf_dtype_to_ink5_fmt(std::string_view dt) noexcept {
    if (dt == "F32")  return INK5_FMT_F32;
    if (dt == "BF16") return INK5_FMT_BF16;
    if (dt == "F16")  return INK5_FMT_FP16;
    return INK5_FMT_BF16;
}

bool is_mtp_w4_body_tensor(std::string_view name) noexcept {
    static constexpr std::string_view kSuffixes[] = {
        "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
        "self_attn.k_proj_ctx.weight", "self_attn.v_proj_ctx.weight", "self_attn.o_proj.weight",
        "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
    };
    for (auto suf : kSuffixes) {
        if (name.ends_with(suf)) return true;
    }
    return false;
}

} // namespace

// =============================================================================
// 3. Main Streaming Packer: pack_hf_to_ink5
// =============================================================================
Result<Ink5PackStats> pack_hf_to_ink5(const Ink5PackOptions& opts) {
    const auto t_start = std::chrono::steady_clock::now();

    if (opts.model_dir.empty()) {
        return make_error(ErrorCode::InvalidArgument, "model_dir is required");
    }
    if (!opts.dry_run && opts.output_path.empty()) {
        return make_error(ErrorCode::InvalidArgument, "output_path is required unless dry_run is set");
    }

    // 1. Read config.json & optional hf_quant_config.json -> Ink5ModelConfig + config_sha256
    auto cfg_bytes = slurp_file(opts.model_dir + "/config.json");
    if (!cfg_bytes) return std::unexpected(cfg_bytes.error());

    auto cfg_res = parse_model_config_json(*cfg_bytes, opts.mtp_tap_index_mode);
    if (!cfg_res) return std::unexpected(cfg_res.error());
    Ink5ModelConfig cfg = *cfg_res;

    std::vector<uint8_t> sha_input = *cfg_bytes;
    if (auto hq_bytes = slurp_file(opts.model_dir + "/hf_quant_config.json"); hq_bytes) {
        sha_input.insert(sha_input.end(), hq_bytes->begin(), hq_bytes->end());
    }
    const auto cfg_sha256 = sha256_bytes(sha_input.data(), sha_input.size());

    // 2. Open main safetensors shard(s) and optional mtp.safetensors via mmap
    std::vector<MappedSafetensors> main_shards;
    std::vector<std::string> shard_files;
    const std::string idx_path = opts.model_dir + "/model.safetensors.index.json";
    if (std::filesystem::exists(idx_path)) {
        auto idx_bytes = slurp_file(idx_path);
        if (!idx_bytes) return std::unexpected(idx_bytes.error());
        simdjson::dom::parser parser;
        simdjson::padded_string padded(reinterpret_cast<const char*>(idx_bytes->data()), idx_bytes->size());
        simdjson::dom::element root;
        if (auto err = parser.parse(padded).get(root); err) {
            return make_error(ErrorCode::InvalidArgument, "Failed to parse model.safetensors.index.json");
        }
        simdjson::dom::object wm;
        if (!root["weight_map"].get_object().get(wm)) {
            std::set<std::string> unique_files;
            for (auto [k, v] : wm) {
                std::string_view fn;
                if (!v.get_string().get(fn)) unique_files.emplace(fn);
            }
            shard_files.assign(unique_files.begin(), unique_files.end());
        }
    }
    if (shard_files.empty()) {
        if (std::filesystem::exists(opts.model_dir + "/model-00001-of-00001.safetensors")) {
            shard_files.push_back("model-00001-of-00001.safetensors");
        } else if (std::filesystem::exists(opts.model_dir + "/model.safetensors")) {
            shard_files.push_back("model.safetensors");
        } else {
            return make_error(ErrorCode::NotFound, "No model*.safetensors found in model_dir");
        }
    }

    main_shards.reserve(shard_files.size());
    std::unordered_map<std::string, const SafetensorSlice*> main_map;
    for (const auto& sf : shard_files) {
        MappedSafetensors ms;
        if (auto st = ms.open(opts.model_dir + "/" + sf); !st) return std::unexpected(st.error());
        main_shards.push_back(std::move(ms));
    }
    for (const auto& ms : main_shards) {
        for (const auto& [k, sl] : ms.all()) {
            main_map.emplace(k, &sl);
        }
    }

    MappedSafetensors mtp_shard;
    const bool has_mtp = std::filesystem::exists(opts.model_dir + "/mtp.safetensors");
    if (has_mtp) {
        if (auto st = mtp_shard.open(opts.model_dir + "/mtp.safetensors"); !st) {
            return std::unexpected(st.error());
        }
    }

    // Detect actual nvfp4_layer_end from checkpoint tensors (first layer without w13_weight_amax)
    uint32_t detected_nvfp4_end = 0;
    for (uint32_t l = 0; l < cfg.num_physical_layers; ++l) {
        if (main_map.count(fmt::format("model.llm.layers.{}.mlp.experts.w13_weight_amax", l)) > 0) {
            detected_nvfp4_end = l + 1;
        }
    }
    cfg.nvfp4_layer_end = detected_nvfp4_end;

    const bool is_turbo   = (opts.profile == PrecisionProfile::TurboSafe);
    const bool do_dspark_w4 = has_mtp && is_turbo && opts.dspark_w4;
    const bool has_vision = std::any_of(main_map.begin(), main_map.end(),
        [](const auto& kv) { return kv.first.starts_with("model.visual."); });

    // Top-32k selection (derived when turbo-safe + DSpark W4)
    Top32kSelection top32k;
    if (do_dspark_w4) {
        top32k = build_top32k_selection(opts.model_dir, cfg);
        cfg.mtp_top_k_head_vocab = static_cast<uint32_t>(top32k.lut.size());
    } else {
        cfg.mtp_top_k_head_vocab = 0;
    }

    // =========================================================================
    // 3. Plan Exact 16 KiB-Aligned Arenas, Sub-Regions, Manifest Records & Jobs
    // =========================================================================
    std::vector<Ink5TensorRecord> records;
    std::vector<PackJob>          jobs;
    std::vector<Ink5SubRegionEntry> subregions;
    records.reserve(1400);
    jobs.reserve(4096);

    auto get_main = [&](const std::string& key) -> Result<const SafetensorSlice*> {
        auto it = main_map.find(key);
        if (it == main_map.end()) {
            return make_error(ErrorCode::NotFound, fmt::format("Checkpoint missing tensor '{}'", key));
        }
        return it->second;
    };

    // --- ARENA 0 (0A..0G, Prelude-First) ---
    uint64_t a0_off = 0;
    const uint32_t a0_rec_start = static_cast<uint32_t>(records.size());

    auto add_raw_main = [&](uint32_t arena_id, uint64_t& cursor, const std::string& key, uint32_t tflags) -> Status {
        auto sl = get_main(key);
        if (!sl) return std::unexpected(sl.error());
        const uint64_t sz = (*sl)->byte_size;
        records.push_back(make_record(key, arena_id, hf_dtype_to_ink5_fmt((*sl)->dtype),
                                      cursor, sz, (*sl)->shape, 0, tflags));
        PackJob j{};
        j.kind         = JobKind::RawCopy;
        j.arena_id     = arena_id;
        j.arena_offset = cursor;
        j.byte_size    = sz;
        j.src0         = (*sl)->data;
        jobs.push_back(std::move(j));
        cursor = align_up(cursor + sz, INK5_CACHELINE_BYTES);
        return {};
    };

    // 0A: ProtectedFP32 Spine
    {
        const uint64_t s_start = a0_off;
        std::vector<std::string> f32_keys;
        for (const auto& [k, sl] : main_map) {
            if (k.starts_with("model.llm.attn_res.") ||
                k.starts_with("model.llm.middle_cycle_cross_pass_") ||
                k.ends_with(".mlp.gate.bias")) {
                f32_keys.push_back(k);
            }
        }
        std::sort(f32_keys.begin(), f32_keys.end());
        for (const auto& k : f32_keys) {
            if (auto st = add_raw_main(INK5_ARENA_0_CONTROL_DENSE, a0_off, k, INK5_TFLAG_LOCKED_CONTROL); !st) {
                return std::unexpected(st.error());
            }
        }
        // NVFP4 precomputed outer_scale (= amax / outer_scale_denominator) + raw amax & denom
        for (uint32_t l = 0; l < cfg.nvfp4_layer_end; ++l) {
            for (std::string_view w : {"w13", "w2"}) {
                const std::string k_amax = fmt::format("model.llm.layers.{}.mlp.experts.{}_weight_amax", l, w);
                const std::string k_den  = fmt::format("model.llm.layers.{}.mlp.experts.{}_weight_outer_scale_denominator", l, w);
                const std::string k_out  = fmt::format("model.llm.layers.{}.mlp.experts.{}_outer_scale", l, w);
                auto sl_amax = get_main(k_amax);
                auto sl_den  = get_main(k_den);
                if (!sl_amax) return std::unexpected(sl_amax.error());
                if (!sl_den)  return std::unexpected(sl_den.error());
                if ((*sl_den)->byte_size < sizeof(float)) {
                    return make_error(ErrorCode::InvalidArgument,
                        fmt::format("NVFP4 outer_scale_denominator '{}' too small ({} B)", k_den, (*sl_den)->byte_size));
                }
                float denom = 0.0f;
                std::memcpy(&denom, (*sl_den)->data, sizeof(float));
                if (!(denom > 0.0f) || !std::isfinite(denom)) {
                    return make_error(ErrorCode::InvalidArgument,
                        fmt::format("Invalid NVFP4 outer_scale_denominator '{}' value: {}", k_den, denom));
                }

                // Precomputed outer_scale [E] F32
                const uint64_t os_sz = (*sl_amax)->byte_size;
                records.push_back(make_record(k_out, INK5_ARENA_0_CONTROL_DENSE, INK5_FMT_F32,
                                              a0_off, os_sz, (*sl_amax)->shape, 0,
                                              INK5_TFLAG_LOCKED_CONTROL | INK5_TFLAG_DERIVED));
                PackJob pj{};
                pj.kind         = JobKind::PrecompNvfp4OuterScale;
                pj.arena_id     = INK5_ARENA_0_CONTROL_DENSE;
                pj.arena_offset = a0_off;
                pj.byte_size    = os_sz;
                pj.src0         = (*sl_amax)->data;
                pj.src1         = (*sl_den)->data;
                pj.dim0         = cfg.n_routed_experts;
                jobs.push_back(std::move(pj));
                a0_off = align_up(a0_off + os_sz, INK5_CACHELINE_BYTES);

                // Raw amax & denominator preserved verbatim
                if (auto st = add_raw_main(INK5_ARENA_0_CONTROL_DENSE, a0_off, k_amax, INK5_TFLAG_LOCKED_CONTROL); !st)
                    return std::unexpected(st.error());
                if (auto st = add_raw_main(INK5_ARENA_0_CONTROL_DENSE, a0_off, k_den, INK5_TFLAG_LOCKED_CONTROL); !st)
                    return std::unexpected(st.error());
            }
        }
        a0_off = align_up(a0_off, INK5_PAGE_BYTES);
        subregions.push_back({INK5_ARENA_0_CONTROL_DENSE, INK5_SUB_0A_PROTECTED_FP32, s_start, a0_off - s_start,
                              INK5_SUBFLAG_PRELUDE_BOOT_CRITICAL | INK5_SUBFLAG_LOCKED_CONTROL_PLANE});
    }

    // 0B: Embeddings & Global Norms
    {
        const uint64_t s_start = a0_off;
        for (const char* k : {"model.llm.embed.weight", "model.llm.embed_norm.weight", "model.llm.norm.weight"}) {
            if (auto st = add_raw_main(INK5_ARENA_0_CONTROL_DENSE, a0_off, k, INK5_TFLAG_LOCKED_CONTROL); !st) {
                return std::unexpected(st.error());
            }
        }
        a0_off = align_up(a0_off, INK5_PAGE_BYTES);
        subregions.push_back({INK5_ARENA_0_CONTROL_DENSE, INK5_SUB_0B_EMBEDDINGS_NORMS, s_start, a0_off - s_start,
                              INK5_SUBFLAG_PRELUDE_BOOT_CRITICAL | INK5_SUBFLAG_LOCKED_CONTROL_PLANE});
    }

    // Helper: pack Dense & Control Plane for a range of physical layers [l_begin, l_end)
    auto plan_dense_layers = [&](uint32_t sub_id, uint32_t l_begin, uint32_t l_end, uint64_t sub_flags) -> Status {
        const uint64_t s_start = a0_off;
        for (uint32_t l = l_begin; l < l_end; ++l) {
            const std::string pfx = fmt::format("model.llm.layers.{}", l);
            const bool is_glob = ((cfg.global_layer_mask >> l) & 1u) != 0;
            const bool is_core = (l >= cfg.core_start && l < cfg.core_end);

            std::vector<std::string> locked_keys;
            if (is_glob) {
                locked_keys.push_back(pfx + ".q_input_norm.weight");
                locked_keys.push_back(pfx + ".k_input_norm.weight");
                locked_keys.push_back(pfx + ".v_input_norm.weight");
            } else {
                locked_keys.push_back(pfx + ".attn_norm.weight");
            }
            locked_keys.push_back(pfx + ".mlp_norm.weight");
            locked_keys.push_back(pfx + ".attn_sconv.weight");
            locked_keys.push_back(pfx + ".mlp_sconv.weight");
            if (is_glob) {
                locked_keys.push_back(pfx + ".attn.k_sconv.static_w");
                locked_keys.push_back(pfx + ".attn.k_sconv.weight_proj");
                locked_keys.push_back(pfx + ".attn.v_sconv.static_w");
                locked_keys.push_back(pfx + ".attn.v_sconv.weight_proj");
            } else {
                locked_keys.push_back(pfx + ".attn.k_sconv.weight");
                locked_keys.push_back(pfx + ".attn.v_sconv.weight");
            }
            locked_keys.push_back(pfx + ".attn.wr_du.weight");
            locked_keys.push_back(pfx + ".attn.rel_l2_clip.scale");
            locked_keys.push_back(pfx + ".attn.rel_logits_proj.proj");
            locked_keys.push_back(pfx + ".attn.q_l2_clip.scale");
            locked_keys.push_back(pfx + ".attn.attn_sink_proj.weight");
            locked_keys.push_back(pfx + ".mlp.gate.weight");
            if (is_core) {
                for (std::string_view c : {"attn", "k", "v", "mlp"}) {
                    locked_keys.push_back(fmt::format("{}.controllers.{}.down_weight", pfx, c));
                    locked_keys.push_back(fmt::format("{}.controllers.{}.forget_weight", pfx, c));
                    locked_keys.push_back(fmt::format("{}.controllers.{}.gain_weight", pfx, c));
                }
            }
            for (const auto& k : locked_keys) {
                if (auto st = add_raw_main(INK5_ARENA_0_CONTROL_DENSE, a0_off, k, INK5_TFLAG_LOCKED_CONTROL); !st) {
                    return std::unexpected(st.error());
                }
            }

            // 5 Attention Q/G/K/V/O Projections (BF16 in exact; INT8-g64 64x64 in turbo-safe)
            const std::array<std::string, 5> attn_keys = {
                pfx + ".attn.wq_du.weight",
                pfx + ".attn.gate_attn.weight",
                pfx + ".attn.wk_dv.weight",
                pfx + ".attn.wv_dv.weight",
                pfx + ".attn.wo_ud.weight",
            };
            for (const auto& ak : attn_keys) {
                auto sl = get_main(ak);
                if (!sl) return std::unexpected(sl.error());
                if ((*sl)->shape.size() != 2) {
                    return make_error(ErrorCode::InvalidArgument, fmt::format("Expected 2D weight '{}'", ak));
                }
                const uint32_t rows = (*sl)->shape[0];
                const uint32_t cols = (*sl)->shape[1];
                if (is_turbo && (rows % 64u) == 0 && (cols % 64u) == 0) {
                    const uint64_t sz = static_cast<uint64_t>(rows / 64u) * (cols / 64u) * INK5_INT8_G64_PKT_BYTES;
                    records.push_back(make_record(ak, INK5_ARENA_0_CONTROL_DENSE, INK5_FMT_INT8_G64_PKT_64x64,
                                                  a0_off, sz, (*sl)->shape, 64, 0));
                    PackJob j{};
                    j.kind         = JobKind::AttnInt8G64;
                    j.arena_id     = INK5_ARENA_0_CONTROL_DENSE;
                    j.arena_offset = a0_off;
                    j.byte_size    = sz;
                    j.src0         = (*sl)->data;
                    j.dim0         = rows;
                    j.dim1         = cols;
                    jobs.push_back(std::move(j));
                    a0_off = align_up(a0_off + sz, INK5_CACHELINE_BYTES);
                } else {
                    if (auto st = add_raw_main(INK5_ARENA_0_CONTROL_DENSE, a0_off, ak, 0); !st) {
                        return std::unexpected(st.error());
                    }
                }
            }
        }
        a0_off = align_up(a0_off, INK5_PAGE_BYTES);
        subregions.push_back({INK5_ARENA_0_CONTROL_DENSE, sub_id, s_start, a0_off - s_start, sub_flags});
        return {};
    };

    // 0C Prelude, 0D Core, 0E Coda
    if (auto st = plan_dense_layers(INK5_SUB_0C_PRELUDE_L0_L5, 0, cfg.core_start, INK5_SUBFLAG_PRELUDE_BOOT_CRITICAL); !st)
        return std::unexpected(st.error());
    const uint64_t a0_prelude_prefix = a0_off; // 0A + 0B + 0C contiguous prefix!

    if (auto st = plan_dense_layers(INK5_SUB_0D_CORE_L6_L17, cfg.core_start, cfg.core_end, 0); !st)
        return std::unexpected(st.error());
    if (auto st = plan_dense_layers(INK5_SUB_0E_CODA_L18_L23, cfg.core_end, cfg.num_physical_layers, 0); !st)
        return std::unexpected(st.error());

    // 0F: 201k LM Head padded to 201,088 rows with zeros for >= unpadded_vocab_size (200,058)
    {
        const uint64_t s_start = a0_off;
        auto sl = get_main("model.llm.unembed.weight");
        if (!sl) return std::unexpected(sl.error());
        const uint32_t padded_rows = cfg.padded_lm_head_vocab;
        const uint32_t cols        = (*sl)->shape[1];
        const std::vector<uint32_t> shp = {padded_rows, cols};

        if (is_turbo && (padded_rows % 64u) == 0 && (cols % 64u) == 0) {
            const uint64_t sz = static_cast<uint64_t>(padded_rows / 64u) * (cols / 64u) * INK5_INT8_G64_PKT_BYTES;
            records.push_back(make_record("model.llm.unembed.weight", INK5_ARENA_0_CONTROL_DENSE,
                                          INK5_FMT_INT8_G64_PKT_64x64, a0_off, sz, shp, 64, INK5_TFLAG_PADDED_ROWS));
            PackJob j{};
            j.kind         = JobKind::LmHeadPaddedInt8G64;
            j.arena_id     = INK5_ARENA_0_CONTROL_DENSE;
            j.arena_offset = a0_off;
            j.byte_size    = sz;
            j.src0         = (*sl)->data;
            j.dim0         = padded_rows;
            j.dim1         = cols;
            j.dim2         = std::min(cfg.unpadded_vocab_size, (*sl)->shape[0]);
            jobs.push_back(std::move(j));
            a0_off = align_up(a0_off + sz, INK5_CACHELINE_BYTES);
        } else {
            const uint64_t sz = static_cast<uint64_t>(padded_rows) * cols * sizeof(uint16_t);
            records.push_back(make_record("model.llm.unembed.weight", INK5_ARENA_0_CONTROL_DENSE,
                                          INK5_FMT_BF16, a0_off, sz, shp, 0, INK5_TFLAG_PADDED_ROWS));
            PackJob j{};
            j.kind         = JobKind::LmHeadPaddedBf16;
            j.arena_id     = INK5_ARENA_0_CONTROL_DENSE;
            j.arena_offset = a0_off;
            j.byte_size    = sz;
            j.src0         = (*sl)->data;
            j.dim0         = padded_rows;
            j.dim1         = cols;
            j.dim2         = std::min(cfg.unpadded_vocab_size, (*sl)->shape[0]);
            jobs.push_back(std::move(j));
            a0_off = align_up(a0_off + sz, INK5_CACHELINE_BYTES);
        }
        a0_off = align_up(a0_off, INK5_PAGE_BYTES);
        subregions.push_back({INK5_ARENA_0_CONTROL_DENSE, INK5_SUB_0F_LM_HEAD_201088, s_start, a0_off - s_start, 0});
    }

    // 0G: DSpark / MTP (mtp.safetensors)
    if (has_mtp) {
        const uint64_t s_start = a0_off;
        std::vector<std::string> mtp_keys;
        mtp_keys.reserve(mtp_shard.all().size());
        for (const auto& [k, _] : mtp_shard.all()) mtp_keys.push_back(k);
        std::sort(mtp_keys.begin(), mtp_keys.end());

        for (const auto& k : mtp_keys) {
            const SafetensorSlice* sl = mtp_shard.find(k);
            const std::string rec_name = "mtp." + k;
            const bool quant_w4 = do_dspark_w4 && is_mtp_w4_body_tensor(k)
                               && sl->shape.size() == 2
                               && (sl->shape[0] % 64u) == 0
                               && (sl->shape[1] % 64u) == 0;
            if (quant_w4) {
                const uint32_t rows = sl->shape[0];
                const uint32_t cols = sl->shape[1];
                const uint64_t sz = static_cast<uint64_t>(rows / 64u) * (cols / 64u) * INK5_W4_G64_PKT_BYTES;
                records.push_back(make_record(rec_name, INK5_ARENA_0_CONTROL_DENSE, INK5_FMT_W4_G64_PKT_64x64,
                                              a0_off, sz, sl->shape, 64, 0));
                PackJob j{};
                j.kind         = JobKind::MtpW4G64;
                j.arena_id     = INK5_ARENA_0_CONTROL_DENSE;
                j.arena_offset = a0_off;
                j.byte_size    = sz;
                j.src0         = sl->data;
                j.dim0         = rows;
                j.dim1         = cols;
                jobs.push_back(std::move(j));
                a0_off = align_up(a0_off + sz, INK5_CACHELINE_BYTES);
            } else {
                const uint64_t sz = sl->byte_size;
                records.push_back(make_record(rec_name, INK5_ARENA_0_CONTROL_DENSE, hf_dtype_to_ink5_fmt(sl->dtype),
                                              a0_off, sz, sl->shape, 0, INK5_TFLAG_LOCKED_CONTROL));
                PackJob j{};
                j.kind         = JobKind::RawCopy;
                j.arena_id     = INK5_ARENA_0_CONTROL_DENSE;
                j.arena_offset = a0_off;
                j.byte_size    = sz;
                j.src0         = sl->data;
                jobs.push_back(std::move(j));
                a0_off = align_up(a0_off + sz, INK5_CACHELINE_BYTES);
            }
        }

        // Derived Top-32k W4-g64 Draft Head + Remap LUT + xgrammar Bitmap (turbo-safe)
        if (do_dspark_w4 && !top32k.lut.empty()) {
            auto sl_unemb = get_main("model.llm.unembed.weight");
            if (!sl_unemb) return std::unexpected(sl_unemb.error());
            const uint32_t topk_rows = static_cast<uint32_t>(top32k.lut.size());
            const uint32_t cols      = (*sl_unemb)->shape[1];

            // Top-32k W4-g64 head
            const uint64_t head_sz = static_cast<uint64_t>(topk_rows / 64u) * (cols / 64u) * INK5_W4_G64_PKT_BYTES;
            records.push_back(make_record("mtp.derived.top32k_head.weight", INK5_ARENA_0_CONTROL_DENSE,
                                          INK5_FMT_W4_G64_PKT_64x64, a0_off, head_sz, {topk_rows, cols}, 64,
                                          INK5_TFLAG_DERIVED));
            PackJob jh{};
            jh.kind         = JobKind::Top32kHeadW4G64;
            jh.arena_id     = INK5_ARENA_0_CONTROL_DENSE;
            jh.arena_offset = a0_off;
            jh.byte_size    = head_sz;
            jh.src0         = (*sl_unemb)->data;
            jh.dim0         = topk_rows;
            jh.dim1         = cols;
            jh.inline_bytes.resize(top32k.lut.size() * sizeof(uint32_t));
            std::memcpy(jh.inline_bytes.data(), top32k.lut.data(), jh.inline_bytes.size());
            jobs.push_back(std::move(jh));
            a0_off = align_up(a0_off + head_sz, INK5_CACHELINE_BYTES);

            // Remap LUT [topk_rows] U32
            const uint64_t lut_sz = top32k.lut.size() * sizeof(uint32_t);
            records.push_back(make_record("mtp.derived.top32k_remap_lut", INK5_ARENA_0_CONTROL_DENSE,
                                          INK5_FMT_U32, a0_off, lut_sz, {topk_rows}, 0,
                                          INK5_TFLAG_DERIVED | INK5_TFLAG_LOCKED_CONTROL));
            PackJob jl{};
            jl.kind         = JobKind::BufferCopy;
            jl.arena_id     = INK5_ARENA_0_CONTROL_DENSE;
            jl.arena_offset = a0_off;
            jl.byte_size    = lut_sz;
            jl.inline_bytes.resize(lut_sz);
            std::memcpy(jl.inline_bytes.data(), top32k.lut.data(), lut_sz);
            jobs.push_back(std::move(jl));
            a0_off = align_up(a0_off + lut_sz, INK5_CACHELINE_BYTES);

            // Bitmap [6272] U32 (200,058 bits)
            const uint64_t bmp_sz = top32k.bitmap.size() * sizeof(uint32_t);
            records.push_back(make_record("mtp.derived.top32k_bitmap", INK5_ARENA_0_CONTROL_DENSE,
                                          INK5_FMT_U32, a0_off, bmp_sz, {static_cast<uint32_t>(top32k.bitmap.size())}, 0,
                                          INK5_TFLAG_DERIVED | INK5_TFLAG_LOCKED_CONTROL));
            PackJob jb{};
            jb.kind         = JobKind::BufferCopy;
            jb.arena_id     = INK5_ARENA_0_CONTROL_DENSE;
            jb.arena_offset = a0_off;
            jb.byte_size    = bmp_sz;
            jb.inline_bytes.resize(bmp_sz);
            std::memcpy(jb.inline_bytes.data(), top32k.bitmap.data(), bmp_sz);
            jobs.push_back(std::move(jb));
            a0_off = align_up(a0_off + bmp_sz, INK5_CACHELINE_BYTES);
        }

        a0_off = align_up(a0_off, INK5_PAGE_BYTES);
        subregions.push_back({INK5_ARENA_0_CONTROL_DENSE, INK5_SUB_0G_DSPARK_MTP, s_start, a0_off - s_start, 0});
    }

    const uint64_t a0_size      = align_up(a0_off, INK5_PAGE_BYTES);
    const uint32_t a0_rec_count = static_cast<uint32_t>(records.size()) - a0_rec_start;

    // --- ARENA 1: MoE Experts (1A..1D, Prelude-First) ---
    uint64_t a1_off = 0;
    uint64_t a1_prelude_prefix = 0;
    const uint32_t a1_rec_start = static_cast<uint32_t>(records.size());

    auto plan_moe_range = [&](uint32_t sub_id, uint32_t l_begin, uint32_t l_end, uint64_t sub_flags) -> Status {
        if (l_begin >= l_end) return {};
        const uint64_t s_start = a1_off;
        for (uint32_t l = l_begin; l < l_end; ++l) {
            const std::string pfx = fmt::format("model.llm.layers.{}.mlp.experts", l);
            const bool is_nvfp4 = (l < cfg.nvfp4_layer_end);
            auto sl_w13 = get_main(pfx + ".w13_weight");
            auto sl_s13 = get_main(pfx + ".w13_weight_scale");
            auto sl_w2  = get_main(pfx + ".w2_weight");
            auto sl_s2  = get_main(pfx + ".w2_weight_scale");
            if (!sl_w13 || !sl_s13 || !sl_w2 || !sl_s2) {
                return make_error(ErrorCode::NotFound, fmt::format("Missing MoE expert weights/scales on L{}", l));
            }
            const uint32_t E      = (*sl_w13)->shape[0];
            const uint32_t n_half = (*sl_w13)->shape[1] / 2u; // 1152
            const uint32_t d_mod  = (*sl_w2)->shape[1];       // 2304

            if (is_nvfp4) {
                const uint64_t e_w13_sz = static_cast<uint64_t>(n_half / 32u) * (d_mod / 64u) * 2u * INK5_NVFP4_PKT_BYTES;
                const uint64_t tot_w13  = e_w13_sz * E;
                records.push_back(make_record(pfx + ".w13_weight", INK5_ARENA_1_MOE_EXPERTS,
                                              INK5_FMT_NVFP4_PKT_32x64, a1_off, tot_w13,
                                              {E, 2u * n_half, d_mod}, 16, INK5_TFLAG_INTERLEAVED_GATE_UP));
                const size_t src_w13_stride = static_cast<size_t>(2u * n_half) * (d_mod / 2u);
                const size_t src_s13_stride = static_cast<size_t>(2u * n_half) * (d_mod / 16u);
                for (uint32_t e = 0; e < E; ++e) {
                    PackJob j{};
                    j.kind         = JobKind::ExpertNvfp4W13;
                    j.arena_id     = INK5_ARENA_1_MOE_EXPERTS;
                    j.arena_offset = a1_off + e * e_w13_sz;
                    j.byte_size    = e_w13_sz;
                    j.src0         = (*sl_w13)->data + e * src_w13_stride;
                    j.src1         = (*sl_s13)->data + e * src_s13_stride;
                    j.dim0         = n_half;
                    j.dim1         = d_mod;
                    jobs.push_back(std::move(j));
                }
                a1_off = align_up(a1_off + tot_w13, INK5_CACHELINE_BYTES);

                const uint64_t e_w2_sz = static_cast<uint64_t>(d_mod / 32u) * (n_half / 64u) * INK5_NVFP4_PKT_BYTES;
                const uint64_t tot_w2  = e_w2_sz * E;
                records.push_back(make_record(pfx + ".w2_weight", INK5_ARENA_1_MOE_EXPERTS,
                                              INK5_FMT_NVFP4_PKT_32x64, a1_off, tot_w2,
                                              {E, d_mod, n_half}, 16, 0));
                const size_t src_w2_stride = static_cast<size_t>(d_mod) * (n_half / 2u);
                const size_t src_s2_stride = static_cast<size_t>(d_mod) * (n_half / 16u);
                for (uint32_t e = 0; e < E; ++e) {
                    PackJob j{};
                    j.kind         = JobKind::ExpertNvfp4W2;
                    j.arena_id     = INK5_ARENA_1_MOE_EXPERTS;
                    j.arena_offset = a1_off + e * e_w2_sz;
                    j.byte_size    = e_w2_sz;
                    j.src0         = (*sl_w2)->data + e * src_w2_stride;
                    j.src1         = (*sl_s2)->data + e * src_s2_stride;
                    j.dim0         = d_mod;
                    j.dim1         = n_half;
                    jobs.push_back(std::move(j));
                }
                a1_off = align_up(a1_off + tot_w2, INK5_CACHELINE_BYTES);
            } else {
                // MXFP8 (exact) or INT8-g64 (turbo-safe): identical 4,224 B 64x64 packet size!
                const uint32_t fmt_8 = is_turbo ? INK5_FMT_INT8_G64_PKT_64x64 : INK5_FMT_MXFP8_PKT_64x64;
                const uint32_t qg_8  = is_turbo ? 64u : 32u;

                const uint64_t e_w13_sz = static_cast<uint64_t>(n_half / 64u) * (d_mod / 64u) * 2u * INK5_MXFP8_PKT_BYTES;
                const uint64_t tot_w13  = e_w13_sz * E;
                records.push_back(make_record(pfx + ".w13_weight", INK5_ARENA_1_MOE_EXPERTS,
                                              fmt_8, a1_off, tot_w13,
                                              {E, 2u * n_half, d_mod}, qg_8, INK5_TFLAG_INTERLEAVED_GATE_UP));
                const size_t src_w13_stride = static_cast<size_t>(2u * n_half) * d_mod;
                const size_t src_s13_stride = static_cast<size_t>(2u * n_half) * (d_mod / 32u);
                for (uint32_t e = 0; e < E; ++e) {
                    PackJob j{};
                    j.kind         = is_turbo ? JobKind::ExpertCodaInt8G64W13 : JobKind::ExpertMxfp8W13;
                    j.arena_id     = INK5_ARENA_1_MOE_EXPERTS;
                    j.arena_offset = a1_off + e * e_w13_sz;
                    j.byte_size    = e_w13_sz;
                    j.src0         = (*sl_w13)->data + e * src_w13_stride;
                    j.src1         = (*sl_s13)->data + e * src_s13_stride;
                    j.dim0         = n_half;
                    j.dim1         = d_mod;
                    jobs.push_back(std::move(j));
                }
                a1_off = align_up(a1_off + tot_w13, INK5_CACHELINE_BYTES);

                const uint64_t e_w2_sz = static_cast<uint64_t>(d_mod / 64u) * (n_half / 64u) * INK5_MXFP8_PKT_BYTES;
                const uint64_t tot_w2  = e_w2_sz * E;
                records.push_back(make_record(pfx + ".w2_weight", INK5_ARENA_1_MOE_EXPERTS,
                                              fmt_8, a1_off, tot_w2,
                                              {E, d_mod, n_half}, qg_8, 0));
                const size_t src_w2_stride = static_cast<size_t>(d_mod) * n_half;
                const size_t src_s2_stride = static_cast<size_t>(d_mod) * (n_half / 32u);
                for (uint32_t e = 0; e < E; ++e) {
                    PackJob j{};
                    j.kind         = is_turbo ? JobKind::ExpertCodaInt8G64W2 : JobKind::ExpertMxfp8W2;
                    j.arena_id     = INK5_ARENA_1_MOE_EXPERTS;
                    j.arena_offset = a1_off + e * e_w2_sz;
                    j.byte_size    = e_w2_sz;
                    j.src0         = (*sl_w2)->data + e * src_w2_stride;
                    j.src1         = (*sl_s2)->data + e * src_s2_stride;
                    j.dim0         = d_mod;
                    j.dim1         = n_half;
                    jobs.push_back(std::move(j));
                }
                a1_off = align_up(a1_off + tot_w2, INK5_CACHELINE_BYTES);
            }
        }
        a1_off = align_up(a1_off, INK5_PAGE_BYTES);
        subregions.push_back({INK5_ARENA_1_MOE_EXPERTS, sub_id, s_start, a1_off - s_start, sub_flags});
        return {};
    };

    const uint32_t pre_end    = std::min(cfg.core_start, cfg.num_physical_layers);
    const uint32_t core_end   = std::min(cfg.core_end, cfg.num_physical_layers);
    const uint32_t nvfp4_coda = std::min(cfg.nvfp4_layer_end, cfg.num_physical_layers);

    if (auto st = plan_moe_range(INK5_SUB_1A_PRELUDE_NVFP4, 0, pre_end, INK5_SUBFLAG_PRELUDE_BOOT_CRITICAL); !st)
        return std::unexpected(st.error());
    a1_prelude_prefix = a1_off;
    if (auto st = plan_moe_range(INK5_SUB_1B_CORE_NVFP4, pre_end, core_end, 0); !st)
        return std::unexpected(st.error());
    if (auto st = plan_moe_range(INK5_SUB_1C_CODA_NVFP4, core_end, std::max(core_end, nvfp4_coda), 0); !st)
        return std::unexpected(st.error());
    if (auto st = plan_moe_range(INK5_SUB_1D_CODA_8BIT, std::max(core_end, nvfp4_coda), cfg.num_physical_layers, 0); !st)
        return std::unexpected(st.error());

    const uint64_t a1_size      = align_up(a1_off, INK5_PAGE_BYTES);
    const uint32_t a1_rec_count = static_cast<uint32_t>(records.size()) - a1_rec_start;

    // --- ARENA 2: 23-Layer Vision Tower + Projector ---
    uint64_t a2_off = 0;
    const uint32_t a2_rec_start = static_cast<uint32_t>(records.size());
    if (has_vision) {
        std::vector<std::string> vis_keys;
        for (const auto& [k, _] : main_map) {
            if (k.starts_with("model.visual.")) vis_keys.push_back(k);
        }
        std::sort(vis_keys.begin(), vis_keys.end());
        for (const auto& k : vis_keys) {
            if (auto st = add_raw_main(INK5_ARENA_2_VISION, a2_off, k, INK5_TFLAG_LOCKED_CONTROL); !st) {
                return std::unexpected(st.error());
            }
        }
        a2_off = align_up(a2_off, INK5_PAGE_BYTES);
        subregions.push_back({INK5_ARENA_2_VISION, INK5_SUB_2A_VISION_TOWER, 0, a2_off, 0});
    }
    const uint64_t a2_size      = align_up(a2_off, INK5_PAGE_BYTES);
    const uint32_t a2_rec_count = static_cast<uint32_t>(records.size()) - a2_rec_start;

    // --- OPTIONAL ARENA 3: L0..L19 Calibrated Row-Wide INT8 Prefill Mirror (3A/3B/3C) ---
    uint64_t a3_off = 0;
    uint64_t a3_prelude_prefix = 0;
    const uint32_t a3_rec_start = static_cast<uint32_t>(records.size());
    if (opts.prefill_int8_mirror && nvfp4_coda > 0) {
        auto plan_arena3_range = [&](uint32_t sub_id, uint32_t l_begin, uint32_t l_end, uint64_t sub_flags) -> Status {
            if (l_begin >= l_end) return {};
            const uint64_t s_start = a3_off;
            for (uint32_t l = l_begin; l < l_end; ++l) {
                const std::string pfx = fmt::format("model.llm.layers.{}.mlp.experts", l);
                auto sl_w13 = get_main(pfx + ".w13_weight");
                auto sl_s13 = get_main(pfx + ".w13_weight_scale");
                auto sl_a13 = get_main(pfx + ".w13_weight_amax");
                auto sl_d13 = get_main(pfx + ".w13_weight_outer_scale_denominator");
                auto sl_w2  = get_main(pfx + ".w2_weight");
                auto sl_s2  = get_main(pfx + ".w2_weight_scale");
                auto sl_a2  = get_main(pfx + ".w2_weight_amax");
                auto sl_d2  = get_main(pfx + ".w2_weight_outer_scale_denominator");
                if (!sl_w13 || !sl_s13 || !sl_a13 || !sl_d13 || !sl_w2 || !sl_s2 || !sl_a2 || !sl_d2) {
                    return make_error(ErrorCode::NotFound, fmt::format("Missing NVFP4 tensors for Arena 3 on L{}", l));
                }
                if ((*sl_d13)->byte_size < sizeof(float) || (*sl_d2)->byte_size < sizeof(float)) {
                    return make_error(ErrorCode::InvalidArgument,
                        fmt::format("NVFP4 outer_scale_denominator too small for Arena 3 on L{}", l));
                }
                const uint32_t E      = (*sl_w13)->shape[0];
                const uint32_t w13_r  = (*sl_w13)->shape[1]; // 2304
                const uint32_t d_mod  = (*sl_w2)->shape[1];  // 2304
                const uint32_t n_half = w13_r / 2u;          // 1152

                float d13 = 0.0f, d2 = 0.0f;
                std::memcpy(&d13, (*sl_d13)->data, sizeof(float));
                std::memcpy(&d2,  (*sl_d2)->data,  sizeof(float));
                if (!(d13 > 0.0f) || !std::isfinite(d13) || !(d2 > 0.0f) || !std::isfinite(d2)) {
                    return make_error(ErrorCode::InvalidArgument,
                        fmt::format("Invalid NVFP4 outer_scale_denominator on L{} (d13={}, d2={})", l, d13, d2));
                }

                const uint64_t e_w13_sz = align_up(static_cast<uint64_t>(w13_r) * d_mod + w13_r * sizeof(float), INK5_CACHELINE_BYTES);
                const uint64_t tot_w13  = e_w13_sz * E;
                records.push_back(make_record(pfx + ".w13_int8_mirror", INK5_ARENA_3_INT8_MIRROR,
                                              INK5_FMT_INT8_ROW_WIDE, a3_off, tot_w13, {E, w13_r, d_mod},
                                              0xFFFFu, INK5_TFLAG_DERIVED));
                const size_t src_w13_stride = static_cast<size_t>(w13_r) * (d_mod / 2u);
                const size_t src_s13_stride = static_cast<size_t>(w13_r) * (d_mod / 16u);
                for (uint32_t e = 0; e < E; ++e) {
                    float amax = 0.0f;
                    std::memcpy(&amax, (*sl_a13)->data + e * sizeof(float), sizeof(float));
                    PackJob j{};
                    j.kind         = JobKind::Arena3MirrorW13;
                    j.arena_id     = INK5_ARENA_3_INT8_MIRROR;
                    j.arena_offset = a3_off + e * e_w13_sz;
                    j.byte_size    = e_w13_sz;
                    j.src0         = (*sl_w13)->data + e * src_w13_stride;
                    j.src1         = (*sl_s13)->data + e * src_s13_stride;
                    j.dim0         = w13_r;
                    j.dim1         = d_mod;
                    j.scalar_f32   = amax / d13;
                    jobs.push_back(std::move(j));
                }
                a3_off = align_up(a3_off + tot_w13, INK5_CACHELINE_BYTES);

                const uint64_t e_w2_sz = align_up(static_cast<uint64_t>(d_mod) * n_half + d_mod * sizeof(float), INK5_CACHELINE_BYTES);
                const uint64_t tot_w2  = e_w2_sz * E;
                records.push_back(make_record(pfx + ".w2_int8_mirror", INK5_ARENA_3_INT8_MIRROR,
                                              INK5_FMT_INT8_ROW_WIDE, a3_off, tot_w2, {E, d_mod, n_half},
                                              0xFFFFu, INK5_TFLAG_DERIVED));
                const size_t src_w2_stride = static_cast<size_t>(d_mod) * (n_half / 2u);
                const size_t src_s2_stride = static_cast<size_t>(d_mod) * (n_half / 16u);
                for (uint32_t e = 0; e < E; ++e) {
                    float amax = 0.0f;
                    std::memcpy(&amax, (*sl_a2)->data + e * sizeof(float), sizeof(float));
                    PackJob j{};
                    j.kind         = JobKind::Arena3MirrorW2;
                    j.arena_id     = INK5_ARENA_3_INT8_MIRROR;
                    j.arena_offset = a3_off + e * e_w2_sz;
                    j.byte_size    = e_w2_sz;
                    j.src0         = (*sl_w2)->data + e * src_w2_stride;
                    j.src1         = (*sl_s2)->data + e * src_s2_stride;
                    j.dim0         = d_mod;
                    j.dim1         = n_half;
                    j.scalar_f32   = amax / d2;
                    jobs.push_back(std::move(j));
                }
                a3_off = align_up(a3_off + tot_w2, INK5_CACHELINE_BYTES);
            }
            a3_off = align_up(a3_off, INK5_PAGE_BYTES);
            subregions.push_back({INK5_ARENA_3_INT8_MIRROR, sub_id, s_start, a3_off - s_start, sub_flags});
            return {};
        };

        const uint32_t a3_pre_end  = std::min(pre_end, nvfp4_coda);
        const uint32_t a3_core_end = std::min(core_end, nvfp4_coda);
        if (auto st = plan_arena3_range(INK5_SUB_3A_PRELUDE_MIRROR, 0, a3_pre_end, INK5_SUBFLAG_PRELUDE_BOOT_CRITICAL); !st)
            return std::unexpected(st.error());
        a3_prelude_prefix = a3_off;
        if (auto st = plan_arena3_range(INK5_SUB_3B_CORE_MIRROR, a3_pre_end, a3_core_end, 0); !st)
            return std::unexpected(st.error());
        if (auto st = plan_arena3_range(INK5_SUB_3C_CODA_MIRROR, a3_core_end, nvfp4_coda, 0); !st)
            return std::unexpected(st.error());
    }
    const uint64_t a3_size      = align_up(a3_off, INK5_PAGE_BYTES);
    const uint32_t a3_rec_count = static_cast<uint32_t>(records.size()) - a3_rec_start;

    if (records.size() > kInk5ManifestMaxRecs) {
        return make_error(ErrorCode::OutOfMemory,
            fmt::format("Manifest record count {} exceeds capacity {}", records.size(), kInk5ManifestMaxRecs));
    }

    // =========================================================================
    // 4. Assemble Ink5FileHeader
    // =========================================================================
    Ink5FileHeader hdr{};
    std::memcpy(hdr.magic, "INK5", 4);
    hdr.format_version         = INK5_FORMAT_VERSION;
    hdr.header_bytes           = sizeof(Ink5FileHeader);
    hdr.page_size              = INK5_PAGE_BYTES;
    hdr.manifest_file_offset   = kInk5HeaderPageBytes;
    hdr.manifest_byte_length   = kInk5ManifestBytes;
    hdr.manifest_record_count  = static_cast<uint32_t>(records.size());
    hdr.manifest_record_stride = sizeof(Ink5TensorRecord);
    std::memcpy(hdr.config_sha256, cfg_sha256.data(), 32);

    // Attempt to extract 40-char snapshot commit hash from resolved symlink path
    try {
        const std::string resolved = std::filesystem::weakly_canonical(opts.model_dir).string();
        const auto pos = resolved.rfind('/');
        if (pos != std::string::npos && resolved.size() - pos - 1 == 40) {
            std::memcpy(hdr.checkpoint_commit_ascii, resolved.data() + pos + 1, 40);
        }
    } catch (...) {
    }

    uint64_t pflags = INK5_FLAG_PRELUDE_FIRST_LAYOUT | INK5_FLAG_LM_HEAD_PADDED_201088;
    pflags |= is_turbo ? INK5_FLAG_PROFILE_TURBO_SAFE : INK5_FLAG_PROFILE_EXACT;
    if (has_mtp)                pflags |= INK5_FLAG_HAS_DSPARK_MTP;
    if (do_dspark_w4)           pflags |= INK5_FLAG_DSPARK_W4_BODY | INK5_FLAG_DSPARK_TOP32K_HEAD;
    if (has_vision)             pflags |= INK5_FLAG_HAS_VISION;
    if (a3_size > 0)            pflags |= INK5_FLAG_HAS_ARENA3_INT8_MIRROR;
    hdr.profile_flags = pflags;
    hdr.config        = cfg;

    uint64_t file_cursor = kInk5HeaderPageBytes + kInk5ManifestBytes;
    uint32_t num_arenas  = 0;

    auto set_arena = [&](uint32_t aid, uint32_t aflags, uint64_t sz, uint64_t pre_pref,
                         uint32_t rstart, uint32_t rcnt) {
        if (sz == 0) return;
        auto& ae = hdr.arenas[aid];
        ae.arena_id             = aid;
        ae.flags                = aflags | INK5_ARENA_FLAG_PRESENT;
        ae.file_offset          = file_cursor;
        ae.byte_length          = sz;
        ae.payload_bytes        = sz;
        ae.prelude_prefix_bytes = pre_pref;
        ae.record_start_idx     = rstart;
        ae.record_count         = rcnt;
        file_cursor += sz;
        ++num_arenas;
    };

    set_arena(INK5_ARENA_0_CONTROL_DENSE,
              INK5_ARENA_FLAG_MLOCK | INK5_ARENA_FLAG_RESIDENCY_SET | INK5_ARENA_FLAG_PRELUDE_FIRST,
              a0_size, a0_prelude_prefix, a0_rec_start, a0_rec_count);
    set_arena(INK5_ARENA_1_MOE_EXPERTS,
              INK5_ARENA_FLAG_RESIDENCY_SET | INK5_ARENA_FLAG_PRELUDE_FIRST,
              a1_size, a1_prelude_prefix, a1_rec_start, a1_rec_count);
    if (a2_size > 0) {
        set_arena(INK5_ARENA_2_VISION, INK5_ARENA_FLAG_RESIDENCY_SET,
                  a2_size, 0, a2_rec_start, a2_rec_count);
    }
    if (a3_size > 0) {
        set_arena(INK5_ARENA_3_INT8_MIRROR, INK5_ARENA_FLAG_RESIDENCY_SET | INK5_ARENA_FLAG_PRELUDE_FIRST,
                  a3_size, a3_prelude_prefix, a3_rec_start, a3_rec_count);
    }

    hdr.num_arenas       = num_arenas;
    hdr.num_subregions   = static_cast<uint32_t>(std::min<size_t>(16, subregions.size()));
    for (uint32_t i = 0; i < hdr.num_subregions; ++i) hdr.subregions[i] = subregions[i];
    hdr.total_file_bytes = file_cursor;

    // Prepare Manifest page buffer & compute Manifest + Header CRC-64/XZ
    std::vector<uint8_t> manifest_buf(kInk5ManifestBytes, 0);
    if (!records.empty()) {
        std::memcpy(manifest_buf.data(), records.data(), records.size() * sizeof(Ink5TensorRecord));
    }
    hdr.manifest_crc64 = crc64_xz(manifest_buf.data(), manifest_buf.size());
    hdr.header_crc64   = 0;
    hdr.header_crc64   = crc64_xz(&hdr, sizeof(Ink5FileHeader));

    Ink5PackStats stats{};
    stats.header             = hdr;
    stats.records            = records;
    stats.prelude_boot_bytes = kInk5HeaderPageBytes + kInk5ManifestBytes + a0_prelude_prefix + a1_prelude_prefix;

    if (opts.dry_run) {
        stats.elapsed_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_start).count();
        return stats;
    }

    // =========================================================================
    // 5. Multi-Threaded Streaming Write via POSIX pwrite() + Atomic Rename
    // =========================================================================
    if (opts.output_path.empty()) {
        return make_error(ErrorCode::InvalidArgument, "output_path must not be empty when dry_run is false");
    }
    const std::string tmp_path = fmt::format("{}.tmp.{}", opts.output_path, static_cast<long>(::getpid()));
    const int out_fd = ::open(tmp_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0) {
        return make_error(ErrorCode::IoError,
            fmt::format("Failed to create temp file '{}': {}", tmp_path, std::strerror(errno)));
    }
    auto cleanup_tmp = [&]() {
        ::close(out_fd);
        ::unlink(tmp_path.c_str());
    };
    if (::ftruncate(out_fd, static_cast<off_t>(hdr.total_file_bytes)) != 0) {
        const int err = errno;
        cleanup_tmp();
        return make_error(ErrorCode::IoError,
            fmt::format("ftruncate({}) failed: {}", hdr.total_file_bytes, std::strerror(err)));
    }

    const uint32_t n_threads = (opts.num_threads > 0)
        ? opts.num_threads
        : std::max(1u, std::min(12u, std::thread::hardware_concurrency()));

    std::atomic<size_t> next_job{0};
    std::mutex          err_mu;
    std::optional<Error> first_err;

    auto worker_fn = [&]() {
        std::vector<uint8_t> scratch;
        while (true) {
            const size_t idx = next_job.fetch_add(1, std::memory_order_relaxed);
            if (idx >= jobs.size()) break;
            {
                std::lock_guard<std::mutex> lk(err_mu);
                if (first_err.has_value()) break;
            }
            const auto& j = jobs[idx];
            const uint64_t file_off = hdr.arenas[j.arena_id].file_offset + j.arena_offset;
            Status st{};

            switch (j.kind) {
                case JobKind::RawCopy: {
                    st = pwrite_all(out_fd, j.src0, static_cast<size_t>(j.byte_size), file_off);
                    break;
                }
                case JobKind::BufferCopy: {
                    st = pwrite_all(out_fd, j.inline_bytes.data(), j.inline_bytes.size(), file_off);
                    break;
                }
                case JobKind::PrecompNvfp4OuterScale: {
                    scratch.resize(static_cast<size_t>(j.byte_size));
                    float denom = 0.0f;
                    std::memcpy(&denom, j.src1, sizeof(float));
                    if (!(denom > 0.0f) || !std::isfinite(denom)) {
                        st = make_error(ErrorCode::InvalidArgument,
                            fmt::format("Invalid NVFP4 outer_scale_denominator value: {}", denom));
                        break;
                    }
                    const auto* amax = reinterpret_cast<const float*>(j.src0);
                    auto* dst_f = reinterpret_cast<float*>(scratch.data());
                    for (uint32_t e = 0; e < j.dim0; ++e) {
                        dst_f[e] = amax[e] / denom;
                    }
                    st = pwrite_all(out_fd, scratch.data(), scratch.size(), file_off);
                    break;
                }
                case JobKind::AttnInt8G64: {
                    scratch.resize(static_cast<size_t>(j.byte_size));
                    st = quantize_pack_int8_g64_from_bf16(
                        reinterpret_cast<const uint16_t*>(j.src0), j.dim0, j.dim1, j.dim0, false,
                        scratch.data(), scratch.size());
                    if (st) st = pwrite_all(out_fd, scratch.data(), scratch.size(), file_off);
                    break;
                }
                case JobKind::LmHeadPaddedBf16: {
                    // Copy valid rows [0..valid_rows), leave [valid_rows..padded_rows) zeroed by ftruncate!
                    const size_t valid_bytes = static_cast<size_t>(j.dim2) * j.dim1 * sizeof(uint16_t);
                    st = pwrite_all(out_fd, j.src0, valid_bytes, file_off);
                    break;
                }
                case JobKind::LmHeadPaddedInt8G64: {
                    // Stream 64-row bands to keep per-thread RAM tiny (~150 KB)
                    const uint32_t k_tiles = j.dim1 / 64u;
                    const size_t band_bytes = static_cast<size_t>(k_tiles) * INK5_INT8_G64_PKT_BYTES;
                    scratch.resize(band_bytes);
                    const auto* src_bf = reinterpret_cast<const uint16_t*>(j.src0);
                    for (uint32_t r0 = 0; r0 < j.dim0 && st; r0 += 64u) {
                        const uint32_t valid_in_band = (r0 >= j.dim2) ? 0u : std::min(64u, j.dim2 - r0);
                        if (valid_in_band == 0u) {
                            std::memset(scratch.data(), 0, band_bytes);
                        } else {
                            st = quantize_pack_int8_g64_from_bf16(
                                src_bf + static_cast<size_t>(r0) * j.dim1,
                                64u, j.dim1, valid_in_band, false, scratch.data(), band_bytes);
                        }
                        if (st) {
                            st = pwrite_all(out_fd, scratch.data(), band_bytes,
                                            file_off + static_cast<uint64_t>(r0 / 64u) * band_bytes);
                        }
                    }
                    break;
                }
                case JobKind::MtpW4G64: {
                    scratch.resize(static_cast<size_t>(j.byte_size));
                    st = quantize_pack_w4_g64_from_bf16(
                        reinterpret_cast<const uint16_t*>(j.src0), j.dim0, j.dim1,
                        scratch.data(), scratch.size());
                    if (st) st = pwrite_all(out_fd, scratch.data(), scratch.size(), file_off);
                    break;
                }
                case JobKind::Top32kHeadW4G64: {
                    // Gather 64-row bands from unembed via inline LUT and pack to W4-g64
                    const auto* lut = reinterpret_cast<const uint32_t*>(j.inline_bytes.data());
                    const auto* unemb = reinterpret_cast<const uint16_t*>(j.src0);
                    const uint32_t cols = j.dim1;
                    const size_t band_bytes = static_cast<size_t>(cols / 64u) * INK5_W4_G64_PKT_BYTES;
                    std::vector<uint16_t> band_bf16(static_cast<size_t>(64u) * cols);
                    scratch.resize(band_bytes);
                    for (uint32_t r0 = 0; r0 < j.dim0 && st; r0 += 64u) {
                        for (uint32_t lr = 0; lr < 64u; ++lr) {
                            const uint32_t tid = lut[r0 + lr];
                            std::memcpy(band_bf16.data() + static_cast<size_t>(lr) * cols,
                                        unemb + static_cast<size_t>(tid) * cols,
                                        static_cast<size_t>(cols) * sizeof(uint16_t));
                        }
                        st = quantize_pack_w4_g64_from_bf16(
                            band_bf16.data(), 64u, cols, scratch.data(), band_bytes);
                        if (st) {
                            st = pwrite_all(out_fd, scratch.data(), band_bytes,
                                            file_off + static_cast<uint64_t>(r0 / 64u) * band_bytes);
                        }
                    }
                    break;
                }
                case JobKind::ExpertNvfp4W13: {
                    scratch.resize(static_cast<size_t>(j.byte_size));
                    st = pack_nvfp4_32x64_w13(j.src0, j.src1, j.dim0, j.dim1, scratch.data(), scratch.size());
                    if (st) st = pwrite_all(out_fd, scratch.data(), scratch.size(), file_off);
                    break;
                }
                case JobKind::ExpertNvfp4W2: {
                    scratch.resize(static_cast<size_t>(j.byte_size));
                    st = pack_nvfp4_32x64_w2(j.src0, j.src1, j.dim0, j.dim1, scratch.data(), scratch.size());
                    if (st) st = pwrite_all(out_fd, scratch.data(), scratch.size(), file_off);
                    break;
                }
                case JobKind::ExpertMxfp8W13: {
                    scratch.resize(static_cast<size_t>(j.byte_size));
                    st = pack_mxfp8_64x64_w13(j.src0, j.src1, j.dim0, j.dim1, scratch.data(), scratch.size());
                    if (st) st = pwrite_all(out_fd, scratch.data(), scratch.size(), file_off);
                    break;
                }
                case JobKind::ExpertMxfp8W2: {
                    scratch.resize(static_cast<size_t>(j.byte_size));
                    st = pack_mxfp8_64x64_w2(j.src0, j.src1, j.dim0, j.dim1, scratch.data(), scratch.size());
                    if (st) st = pwrite_all(out_fd, scratch.data(), scratch.size(), file_off);
                    break;
                }
                case JobKind::ExpertCodaInt8G64W13: {
                    scratch.resize(static_cast<size_t>(j.byte_size));
                    st = quantize_pack_int8_g64_from_mxfp8(
                        j.src0, j.src1, 2u * j.dim0, j.dim1, true, scratch.data(), scratch.size());
                    if (st) st = pwrite_all(out_fd, scratch.data(), scratch.size(), file_off);
                    break;
                }
                case JobKind::ExpertCodaInt8G64W2: {
                    scratch.resize(static_cast<size_t>(j.byte_size));
                    st = quantize_pack_int8_g64_from_mxfp8(
                        j.src0, j.src1, j.dim0, j.dim1, false, scratch.data(), scratch.size());
                    if (st) st = pwrite_all(out_fd, scratch.data(), scratch.size(), file_off);
                    break;
                }
                case JobKind::Arena3MirrorW13: {
                    scratch.assign(static_cast<size_t>(j.byte_size), 0);
                    st = quantize_pack_arena3_row_wide_from_nvfp4(
                        j.src0, j.src1, j.scalar_f32, j.dim0, j.dim1, true, scratch.data(), scratch.size());
                    if (st) st = pwrite_all(out_fd, scratch.data(), scratch.size(), file_off);
                    break;
                }
                case JobKind::Arena3MirrorW2: {
                    scratch.assign(static_cast<size_t>(j.byte_size), 0);
                    st = quantize_pack_arena3_row_wide_from_nvfp4(
                        j.src0, j.src1, j.scalar_f32, j.dim0, j.dim1, false, scratch.data(), scratch.size());
                    if (st) st = pwrite_all(out_fd, scratch.data(), scratch.size(), file_off);
                    break;
                }
            }
            if (!st) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!first_err) first_err = st.error();
                break;
            }
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(n_threads);
    for (uint32_t t = 0; t < n_threads; ++t) pool.emplace_back(worker_fn);
    for (auto& th : pool) th.join();

    if (first_err.has_value()) {
        cleanup_tmp();
        return std::unexpected(*first_err);
    }

    // Optional full Arena CRC-64 calculation via mmap
    if (opts.compute_arena_crcs) {
        void* mm = ::mmap(nullptr, static_cast<size_t>(hdr.total_file_bytes), PROT_READ, MAP_PRIVATE, out_fd, 0);
        if (mm == MAP_FAILED) {
            cleanup_tmp();
            return make_error(ErrorCode::IoError, "mmap failed during Arena CRC-64 calculation");
        }
        const auto* base = static_cast<const uint8_t*>(mm);
        for (uint32_t i = 0; i < INK5_MAX_ARENAS; ++i) {
            if (hdr.arenas[i].flags & INK5_ARENA_FLAG_PRESENT) {
                hdr.arenas[i].crc64 = crc64_xz(
                    base + hdr.arenas[i].file_offset, static_cast<size_t>(hdr.arenas[i].byte_length));
            }
        }
        ::munmap(mm, static_cast<size_t>(hdr.total_file_bytes));
        hdr.header_crc64 = 0;
        hdr.header_crc64 = crc64_xz(&hdr, sizeof(Ink5FileHeader));
    }

    // Write Manifest (Page 1..12) and Header (Page 0)
    if (auto st = pwrite_all(out_fd, manifest_buf.data(), manifest_buf.size(), hdr.manifest_file_offset); !st) {
        cleanup_tmp();
        return std::unexpected(st.error());
    }
    if (auto st = pwrite_all(out_fd, &hdr, sizeof(Ink5FileHeader), 0); !st) {
        cleanup_tmp();
        return std::unexpected(st.error());
    }

    if (::fsync(out_fd) != 0) {
        const int err = errno;
        cleanup_tmp();
        return make_error(ErrorCode::IoError,
            fmt::format("fsync('{}') failed: {}", tmp_path, std::strerror(err)));
    }
    if (::close(out_fd) != 0) {
        const int err = errno;
        ::unlink(tmp_path.c_str());
        return make_error(ErrorCode::IoError,
            fmt::format("close('{}') failed: {}", tmp_path, std::strerror(err)));
    }
    if (::rename(tmp_path.c_str(), opts.output_path.c_str()) != 0) {
        const int err = errno;
        ::unlink(tmp_path.c_str());
        return make_error(ErrorCode::IoError,
            fmt::format("rename('{}' -> '{}') failed: {}", tmp_path, opts.output_path, std::strerror(err)));
    }

    stats.header = hdr;
    stats.elapsed_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t_start).count();

    if (opts.verify_after_write) {
        Ink5LoadOptions lopt{};
        lopt.mlock_arena0        = false;
        lopt.verify_crc          = true;
        lopt.verify_arena_crcs   = opts.compute_arena_crcs;
        lopt.expected_config_dir = opts.model_dir;
        auto loaded = Ink5Loader::open(opts.output_path, lopt);
        if (!loaded) return std::unexpected(loaded.error());

        // Verify GPU VA resolution using host addresses as synthetic VAs
        std::array<GPUAddress, 4> synth_bases{};
        for (uint32_t i = 0; i < 4; ++i) {
            if (loaded->has_arena(i)) {
                synth_bases[i] = reinterpret_cast<GPUAddress>(loaded->arena(i).host_ptr);
            }
        }
        if (loaded->config().num_logical_visits == INK5_N_LOGICAL_VISITS) {
            auto descs = loaded->resolve_gpu_descriptors(synth_bases, 0x100000ULL);
            if (!descs) return std::unexpected(descs.error());
        } else {
            auto vdescs = loaded->resolve_varloop_descriptors(loaded->config().num_passes, synth_bases);
            if (!vdescs) return std::unexpected(vdescs.error());
        }
    }

    return stats;
}

} // namespace octoling

// =============================================================================
// 4. Optional CLI Binary (`ink5_pack`)
// =============================================================================
#ifdef INK5_PACK_CLI_MAIN
int main(int argc, char** argv) {
    using namespace octoling;

    Ink5PackOptions opts{};
    std::string verify_path;

    auto print_usage = []() {
        std::fputs(
            "Usage: ink5_pack [options]\n"
            "  --model <dir>            HF Inkling-2-Mini directory (default: ./model)\n"
            "  --out <file.ink5>        Output .ink5 file path\n"
            "  --profile <mode>         exact (default) | turbo-safe\n"
            "  --prefill-int8-mirror    Emit Optional Arena 3 (L0-L19 row-wide INT8 mirror)\n"
            "  --no-dspark-w4           Keep DSpark in BF16 even under turbo-safe\n"
            "  --arena-crc              Compute full CRC-64/XZ over every Arena\n"
            "  --threads <N>            Worker thread count (0 = auto)\n"
            "  --tap-mode <0|1>         DSpark tap index mode (1=default {V4,V22,V40}+norm, 0={V5,V23,V41}+norm)\n"
            "  --dry-run                Parse & validate checkpoint + print exact .ink5 plan without writing\n"
            "  --verify [file.ink5]     Verify existing .ink5 file (or verify after packing)\n",
            stdout);
    };

    auto parse_u32_arg = [](std::string_view flag, std::string_view val, uint32_t& out) -> bool {
        if (val.empty()) {
            fmt::print(stderr, "Invalid value for {}: empty string\n", flag);
            return false;
        }
        uint32_t parsed = 0;
        const char* begin = val.data();
        const char* end   = val.data() + val.size();
        const auto [ptr, ec] = std::from_chars(begin, end, parsed);
        if (ec != std::errc{} || ptr != end) {
            fmt::print(stderr, "Invalid unsigned integer for {}: '{}'\n", flag, val);
            return false;
        }
        out = parsed;
        return true;
    };

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        } else if (arg == "--model" && i + 1 < argc) {
            opts.model_dir = argv[++i];
        } else if (arg == "--out" && i + 1 < argc) {
            opts.output_path = argv[++i];
        } else if (arg == "--profile" && i + 1 < argc) {
            const std::string_view p = argv[++i];
            if (p == "exact") opts.profile = PrecisionProfile::Exact;
            else if (p == "turbo-safe") opts.profile = PrecisionProfile::TurboSafe;
            else {
                fmt::print(stderr, "Unknown profile '{}'\n", p);
                return 2;
            }
        } else if (arg == "--prefill-int8-mirror") {
            opts.prefill_int8_mirror = true;
        } else if (arg == "--no-dspark-w4") {
            opts.dspark_w4 = false;
        } else if (arg == "--arena-crc") {
            opts.compute_arena_crcs = true;
        } else if (arg == "--threads" && i + 1 < argc) {
            if (!parse_u32_arg("--threads", argv[++i], opts.num_threads)) return 2;
        } else if (arg == "--tap-mode" && i + 1 < argc) {
            if (!parse_u32_arg("--tap-mode", argv[++i], opts.mtp_tap_index_mode)) return 2;
            if (opts.mtp_tap_index_mode > 2u) {
                fmt::print(stderr, "--tap-mode must be 0, 1, or 2\n");
                return 2;
            }
        } else if (arg == "--dry-run") {
            opts.dry_run = true;
        } else if (arg == "--verify") {
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                verify_path = argv[++i];
            } else {
                opts.verify_after_write = true;
            }
        } else {
            fmt::print(stderr, "Unknown argument: {}\n", arg);
            print_usage();
            return 2;
        }
    }

    if (!verify_path.empty() && opts.model_dir.empty()) {
        Ink5LoadOptions lopt{};
        lopt.mlock_arena0      = false;
        lopt.verify_crc        = true;
        lopt.verify_arena_crcs = true;
        auto loaded = Ink5Loader::open(verify_path, lopt);
        if (!loaded) {
            fmt::print(stderr, "[VERIFY FAIL] {}\n", loaded.error().message);
            return 1;
        }
        std::array<GPUAddress, 4> bases{};
        for (uint32_t a = 0; a < 4; ++a) {
            if (loaded->has_arena(a)) bases[a] = reinterpret_cast<GPUAddress>(loaded->arena(a).host_ptr);
        }
        auto descs = loaded->resolve_gpu_descriptors(bases, 0x100000ULL);
        if (!descs) {
            fmt::print(stderr, "[VERIFY FAIL] Descriptor resolution: {}\n", descs.error().message);
            return 1;
        }
        fmt::print("[VERIFY PASS] '{}': profile={}, arenas={}, records={}, total={:.4f} GB, header_crc=0x{:016x}\n",
                   verify_path,
                   loaded->profile() == PrecisionProfile::TurboSafe ? "turbo-safe" : "exact",
                   loaded->header().num_arenas,
                   loaded->records().size(),
                   static_cast<double>(loaded->header().total_file_bytes) / 1e9,
                   loaded->header().header_crc64);
        return 0;
    }

    if (opts.model_dir.empty()) opts.model_dir = "model";

    auto res = pack_hf_to_ink5(opts);
    if (!res) {
        fmt::print(stderr, "[PACK FAIL] {}\n", res.error().message);
        return 1;
    }

    const auto& h = res->header;
    fmt::print("[{}] profile={} records={} total={:.4f} GB ({} B) prelude_boot={:.4f} GB elapsed={:.3f}s\n",
               opts.dry_run ? "DRY-RUN PASS" : "PACK PASS",
               opts.profile == PrecisionProfile::TurboSafe ? "turbo-safe" : "exact",
               h.manifest_record_count,
               static_cast<double>(h.total_file_bytes) / 1e9,
               h.total_file_bytes,
               static_cast<double>(res->prelude_boot_bytes) / 1e9,
               res->elapsed_seconds);
    for (uint32_t a = 0; a < 4; ++a) {
        const auto& ae = h.arenas[a];
        if (ae.flags & INK5_ARENA_FLAG_PRESENT) {
            fmt::print("  Arena {}: offset=0x{:010x} size={:>14} B ({:.4f} GB) prelude_prefix={:>13} B records={}\n",
                       a, ae.file_offset, ae.byte_length,
                       static_cast<double>(ae.byte_length) / 1e9,
                       ae.prelude_prefix_bytes, ae.record_count);
        }
    }
    return 0;
}
#endif
