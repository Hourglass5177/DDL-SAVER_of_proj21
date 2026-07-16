#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(_WIN32)
#define SAVER_EXPORT __declspec(dllexport)
#else
#define SAVER_EXPORT __attribute__((visibility("default")))
#endif

namespace {

enum class Layout : std::int32_t {
    NHD = 0,
    HND = 1,
};

bool valid_common(
    const void* staging,
    const std::uintptr_t* cpu_bases,
    const std::int64_t* cpu_row_strides,
    const std::int64_t* cpu_block_ids,
    std::int64_t num_layers,
    std::int64_t num_blocks,
    std::int64_t block_size,
    std::int64_t num_heads,
    std::int64_t head_size,
    std::int64_t element_size,
    std::int32_t layout) {
    return staging != nullptr && cpu_bases != nullptr &&
           cpu_row_strides != nullptr && cpu_block_ids != nullptr &&
           num_layers > 0 && num_blocks > 0 && block_size > 0 &&
           num_heads > 0 && head_size > 0 && element_size > 0 &&
           (layout == static_cast<std::int32_t>(Layout::NHD) ||
            layout == static_cast<std::int32_t>(Layout::HND));
}

std::size_t staging_offset(
    std::int64_t kv,
    std::int64_t layer,
    std::int64_t token,
    std::int64_t num_layers,
    std::int64_t total_tokens,
    std::int64_t flat_dim,
    std::int64_t element_size) {
    return static_cast<std::size_t>(
               ((kv * num_layers + layer) * total_tokens + token) * flat_dim) *
           static_cast<std::size_t>(element_size);
}

int copy_pages(
    bool pack,
    void* staging,
    const std::uintptr_t* cpu_bases,
    const std::int64_t* cpu_row_strides,
    const std::int64_t* cpu_block_ids,
    std::int64_t num_layers,
    std::int64_t num_cpu_rows,
    std::int64_t num_blocks,
    std::int64_t block_size,
    std::int64_t num_heads,
    std::int64_t head_size,
    std::int64_t element_size,
    std::int32_t layout) {
    if (!valid_common(
            staging,
            cpu_bases,
            cpu_row_strides,
            cpu_block_ids,
            num_layers,
            num_blocks,
            block_size,
            num_heads,
            head_size,
            element_size,
            layout) ||
        num_cpu_rows <= 0) {
        return -1;
    }

    const auto total_tokens = num_blocks * block_size;
    const auto flat_dim = num_heads * head_size;
    const auto block_bytes = static_cast<std::size_t>(
        block_size * flat_dim * element_size);
    const auto head_bytes =
        static_cast<std::size_t>(head_size * element_size);
    auto* staging_bytes = static_cast<std::uint8_t*>(staging);

    for (std::int64_t block_index = 0; block_index < num_blocks;
         ++block_index) {
        const auto cpu_block = cpu_block_ids[block_index];
        if (cpu_block < 0 || cpu_block >= num_cpu_rows) {
            return -2;
        }
        for (std::int64_t layer = 0; layer < num_layers; ++layer) {
            if (cpu_bases[layer] == 0 || cpu_row_strides[layer] <= 0) {
                return -3;
            }
            auto* cpu_page = reinterpret_cast<std::uint8_t*>(
                cpu_bases[layer] + static_cast<std::uintptr_t>(
                                        cpu_block * cpu_row_strides[layer]));
            if (layout == static_cast<std::int32_t>(Layout::NHD)) {
                for (std::int64_t kv = 0; kv < 2; ++kv) {
                    auto* staging_page = staging_bytes + staging_offset(
                        kv,
                        layer,
                        block_index * block_size,
                        num_layers,
                        total_tokens,
                        flat_dim,
                        element_size);
                    auto* cpu_kv = cpu_page + kv * block_bytes;
                    if (pack) {
                        std::memcpy(staging_page, cpu_kv, block_bytes);
                    } else {
                        std::memcpy(cpu_kv, staging_page, block_bytes);
                    }
                }
                continue;
            }

            for (std::int64_t kv = 0; kv < 2; ++kv) {
                for (std::int64_t token = 0; token < block_size; ++token) {
                    for (std::int64_t head = 0; head < num_heads; ++head) {
                        const auto cpu_element =
                            (((kv * num_heads + head) * block_size + token) *
                             head_size);
                        auto* cpu_head = cpu_page + static_cast<std::size_t>(
                                                        cpu_element * element_size);
                        const auto staging_token = block_index * block_size + token;
                        auto* staging_head = staging_bytes + staging_offset(
                            kv,
                            layer,
                            staging_token,
                            num_layers,
                            total_tokens,
                            flat_dim,
                            element_size) +
                            static_cast<std::size_t>(head * head_size * element_size);
                        if (pack) {
                            std::memcpy(staging_head, cpu_head, head_bytes);
                        } else {
                            std::memcpy(cpu_head, staging_head, head_bytes);
                        }
                    }
                }
            }
        }
    }
    return 0;
}

}  // namespace

extern "C" {

SAVER_EXPORT std::int32_t saver_cpu_page_ops_abi() {
    return 1;
}

SAVER_EXPORT int saver_pack_cpu_pages(
    void* staging,
    const std::uintptr_t* cpu_bases,
    const std::int64_t* cpu_row_strides,
    const std::int64_t* cpu_block_ids,
    std::int64_t num_layers,
    std::int64_t num_cpu_rows,
    std::int64_t num_blocks,
    std::int64_t block_size,
    std::int64_t num_heads,
    std::int64_t head_size,
    std::int64_t element_size,
    std::int32_t layout) {
    return copy_pages(
        true,
        staging,
        cpu_bases,
        cpu_row_strides,
        cpu_block_ids,
        num_layers,
        num_cpu_rows,
        num_blocks,
        block_size,
        num_heads,
        head_size,
        element_size,
        layout);
}

SAVER_EXPORT int saver_unpack_cpu_pages(
    void* staging,
    const std::uintptr_t* cpu_bases,
    const std::int64_t* cpu_row_strides,
    const std::int64_t* cpu_block_ids,
    std::int64_t num_layers,
    std::int64_t num_cpu_rows,
    std::int64_t num_blocks,
    std::int64_t block_size,
    std::int64_t num_heads,
    std::int64_t head_size,
    std::int64_t element_size,
    std::int32_t layout) {
    return copy_pages(
        false,
        staging,
        cpu_bases,
        cpu_row_strides,
        cpu_block_ids,
        num_layers,
        num_cpu_rows,
        num_blocks,
        block_size,
        num_heads,
        head_size,
        element_size,
        layout);
}

}  // extern "C"
