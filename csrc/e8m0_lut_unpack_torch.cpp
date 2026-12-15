// SPDX-License-Identifier: Apache-2.0
// Optional PyTorch pybind11 C++/CUDA extension for e8m0_lut_unpack.cu.

#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include "e8m0_lut_unpack.h"

namespace {

void check_cuda_rc(int rc, const char* op) {
    TORCH_CHECK(rc == 0, op, " failed with CUDA error code ", rc);
}

void unpack_e8m0_mode2_sfatom_torch(
    const torch::Tensor& record_ptrs_u64,
    torch::Tensor& dst_scratch,
    int64_t sf_byte_offset,
    int64_t n_u32,
    bool is_w2,
    c10::optional<torch::Tensor> overflow_exc_table,
    c10::optional<torch::Tensor> overflow_exc_offsets)
{
    TORCH_CHECK(record_ptrs_u64.is_cuda() && record_ptrs_u64.is_contiguous(), "record_ptrs must be contiguous CUDA int64");
    TORCH_CHECK(record_ptrs_u64.scalar_type() == torch::kInt64, "record_ptrs must be int64");
    TORCH_CHECK(dst_scratch.is_cuda() && dst_scratch.is_contiguous(), "dst_scratch must be contiguous CUDA uint8");
    TORCH_CHECK(dst_scratch.scalar_type() == torch::kUInt8, "dst_scratch must be uint8");

    const uint32_t num_active = static_cast<uint32_t>(record_ptrs_u64.numel());
    TORCH_CHECK(dst_scratch.numel() >= static_cast<int64_t>(num_active) * n_u32 * 16, "dst_scratch too small");

    const uint32_t* ovf_tbl = nullptr;
    const uint32_t* ovf_off = nullptr;
    if (overflow_exc_table.has_value() && overflow_exc_offsets.has_value()) {
        TORCH_CHECK(overflow_exc_table->is_cuda() && overflow_exc_table->is_contiguous());
        TORCH_CHECK(overflow_exc_offsets->is_cuda() && overflow_exc_offsets->is_contiguous());
        ovf_tbl = reinterpret_cast<const uint32_t*>(overflow_exc_table->data_ptr());
        ovf_off = reinterpret_cast<const uint32_t*>(overflow_exc_offsets->data_ptr());
    }

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    int rc = ds41_unpack_e8m0_mode2_sfatom(
        reinterpret_cast<const uint8_t* const*>(record_ptrs_u64.data_ptr<int64_t>()),
        dst_scratch.data_ptr<uint8_t>(),
        num_active,
        static_cast<uint32_t>(sf_byte_offset),
        static_cast<uint32_t>(n_u32),
        is_w2 ? 1 : 0,
        ovf_tbl,
        ovf_off,
        reinterpret_cast<void*>(stream));
    check_cuda_rc(rc, "ds41_unpack_e8m0_mode2_sfatom");
}

void unpack_e8m0_mode2_w13_w2_torch(
    const torch::Tensor& record_ptrs_u64,
    torch::Tensor& dst_w13_scratch,
    torch::Tensor& dst_w2_scratch,
    c10::optional<torch::Tensor> overflow_exc_table,
    c10::optional<torch::Tensor> overflow_exc_offsets)
{
    TORCH_CHECK(record_ptrs_u64.is_cuda() && record_ptrs_u64.is_contiguous() && record_ptrs_u64.scalar_type() == torch::kInt64);
    TORCH_CHECK(dst_w13_scratch.is_cuda() && dst_w13_scratch.is_contiguous() && dst_w13_scratch.scalar_type() == torch::kUInt8);
    TORCH_CHECK(dst_w2_scratch.is_cuda() && dst_w2_scratch.is_contiguous() && dst_w2_scratch.scalar_type() == torch::kUInt8);

    const uint32_t num_active = static_cast<uint32_t>(record_ptrs_u64.numel());
    TORCH_CHECK(dst_w13_scratch.numel() >= static_cast<int64_t>(num_active) * DS41EPK2_W13_SF_ELEMS);
    TORCH_CHECK(dst_w2_scratch.numel() >= static_cast<int64_t>(num_active) * DS41EPK2_W2_SF_ELEMS);

    const uint32_t* ovf_tbl = nullptr;
    const uint32_t* ovf_off = nullptr;
    if (overflow_exc_table.has_value() && overflow_exc_offsets.has_value()) {
        ovf_tbl = reinterpret_cast<const uint32_t*>(overflow_exc_table->data_ptr());
        ovf_off = reinterpret_cast<const uint32_t*>(overflow_exc_offsets->data_ptr());
    }

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    int rc = ds41_unpack_e8m0_mode2_w13_w2(
        reinterpret_cast<const uint8_t* const*>(record_ptrs_u64.data_ptr<int64_t>()),
        dst_w13_scratch.data_ptr<uint8_t>(),
        dst_w2_scratch.data_ptr<uint8_t>(),
        num_active,
        ovf_tbl,
        ovf_off,
        reinterpret_cast<void*>(stream));
    check_cuda_rc(rc, "ds41_unpack_e8m0_mode2_w13_w2");
}

void unpack_e8m0_mode2_slots_w13_w2_torch(
    const torch::Tensor& slot_pool,
    int64_t slot_stride_bytes,
    const torch::Tensor& active_slot_ids,
    torch::Tensor& dst_w13_scratch,
    torch::Tensor& dst_w2_scratch,
    c10::optional<torch::Tensor> overflow_exc_table,
    c10::optional<torch::Tensor> overflow_exc_offsets)
{
    TORCH_CHECK(slot_pool.is_cuda() && slot_pool.is_contiguous());
    TORCH_CHECK(active_slot_ids.is_cuda() && active_slot_ids.is_contiguous() && active_slot_ids.scalar_type() == torch::kInt32);
    TORCH_CHECK(dst_w13_scratch.is_cuda() && dst_w13_scratch.is_contiguous() && dst_w13_scratch.scalar_type() == torch::kUInt8);
    TORCH_CHECK(dst_w2_scratch.is_cuda() && dst_w2_scratch.is_contiguous() && dst_w2_scratch.scalar_type() == torch::kUInt8);

    const uint32_t num_active = static_cast<uint32_t>(active_slot_ids.numel());
    const uint32_t* ovf_tbl = nullptr;
    const uint32_t* ovf_off = nullptr;
    if (overflow_exc_table.has_value() && overflow_exc_offsets.has_value()) {
        ovf_tbl = reinterpret_cast<const uint32_t*>(overflow_exc_table->data_ptr());
        ovf_off = reinterpret_cast<const uint32_t*>(overflow_exc_offsets->data_ptr());
    }

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    int rc = ds41_unpack_e8m0_mode2_slots_w13_w2(
        reinterpret_cast<const uint8_t*>(slot_pool.data_ptr()),
        static_cast<size_t>(slot_stride_bytes),
        active_slot_ids.data_ptr<int32_t>(),
        dst_w13_scratch.data_ptr<uint8_t>(),
        dst_w2_scratch.data_ptr<uint8_t>(),
        num_active,
        ovf_tbl,
        ovf_off,
        reinterpret_cast<void*>(stream));
    check_cuda_rc(rc, "ds41_unpack_e8m0_mode2_slots_w13_w2");
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "DeepSeek-V4.1-Flash-1214 sm_121a Mode-2 2-bit E8M0 SfAtom unpack kernels";
    m.def("unpack_e8m0_mode2_sfatom", &unpack_e8m0_mode2_sfatom_torch,
          py::arg("record_ptrs_u64"), py::arg("dst_scratch"),
          py::arg("sf_byte_offset"), py::arg("n_u32"), py::arg("is_w2"),
          py::arg("overflow_exc_table") = py::none(),
          py::arg("overflow_exc_offsets") = py::none());
    m.def("unpack_e8m0_mode2_w13_w2", &unpack_e8m0_mode2_w13_w2_torch,
          py::arg("record_ptrs_u64"), py::arg("dst_w13_scratch"), py::arg("dst_w2_scratch"),
          py::arg("overflow_exc_table") = py::none(),
          py::arg("overflow_exc_offsets") = py::none());
    m.def("unpack_e8m0_mode2_slots_w13_w2", &unpack_e8m0_mode2_slots_w13_w2_torch,
          py::arg("slot_pool"), py::arg("slot_stride_bytes"), py::arg("active_slot_ids"),
          py::arg("dst_w13_scratch"), py::arg("dst_w2_scratch"),
          py::arg("overflow_exc_table") = py::none(),
          py::arg("overflow_exc_offsets") = py::none());
}
