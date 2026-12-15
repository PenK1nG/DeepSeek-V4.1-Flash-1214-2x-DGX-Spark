// SPDX-License-Identifier: MIT
// Optional PyTorch C++/CUDA extension binding for TrellisMX K=3 tail-biting Viterbi.
// Note: `tools/quantize_trellismx.py` also supports zero-ABI-dependency ctypes loading of
// `libtrellismx_viterbi.so` built directly with `nvcc -O3 -arch=sm_121a --shared -Xcompiler -fPIC`.

#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include "trellismx_viterbi.h"

namespace {

std::tuple<torch::Tensor, torch::Tensor> init_npk_lut_torch(int64_t device_index) {
    auto opts_u16 = torch::TensorOptions().dtype(torch::kInt16).device(torch::kCUDA, device_index);
    auto opts_u8 = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, device_index);
    auto lut_fp16 = torch::empty({65536}, opts_u16);
    auto lut_e4m3 = torch::empty({65536}, opts_u8);
    auto stream = at::cuda::getCurrentCUDAStream(device_index);
    int rc = trellismx_init_npk_lut(
        reinterpret_cast<uint16_t*>(lut_fp16.data_ptr<int16_t>()),
        lut_e4m3.data_ptr<uint8_t>(),
        stream.stream()
    );
    TORCH_CHECK(rc == 0, "trellismx_init_npk_lut failed with cudaError=", rc);
    return std::make_tuple(lut_fp16, lut_e4m3);
}

std::tuple<torch::Tensor, torch::Tensor> encode_k3_torch(
    torch::Tensor tiles_in,
    torch::Tensor lut_fp16,
    torch::Tensor scratch,
    int64_t grid_blocks,
    int64_t warmup_steps,
    bool return_recon
) {
    TORCH_CHECK(tiles_in.is_cuda() && tiles_in.dtype() == torch::kFloat32, "tiles_in must be CUDA float32");
    TORCH_CHECK(tiles_in.dim() == 2 && tiles_in.size(1) == 256, "tiles_in must be [N, 256]");
    TORCH_CHECK(lut_fp16.is_cuda() && lut_fp16.numel() == 65536, "lut_fp16 must have 65536 entries");
    TORCH_CHECK(scratch.is_cuda() && scratch.dtype() == torch::kUInt8, "scratch must be CUDA uint8");
    auto tiles_c = tiles_in.contiguous();
    const int n_tiles = static_cast<int>(tiles_c.size(0));
    const int gb = (grid_blocks > 0) ? static_cast<int>(grid_blocks) : trellismx_device_sm_count();
    const size_t need = trellismx_viterbi_k3_scratch_bytes(gb);
    TORCH_CHECK(static_cast<size_t>(scratch.numel()) >= need, "scratch too small");

    auto out_packed = torch::empty({n_tiles, 48}, tiles_c.options().dtype(torch::kInt16));
    torch::Tensor out_recon;
    float* recon_ptr = nullptr;
    if (return_recon) {
        out_recon = torch::empty({n_tiles, 256}, tiles_c.options().dtype(torch::kFloat32));
        recon_ptr = out_recon.data_ptr<float>();
    } else {
        out_recon = torch::empty({0}, tiles_c.options().dtype(torch::kFloat32));
    }

    auto stream = at::cuda::getCurrentCUDAStream(tiles_c.get_device());
    int rc = trellismx_viterbi_k3_encode(
        tiles_c.data_ptr<float>(),
        reinterpret_cast<const uint16_t*>(lut_fp16.data_ptr()),
        scratch.data_ptr<uint8_t>(),
        out_packed.data_ptr<int16_t>(),
        recon_ptr,
        n_tiles,
        gb,
        static_cast<int>(warmup_steps),
        stream.stream()
    );
    TORCH_CHECK(rc == 0, "trellismx_viterbi_k3_encode failed with cudaError=", rc);
    return std::make_tuple(out_packed, out_recon);
}

torch::Tensor decode_k3_torch(torch::Tensor packed_in, torch::Tensor lut_fp16) {
    TORCH_CHECK(packed_in.is_cuda() && packed_in.dtype() == torch::kInt16, "packed_in must be CUDA int16");
    TORCH_CHECK(packed_in.dim() == 2 && packed_in.size(1) == 48, "packed_in must be [N, 48]");
    auto packed_c = packed_in.contiguous();
    const int n_tiles = static_cast<int>(packed_c.size(0));
    auto out_vals = torch::empty({n_tiles, 256}, packed_c.options().dtype(torch::kFloat32));
    auto stream = at::cuda::getCurrentCUDAStream(packed_c.get_device());
    int rc = trellismx_viterbi_k3_decode(
        packed_c.data_ptr<int16_t>(),
        reinterpret_cast<const uint16_t*>(lut_fp16.data_ptr()),
        out_vals.data_ptr<float>(),
        n_tiles,
        stream.stream()
    );
    TORCH_CHECK(rc == 0, "trellismx_viterbi_k3_decode failed with cudaError=", rc);
    return out_vals;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init_npk_lut", &init_npk_lut_torch, "Initialize 65536-entry procedural-NPK E4M3 LUT");
    m.def("encode_k3", &encode_k3_torch, "Tail-biting 16-bit TrellisMX K=3 Viterbi encoder");
    m.def("decode_k3", &decode_k3_torch, "Bit-exact TrellisMX K=3 tile decoder");
    m.def("sm_count", &trellismx_device_sm_count, "Query active CUDA device SM count");
    m.def("scratch_bytes", &trellismx_viterbi_k3_scratch_bytes, "Query scratch buffer bytes");
}
