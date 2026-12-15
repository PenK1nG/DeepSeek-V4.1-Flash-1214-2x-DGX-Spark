// SPDX-License-Identifier: Apache-2.0
// PyTorch pybind11 C++/CUDA extension for sm_121a Fused SwiGLU(±10) + H128 + MXFP8 kernels.

#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include "fused_hadamard_mxfp8.h"

namespace {

inline int64_t ceil_div_i64(int64_t a, int64_t b) { return (a + b - 1) / b; }

std::tuple<torch::Tensor, torch::Tensor> alloc_mxfp8_outputs(
    int64_t M, int64_t K, int sf_layout, const torch::TensorOptions& opts)
{
    auto out_fp8 = torch::empty({M, K}, opts.dtype(torch::kFloat8_e4m3fn));
    torch::Tensor out_sf;
    if (sf_layout == DS41_SF_LAYOUT_SFATOM) {
        int64_t nr = ceil_div_i64(M, 128);
        int64_t nc = K / 128;
        // Zero-init padding rows when M is not a multiple of 128
        if ((M & 127) != 0) {
            out_sf = torch::zeros({nr * nc * 512}, opts.dtype(torch::kUInt8));
        } else {
            out_sf = torch::empty({nr * nc * 512}, opts.dtype(torch::kUInt8));
        }
    } else {
        out_sf = torch::empty({M, K / 32}, opts.dtype(torch::kUInt8));
    }
    return {out_fp8, out_sf};
}

std::tuple<torch::Tensor, torch::Tensor> fused_hadamard128_mxfp8_torch(
    const torch::Tensor& x,
    c10::optional<torch::Tensor> suh,
    c10::optional<torch::Tensor> expert_ids,
    c10::optional<torch::Tensor> row_order,
    double clamp_min,
    int64_t sf_layout,
    c10::optional<torch::Tensor> out_fp8_opt,
    c10::optional<torch::Tensor> out_sf_opt)
{
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16,
                "x must be contiguous CUDA bfloat16 [M, K]");
    TORCH_CHECK(x.dim() == 2, "x must be 2D [M, K]");
    const int64_t M = x.size(0);
    const int64_t K = x.size(1);
    TORCH_CHECK(K > 0 && (K % 128 == 0), "K must be positive multiple of 128, got ", K);

    const float* suh_ptr = nullptr;
    if (suh.has_value()) {
        TORCH_CHECK(suh->is_cuda() && suh->is_contiguous() && suh->scalar_type() == torch::kFloat32,
                    "suh must be contiguous CUDA float32");
        suh_ptr = suh->data_ptr<float>();
    }
    const int32_t* exp_ptr = nullptr;
    if (expert_ids.has_value()) {
        TORCH_CHECK(expert_ids->is_cuda() && expert_ids->is_contiguous() && expert_ids->scalar_type() == torch::kInt32);
        TORCH_CHECK(expert_ids->numel() == M);
        exp_ptr = expert_ids->data_ptr<int32_t>();
    }
    const int32_t* ord_ptr = nullptr;
    if (row_order.has_value()) {
        TORCH_CHECK(row_order->is_cuda() && row_order->is_contiguous() && row_order->scalar_type() == torch::kInt32);
        TORCH_CHECK(row_order->numel() == M);
        ord_ptr = row_order->data_ptr<int32_t>();
    }

    torch::Tensor out_fp8, out_sf;
    if (out_fp8_opt.has_value() && out_sf_opt.has_value()) {
        out_fp8 = *out_fp8_opt;
        out_sf = *out_sf_opt;
    } else {
        std::tie(out_fp8, out_sf) = alloc_mxfp8_outputs(M, K, static_cast<int>(sf_layout), x.options());
    }

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    int rc = ds41_fused_hadamard128_mxfp8(
        x.data_ptr(),
        suh_ptr,
        exp_ptr,
        ord_ptr,
        reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),
        out_sf.data_ptr<uint8_t>(),
        static_cast<uint32_t>(M),
        static_cast<uint32_t>(K),
        static_cast<float>(clamp_min),
        static_cast<int>(sf_layout),
        reinterpret_cast<void*>(stream));
    TORCH_CHECK(rc == 0, "ds41_fused_hadamard128_mxfp8 failed with CUDA error ", rc);
    return {out_fp8, out_sf};
}

std::tuple<torch::Tensor, torch::Tensor> fused_swiglu_hadamard128_mxfp8_torch(
    const torch::Tensor& gate_up,
    c10::optional<torch::Tensor> route_weights,
    c10::optional<torch::Tensor> suh,
    c10::optional<torch::Tensor> expert_ids,
    c10::optional<torch::Tensor> row_order,
    double swiglu_limit,
    double clamp_min,
    bool round_swiglu_bf16,
    int64_t sf_layout,
    c10::optional<torch::Tensor> out_fp8_opt,
    c10::optional<torch::Tensor> out_sf_opt)
{
    TORCH_CHECK(gate_up.is_cuda() && gate_up.is_contiguous() && gate_up.scalar_type() == torch::kBFloat16,
                "gate_up must be contiguous CUDA bfloat16 [M, 2*I]");
    TORCH_CHECK(gate_up.dim() == 2 && (gate_up.size(1) % 256 == 0),
                "gate_up must have shape [M, 2*I] with I multiple of 128");
    const int64_t M = gate_up.size(0);
    const int64_t I = gate_up.size(1) / 2;

    const float* rw_ptr = nullptr;
    if (route_weights.has_value()) {
        TORCH_CHECK(route_weights->is_cuda() && route_weights->is_contiguous() && route_weights->scalar_type() == torch::kFloat32);
        TORCH_CHECK(route_weights->numel() == M);
        rw_ptr = route_weights->data_ptr<float>();
    }
    const float* suh_ptr = nullptr;
    if (suh.has_value()) {
        TORCH_CHECK(suh->is_cuda() && suh->is_contiguous() && suh->scalar_type() == torch::kFloat32);
        suh_ptr = suh->data_ptr<float>();
    }
    const int32_t* exp_ptr = nullptr;
    if (expert_ids.has_value()) {
        TORCH_CHECK(expert_ids->is_cuda() && expert_ids->is_contiguous() && expert_ids->scalar_type() == torch::kInt32);
        TORCH_CHECK(expert_ids->numel() == M);
        exp_ptr = expert_ids->data_ptr<int32_t>();
    }
    const int32_t* ord_ptr = nullptr;
    if (row_order.has_value()) {
        TORCH_CHECK(row_order->is_cuda() && row_order->is_contiguous() && row_order->scalar_type() == torch::kInt32);
        TORCH_CHECK(row_order->numel() == M);
        ord_ptr = row_order->data_ptr<int32_t>();
    }

    torch::Tensor out_fp8, out_sf;
    if (out_fp8_opt.has_value() && out_sf_opt.has_value()) {
        out_fp8 = *out_fp8_opt;
        out_sf = *out_sf_opt;
    } else {
        std::tie(out_fp8, out_sf) = alloc_mxfp8_outputs(M, I, static_cast<int>(sf_layout), gate_up.options());
    }

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    int rc = ds41_fused_swiglu_hadamard128_mxfp8(
        gate_up.data_ptr(),
        rw_ptr,
        suh_ptr,
        exp_ptr,
        ord_ptr,
        reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),
        out_sf.data_ptr<uint8_t>(),
        static_cast<uint32_t>(M),
        static_cast<uint32_t>(I),
        static_cast<float>(swiglu_limit),
        static_cast<float>(clamp_min),
        round_swiglu_bf16 ? 1 : 0,
        static_cast<int>(sf_layout),
        reinterpret_cast<void*>(stream));
    TORCH_CHECK(rc == 0, "ds41_fused_swiglu_hadamard128_mxfp8 failed with CUDA error ", rc);
    return {out_fp8, out_sf};
}

std::tuple<torch::Tensor, torch::Tensor> fused_hadamard512_mxfp8_torch(
    const torch::Tensor& x,
    c10::optional<torch::Tensor> suh,
    c10::optional<torch::Tensor> expert_ids,
    c10::optional<torch::Tensor> row_order,
    double clamp_min,
    int64_t sf_layout,
    c10::optional<torch::Tensor> out_fp8_opt,
    c10::optional<torch::Tensor> out_sf_opt)
{
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16,
                "x must be contiguous CUDA bfloat16 [M, K]");
    TORCH_CHECK(x.dim() == 2 && (x.size(1) % 512 == 0), "K must be positive multiple of 512");
    const int64_t M = x.size(0);
    const int64_t K = x.size(1);

    const float* suh_f32 = nullptr;
    const void* suh_f16 = nullptr;
    if (suh.has_value()) {
        TORCH_CHECK(suh->is_cuda() && suh->is_contiguous());
        if (suh->scalar_type() == torch::kFloat16) {
            suh_f16 = suh->data_ptr();
        } else {
            TORCH_CHECK(suh->scalar_type() == torch::kFloat32, "suh must be float16 or float32");
            suh_f32 = suh->data_ptr<float>();
        }
    }
    const int32_t* exp_ptr = expert_ids.has_value() ? expert_ids->data_ptr<int32_t>() : nullptr;
    const int32_t* ord_ptr = row_order.has_value() ? row_order->data_ptr<int32_t>() : nullptr;

    torch::Tensor out_fp8, out_sf;
    if (out_fp8_opt.has_value() && out_sf_opt.has_value()) {
        out_fp8 = *out_fp8_opt;
        out_sf = *out_sf_opt;
    } else {
        std::tie(out_fp8, out_sf) = alloc_mxfp8_outputs(M, K, static_cast<int>(sf_layout), x.options());
    }

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    int rc = ds41_fused_hadamard512_mxfp8(
        x.data_ptr(), suh_f32, suh_f16, exp_ptr, ord_ptr,
        reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),
        out_sf.data_ptr<uint8_t>(),
        static_cast<uint32_t>(M), static_cast<uint32_t>(K),
        static_cast<float>(clamp_min), static_cast<int>(sf_layout),
        reinterpret_cast<void*>(stream));
    TORCH_CHECK(rc == 0, "ds41_fused_hadamard512_mxfp8 failed with CUDA error ", rc);
    return {out_fp8, out_sf};
}

std::tuple<torch::Tensor, torch::Tensor> fused_p8_swiglu_h128_mxfp8_torch(
    const torch::Tensor& gate_up,
    c10::optional<torch::Tensor> route_weights,
    c10::optional<torch::Tensor> inter_scales_fp16,
    c10::optional<torch::Tensor> expert_ids,
    c10::optional<torch::Tensor> row_order,
    double swiglu_limit,
    double clamp_min,
    bool round_swiglu_bf16,
    int64_t sf_layout,
    c10::optional<torch::Tensor> out_fp8_opt,
    c10::optional<torch::Tensor> out_sf_opt)
{
    TORCH_CHECK(gate_up.is_cuda() && gate_up.is_contiguous() && gate_up.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(gate_up.dim() == 2 && (gate_up.size(1) % 256 == 0));
    const int64_t M = gate_up.size(0);
    const int64_t I = gate_up.size(1) / 2;

    const float* rw_ptr = route_weights.has_value() ? route_weights->data_ptr<float>() : nullptr;
    const void* isc_ptr = nullptr;
    if (inter_scales_fp16.has_value()) {
        TORCH_CHECK(inter_scales_fp16->is_cuda() && inter_scales_fp16->is_contiguous()
                    && inter_scales_fp16->scalar_type() == torch::kFloat16);
        isc_ptr = inter_scales_fp16->data_ptr();
    }
    const int32_t* exp_ptr = expert_ids.has_value() ? expert_ids->data_ptr<int32_t>() : nullptr;
    const int32_t* ord_ptr = row_order.has_value() ? row_order->data_ptr<int32_t>() : nullptr;

    torch::Tensor out_fp8, out_sf;
    if (out_fp8_opt.has_value() && out_sf_opt.has_value()) {
        out_fp8 = *out_fp8_opt;
        out_sf = *out_sf_opt;
    } else {
        std::tie(out_fp8, out_sf) = alloc_mxfp8_outputs(M, I, static_cast<int>(sf_layout), gate_up.options());
    }

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    int rc = ds41_fused_p8_swiglu_h128_mxfp8(
        gate_up.data_ptr(), rw_ptr, isc_ptr, exp_ptr, ord_ptr,
        reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),
        out_sf.data_ptr<uint8_t>(),
        static_cast<uint32_t>(M), static_cast<uint32_t>(I),
        static_cast<float>(swiglu_limit), static_cast<float>(clamp_min),
        round_swiglu_bf16 ? 1 : 0, static_cast<int>(sf_layout),
        reinterpret_cast<void*>(stream));
    TORCH_CHECK(rc == 0, "ds41_fused_p8_swiglu_h128_mxfp8 failed with CUDA error ", rc);
    return {out_fp8, out_sf};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "DeepSeek-V4.1-Flash-1214 sm_121a Fused SwiGLU(±10) + H128/H512 + MXFP8 kernels";
    m.def("fused_hadamard128_mxfp8", &fused_hadamard128_mxfp8_torch,
          py::arg("x"),
          py::arg("suh") = py::none(),
          py::arg("expert_ids") = py::none(),
          py::arg("row_order") = py::none(),
          py::arg("clamp_min") = 1e-4,
          py::arg("sf_layout") = 0,
          py::arg("out_fp8") = py::none(),
          py::arg("out_sf") = py::none());
    m.def("fused_hadamard512_mxfp8", &fused_hadamard512_mxfp8_torch,
          py::arg("x"),
          py::arg("suh") = py::none(),
          py::arg("expert_ids") = py::none(),
          py::arg("row_order") = py::none(),
          py::arg("clamp_min") = 1e-4,
          py::arg("sf_layout") = 0,
          py::arg("out_fp8") = py::none(),
          py::arg("out_sf") = py::none());
    m.def("fused_swiglu_hadamard128_mxfp8", &fused_swiglu_hadamard128_mxfp8_torch,
          py::arg("gate_up"),
          py::arg("route_weights") = py::none(),
          py::arg("suh") = py::none(),
          py::arg("expert_ids") = py::none(),
          py::arg("row_order") = py::none(),
          py::arg("swiglu_limit") = 10.0,
          py::arg("clamp_min") = 1e-4,
          py::arg("round_swiglu_bf16") = false,
          py::arg("sf_layout") = 0,
          py::arg("out_fp8") = py::none(),
          py::arg("out_sf") = py::none());
    m.def("fused_p8_swiglu_h128_mxfp8", &fused_p8_swiglu_h128_mxfp8_torch,
          py::arg("gate_up"),
          py::arg("route_weights") = py::none(),
          py::arg("inter_scales_fp16") = py::none(),
          py::arg("expert_ids") = py::none(),
          py::arg("row_order") = py::none(),
          py::arg("swiglu_limit") = 10.0,
          py::arg("clamp_min") = 1e-4,
          py::arg("round_swiglu_bf16") = false,
          py::arg("sf_layout") = 0,
          py::arg("out_fp8") = py::none(),
          py::arg("out_sf") = py::none());
}
