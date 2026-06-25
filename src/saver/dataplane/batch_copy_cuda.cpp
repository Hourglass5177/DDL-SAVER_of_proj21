#include <torch/extension.h>
#include <cuda_runtime.h>
#include <vector>

// Dedicated stream — all copies enqueued together,
// caller synchronizes externally via batched_copy_wait().
static cudaStream_t _stream = nullptr;
static void _init() { if (!_stream) cudaStreamCreate(&_stream); }

// N async copies on dedicated stream. Caller must ensure CPU tensors
// are in pinned memory (cudaHostRegister or pin_memory()).
std::vector<torch::Tensor> batched_copy_to_gpu(
    std::vector<torch::Tensor> dsts,
    std::vector<torch::Tensor> srcs) {

    TORCH_CHECK(dsts.size() == srcs.size());
    _init();

    for (size_t i = 0; i < dsts.size(); i++) {
        cudaMemcpyAsync(
            dsts[i].data_ptr(),
            srcs[i].data_ptr(),
            srcs[i].numel() * srcs[i].element_size(),
            cudaMemcpyDefault,  // auto: H2D/D2H/Default
            _stream
        );
    }
    return {};
}

std::vector<torch::Tensor> batched_copy_wait() {
    if (_stream) cudaStreamSynchronize(_stream);
    return {};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("batched_copy_to_gpu", &batched_copy_to_gpu);
    m.def("batched_copy_wait", &batched_copy_wait);
}
