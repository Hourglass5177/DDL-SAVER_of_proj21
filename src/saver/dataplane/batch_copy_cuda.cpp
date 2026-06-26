#include <torch/extension.h>
#include <cuda_runtime.h>
#include <vector>

static cudaStream_t _stream = nullptr;
static void _init() { if (!_stream) cudaStreamCreate(&_stream); }

std::vector<torch::Tensor> batched_copy_to_gpu(
    std::vector<torch::Tensor> dsts,
    std::vector<torch::Tensor> srcs) {

    TORCH_CHECK(dsts.size() == srcs.size());
    if (dsts.empty()) return {};
    _init();

    auto stream = at::cuda::getCurrentCUDAStream(dsts[0].device().index());
    if (stream.stream() != _stream) {
        // Use the caller's current stream, not our global one
        for (size_t i = 0; i < dsts.size(); i++) {
            auto nbytes = srcs[i].numel() * srcs[i].element_size();
            cudaMemcpyAsync(
                dsts[i].data_ptr(), srcs[i].data_ptr(), nbytes,
                cudaMemcpyHostToDevice,
                stream.stream()
            );
        }
    } else {
        for (size_t i = 0; i < dsts.size(); i++) {
            auto nbytes = srcs[i].numel() * srcs[i].element_size();
            cudaMemcpyAsync(
                dsts[i].data_ptr(), srcs[i].data_ptr(), nbytes,
                cudaMemcpyHostToDevice,
                _stream
            );
        }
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
