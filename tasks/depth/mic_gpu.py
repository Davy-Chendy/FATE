"""Report the visible CUDA device selected by PyTorch."""


def validate_single_cuda_binding(torch_module):
    if not torch_module.cuda.is_available():
        raise RuntimeError("MIC requires a CUDA device.")
    index = torch_module.cuda.current_device()
    return {"logical_index": index, "name": torch_module.cuda.get_device_name(index)}
