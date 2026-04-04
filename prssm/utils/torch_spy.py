import torch
import torch.utils.cpp_extension
print("CUDA HOME:", torch.utils.cpp_extension.CUDA_HOME)
print("PyTorch CUDA Version:", torch.version.cuda)