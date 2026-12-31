"""Shared GPU policy for Spark training and benchmark entry points."""

import torch


def require_gpu(device: torch.device | str = "cuda") -> torch.device:
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Spark experiments require a CUDA GPU. Use Kaggle GPU or Colab T4.")
    torch.cuda.get_device_properties(device)
    return device


def gpu_metadata(device: torch.device) -> dict[str, str]:
    require_gpu(device)
    return {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
    }
