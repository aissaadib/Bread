"""PyTorch helpers (upstream ClipsAI, minus the optional pynvml dependency)."""

import logging
import random

from .exceptions import InvalidComputeDeviceError

import torch


def get_valid_torch_devices() -> list:
    return ["cpu", "cuda", "mps"]


def check_valid_torch_device(device: str) -> str | None:
    valid_devices = get_valid_torch_devices()
    if device not in valid_devices:
        return "Compute device needs to be one of '{}', not '{}'.".format(valid_devices, device)
    return None


def is_valid_torch_device(device: str) -> bool:
    return check_valid_torch_device(device) is None


def assert_valid_torch_device(device: str) -> None:
    msg = check_valid_torch_device(device)
    if msg is not None:
        raise InvalidComputeDeviceError(msg)


def get_compute_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def check_compute_device_available(device: str) -> str | None:
    msg = check_valid_torch_device(device)
    if msg is not None:
        return msg
    if device == "cuda" and torch.cuda.is_available() is False:
        return "Device 'cuda' is not available for computation on this machine"
    if device == "mps" and torch.backends.mps.is_available() is False:
        return "Device 'mps' is not available for computation on this machine"
    return None


def is_compute_device_available(device: str) -> bool:
    return check_compute_device_available(device) is None


def assert_compute_device_available(device: str) -> None:
    error = check_compute_device_available(device)
    if error is not None:
        raise InvalidComputeDeviceError(error)


def max_magnitude_2d(tensor: torch.Tensor, dim: int) -> torch.Tensor:
    """Return the signed value with the largest magnitude along ``dim``."""
    if torch.is_tensor(tensor) is False:
        msg = "tensor must be of type 'torch.Tensor' not {}".format(type(tensor))
        logging.error(msg)
        raise TypeError(msg)
    if isinstance(dim, int) is False:
        msg = "dim must be of type 'int' not {}".format(type(tensor))
        logging.error(msg)
        raise TypeError(msg)
    if dim not in [0, 1]:
        raise ValueError("dim must be '0' or '1', not {}".format(dim))

    positive_tensor = torch.abs(tensor)
    _, max_idcs = torch.max(positive_tensor, dim)
    dim0, dim1 = tensor.shape
    if dim == 0:
        return tensor[max_idcs, range(dim1)]
    return tensor[range(dim0), max_idcs]


def reset_seed(number: int) -> None:
    random.seed(number)
    torch.manual_seed(number)


def mem_stats() -> dict:
    total_gpu_memory = 0
    free_gpu_memory = 0
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        free_gpu_memory, total_gpu_memory = free, total
    try:
        import psutil

        memory = psutil.virtual_memory()
        total_cpu_memory, free_cpu_memory = memory.total, memory.available
    except Exception:  # psutil is optional for Bread
        total_cpu_memory, free_cpu_memory = 0, 0
    return {
        "gpu": {"total": total_gpu_memory, "free": free_gpu_memory},
        "cpu": {"total": total_cpu_memory, "free": free_cpu_memory},
    }


def get_free_cpu_memory() -> int:
    try:
        import psutil

        return psutil.virtual_memory().available
    except Exception:
        return 0
