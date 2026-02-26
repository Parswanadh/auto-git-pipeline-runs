"""Minimal stub module to resolve import errors."""

# Basic Tensor placeholder
class Tensor:
    pass


# Mock neural-network components
class Linear:
    def __init__(self, *args, **kwargs):
        pass


class Conv2d:
    def __init__(self, *args, **kwargs):
        pass


class Module:
    def __init__(self, *args, **kwargs):
        pass


# Create a submodule named `nn` that mimics torch.nn
nn = type(
    "nn",
    (),
    {
        "Linear": Linear,
        "Conv2d": Conv2d,
        "Module": Module,
    },
)

# Expose `nn` as an attribute of the torch module so that `import torch.nn` works
import sys
setattr(sys.modules[__name__], "nn", nn)