import platform

import numpy as np
import numpy.typing as npt
import torch

Observation = npt.NDArray[np.uint8]

def validate_observation(obs: Observation) -> None:
    assert obs.shape == (210, 160, 3)
    assert obs.dtype == np.uint8


print("PyTorch:", torch.__version__)
print("CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))