import platform

import numpy as np
import numpy.typing as npt
import torch

Observation = npt.NDArray[np.bool_]

def validate_observation(obs: Observation) -> None:
    assert obs.shape == (20, 10)
    assert obs.dtype == np.bool_
    assert np.all(np.isin(obs, (False, True)))


print("PyTorch:", torch.__version__)
print("CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
