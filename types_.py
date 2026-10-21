import platform

import numpy as np
import numpy.typing as npt
import torch

Observation = npt.NDArray[np.bool_]

def validate_observation(obs: Observation) -> None:
<<<<<<< HEAD
    assert obs.shape == (210, 160, 3)
    assert obs.dtype == np.uint8


print("PyTorch:", torch.__version__)
print("CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
=======
    assert obs.shape == (20, 10)
    assert obs.dtype == np.bool_
    assert np.all(np.isin(obs, (False, True)))
>>>>>>> e82934e125388f8fcee28eec37b5a2f6e26e6eba
