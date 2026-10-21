import numpy as np
import numpy.typing as npt

Observation = npt.NDArray[np.uint8]

def validate_observation(obs: Observation) -> None:
    assert obs.shape == (210, 160, 3)
    assert obs.dtype == np.uint8