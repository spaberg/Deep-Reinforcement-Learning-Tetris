import numpy as np
import numpy.typing as npt

Observation = npt.NDArray[np.bool_]

def validate_observation(obs: Observation) -> None:
    assert obs.shape == (20, 10)
    assert obs.dtype == np.bool_
    assert np.all(np.isin(obs, (False, True)))
