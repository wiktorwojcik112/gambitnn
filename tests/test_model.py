import numpy as np
import torch
from gambitnn.net.model import make_model
from gambitnn.net.move_encoding import POLICY_SIZE


def test_model_forward_shapes():
    model = make_model(device=torch.device("cpu"))
    dummy = np.zeros((13, 8, 8), dtype=np.float32)
    p, v = model(dummy)
    assert p.shape[0] == 1
    assert v.shape[0] == 1
    # policy logits should match final linear size
    assert p.shape[1] == POLICY_SIZE
