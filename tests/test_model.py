import torch

from ml_systems_lab.model import build_model, logits_for


def test_model_supports_batch_inference_without_gradients() -> None:
    network = build_model()
    output = logits_for(network, torch.zeros((7, 64)))

    assert output.shape == (7, 10)
    assert output.requires_grad is False
    assert network.training is False
