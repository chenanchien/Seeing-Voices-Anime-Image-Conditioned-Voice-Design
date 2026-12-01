
import torch

from src.methods.m2.diffusion import GaussianDiffusion
from src.methods.m2.model import M2Denoiser
from src.methods.m2.objectives import M2ConditionalObjective


def test_m2_v2_objectives_backward():
    torch.manual_seed(42)

    model = M2Denoiser(
        speaker_dim=32,
        image_dim=16,
        hidden_dim=64,
        time_dim=32,
        num_blocks=2,
        dropout=0.0,
        cond_dropout=0.1,
    )

    diffusion = GaussianDiffusion(
        num_timesteps=100,
        speaker_scale=0.5,
    )

    objective = M2ConditionalObjective(
        lambda_cos=0.1,
        lambda_rank=1.0,
        ranking_margin=0.02,
        rank_t_min=40,
        rank_t_max=85,
        cos_t_max=70,
    )

    speakers = torch.randn(4, 32)
    images = torch.randn(4, 16)
    character_ids = ["a", "b", "c", "d"]

    losses = objective(
        model=model,
        diffusion=diffusion,
        speaker_embedding=speakers,
        image_embedding=images,
        character_ids=character_ids,
    )

    for name in ["total", "noise", "cosine", "ranking"]:
        assert torch.isfinite(losses[name])
        assert losses[name].ndim == 0

    assert losses["valid_pairs"].item() == 4

    expected = (
        losses["noise"]
        + 0.1 * losses["cosine"]
        + losses["ranking"]
    )

    assert torch.allclose(losses["total"], expected)

    losses["total"].backward()

    gradient = model.output_head[-1].weight.grad

    assert gradient is not None
    assert torch.isfinite(gradient).all()
    assert gradient.abs().sum() > 0
