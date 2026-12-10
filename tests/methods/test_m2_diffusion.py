
import torch

from src.methods.m2.model import M2Denoiser
from src.methods.m2.diffusion import GaussianDiffusion


def create_test_model():
    return M2Denoiser(
        speaker_dim=32,
        image_dim=16,
        hidden_dim=64,
        time_dim=32,
        num_blocks=2,
        dropout=0.0,
        cond_dropout=0.1,
    )


def test_q_sample():
    torch.manual_seed(42)

    diffusion = GaussianDiffusion(num_timesteps=10)

    x_0 = torch.randn(4, 32)
    timesteps = torch.tensor([0, 1, 5, 9])
    noise = torch.randn_like(x_0)

    x_t, returned_noise = diffusion.q_sample(
        x_0,
        timesteps,
        noise=noise,
    )

    expected = (
        diffusion.sqrt_alphas_cumprod[timesteps, None] * x_0
        + diffusion.sqrt_one_minus_alphas_cumprod[
            timesteps, None
        ] * noise
    )

    assert x_t.shape == (4, 32)
    assert torch.allclose(x_t, expected)
    assert torch.equal(returned_noise, noise)


def test_training_loss_and_gradients():
    torch.manual_seed(42)

    model = create_test_model()
    diffusion = GaussianDiffusion(num_timesteps=10)

    speaker = torch.randn(4, 32)
    images = torch.randn(4, 16)

    loss = diffusion.training_loss(
        model,
        speaker,
        images,
    )

    assert loss.ndim == 0
    assert torch.isfinite(loss)

    loss.backward()

    gradient = model.output_head[-1].weight.grad

    assert gradient is not None
    assert torch.isfinite(gradient).all()
    assert gradient.abs().sum() > 0


def test_reverse_sampling_and_cfg():
    torch.manual_seed(42)

    model = create_test_model()
    diffusion = GaussianDiffusion(
        num_timesteps=8,
        speaker_scale=0.5,
    )

    images = torch.randn(2, 16)

    generated = diffusion.sample(
        model=model,
        image_embedding=images,
        cfg_scale=2.0,
    )

    assert generated.shape == (2, 32)
    assert torch.isfinite(generated).all()


def test_speaker_scale_roundtrip():
    diffusion = GaussianDiffusion(
        num_timesteps=10,
        speaker_scale=0.4,
    )

    original = torch.randn(4, 32)

    normalized = diffusion.normalize_speaker(original)
    restored = diffusion.denormalize_speaker(normalized)

    assert torch.allclose(original, restored, atol=1e-6)


def test_final_step_is_deterministic():
    torch.manual_seed(42)

    model = create_test_model()
    model.eval()

    diffusion = GaussianDiffusion(num_timesteps=10)

    x_t = torch.randn(2, 32)
    images = torch.randn(2, 16)
    timesteps = torch.zeros(2, dtype=torch.long)

    with torch.no_grad():
        mean, _ = diffusion.p_mean_variance(
            model,
            x_t,
            timesteps,
            images,
        )

        result = diffusion.p_sample(
            model,
            x_t,
            timesteps,
            images,
        )

    assert torch.allclose(result, mean)
