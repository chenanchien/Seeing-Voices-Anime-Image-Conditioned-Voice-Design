import torch
import torch.nn.functional as F

from src.methods.m2.model import M2Denoiser


def test_m2_forward_backward():
    torch.manual_seed(42)

    model = M2Denoiser(
        speaker_dim=2048,
        image_dim=768,
        hidden_dim=1024,
        time_dim=256,
        num_blocks=4,
    )

    batch_size = 2

    x_t = torch.randn(batch_size, 2048)
    timesteps = torch.randint(0, 1000, (batch_size,))
    image_embedding = torch.randn(batch_size, 768)

    model.train()

    predicted_noise = model(
        x_t=x_t,
        timesteps=timesteps,
        image_embedding=image_embedding,
    )

    assert predicted_noise.shape == (batch_size, 2048)
    assert torch.isfinite(predicted_noise).all()

    target_noise = torch.randn_like(predicted_noise)
    loss = F.mse_loss(predicted_noise, target_noise)
    loss.backward()

    assert model.output_head[-1].weight.grad is not None
    assert torch.isfinite(model.output_head[-1].weight.grad).all()
    assert model.output_head[-1].weight.grad.abs().sum() > 0


def test_m2_classifier_free_guidance():
    torch.manual_seed(42)

    model = M2Denoiser()
    model.eval()

    batch_size = 2

    x_t = torch.randn(batch_size, 2048)
    timesteps = torch.randint(0, 1000, (batch_size,))
    image_embedding = torch.randn(batch_size, 768)

    with torch.no_grad():
        conditional_output = model(
            x_t,
            timesteps,
            image_embedding,
        )

        unconditional_output = model(
            x_t,
            timesteps,
            image_embedding,
            force_unconditional=True,
        )

        dropped_output = model(
            x_t,
            timesteps,
            image_embedding,
            cond_drop_mask=torch.ones(batch_size, dtype=torch.bool),
        )

    assert conditional_output.shape == (batch_size, 2048)
    assert unconditional_output.shape == (batch_size, 2048)
    assert torch.allclose(unconditional_output, dropped_output)