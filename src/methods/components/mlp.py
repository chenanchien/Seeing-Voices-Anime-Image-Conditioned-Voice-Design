
import torch.nn as nn
import torch.nn.functional as F


class VoiceMLP(nn.Module):
    """Map image embeddings into the speaker embedding space."""

    def __init__(
        self,
        input_dim=768,
        hidden_dim=1024,
        output_dim=2048,
        normalize_output=False,
    ):
        super().__init__()

        self.normalize_output = normalize_output

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, image_embedding):
        voice_embedding = self.network(image_embedding)

        if self.normalize_output:
            voice_embedding = F.normalize(
                voice_embedding,
                dim=-1,
            )

        return voice_embedding
