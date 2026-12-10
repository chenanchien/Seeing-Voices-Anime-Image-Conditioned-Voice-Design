
from src.methods.components.mlp import VoiceMLP


class M1Mapper(VoiceMLP):
    """Actor-aware image-to-speaker embedding mapper."""

    def __init__(
        self,
        input_dim=768,
        hidden_dim=1024,
        output_dim=2048,
        normalize_output=False,
    ):
        super().__init__(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            normalize_output=normalize_output,
        )
