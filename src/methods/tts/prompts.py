
import json
import re
from pathlib import Path


DEFAULT_PROMPTS_PATH = Path(
    "src/methods/config/tts_eval_prompts.json"
)


def load_tts_prompts(
    path: str | Path = DEFAULT_PROMPTS_PATH,
) -> list[dict[str, str]]:
    """Load and validate shared TTS evaluation prompts."""
    path = Path(path)

    with path.open("r", encoding="utf-8") as file:
        prompts = json.load(file)

    if not isinstance(prompts, list) or not prompts:
        raise ValueError("Prompts must be a nonempty JSON list.")

    seen_ids = set()

    for prompt in prompts:
        if not isinstance(prompt, dict):
            raise ValueError("Each prompt must be a JSON object.")

        prompt_id = prompt.get("id")
        text = prompt.get("text")

        if not isinstance(prompt_id, str) or not re.fullmatch(
            r"[A-Za-z0-9_-]+", prompt_id
        ):
            raise ValueError(f"Invalid prompt ID: {prompt_id!r}")

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"Invalid prompt text for {prompt_id!r}"
            )

        if prompt_id in seen_ids:
            raise ValueError(f"Duplicate prompt ID: {prompt_id}")

        seen_ids.add(prompt_id)

    return prompts
