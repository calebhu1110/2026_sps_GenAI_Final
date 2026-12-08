"""The default model URL and sha256 agree across docker-compose.yml, .env.example and README."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://huggingface.co/Calebhu/fire-parser-v1/resolve/main/Llama-3.2-3B-Instruct.Q4_K_M.gguf"
SHA = "77edac3329e3cdd4bbb6a8a3fb1c87c7b80411b8d9ffa31eae1c02ff415a36cb"


def test_compose_defaults_to_the_published_gguf():
    compose = (ROOT / "docker-compose.yml").read_text()
    assert f"${{MODEL_GGUF_URL:-{URL}}}" in compose
    assert f"${{MODEL_GGUF_SHA256:-{SHA}}}" in compose


def test_env_example_matches_compose_defaults():
    env = dict(re.findall(r"^(MODEL_GGUF_\w+)=(.*)$", (ROOT / ".env.example").read_text(), re.M))
    assert env == {"MODEL_GGUF_URL": URL, "MODEL_GGUF_SHA256": SHA}


def test_readme_and_model_card_say_built_with_llama():
    readme = (ROOT / "README.md").read_text()
    card = (ROOT / "docs" / "hf_model_card.md").read_text()
    assert "huggingface.co/Calebhu/fire-parser-v1" in readme
    assert "Built with Llama" in readme and "Built with Llama" in card
    assert SHA in card and "license: llama3.2" in card
