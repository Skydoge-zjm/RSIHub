"""Resolve one provider/model selection before launching a baseline."""

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

from evolve.runtime.config import model_endpoint_digest, normalize_model_endpoint

_ALIAS = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


@dataclass(frozen=True)
class ModelSelection:
    provider: str | None
    model: str
    clock_model: str
    api_model: str
    base_url: str
    api_key: str = field(repr=False)

    def receipt(self) -> dict[str, str | None]:
        return {
            "provider": self.provider,
            "model": self.model,
            "api_model": self.api_model,
            "endpoint_digest": model_endpoint_digest(self.base_url),
        }


def read_toml(path: Path) -> dict:
    with path.open("rb") as file:
        return tomllib.load(file)


def config_path(directory: Path, value: str) -> Path:
    return directory / Path(value).expanduser()


def required_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or any(char in value for char in "\r\n\0"):
        raise ValueError(f"Set {label} to a non-empty string.")
    return value.strip()


def read_env_file(path: Path) -> dict[str, str | None]:
    with path.open(encoding="utf-8-sig") as file:
        return dotenv_values(stream=file, interpolate=False)


def select_model(providers_file: Path, model_info: dict, provider: str, model: str) -> ModelSelection:
    for label, alias in (("provider", provider), ("model", model)):
        if not _ALIAS.fullmatch(alias):
            raise ValueError(f"{label} aliases must use letters, digits, periods, underscores or hyphens.")

    providers = read_toml(providers_file).get("providers")
    provider_config = providers.get(provider) if isinstance(providers, dict) else None
    if not isinstance(provider_config, dict):
        raise ValueError(f"Provider {provider!r} is missing from {providers_file}.")
    models = model_info.get("models")
    provider_models = models.get(provider) if isinstance(models, dict) else None
    model_config = provider_models.get(model) if isinstance(provider_models, dict) else None
    if not isinstance(model_config, dict):
        raise ValueError(f"Model {model!r} is missing under provider {provider!r} in model_info.toml.")

    provider_label, model_label = f"providers.{provider}", f"models.{provider}.{model}"
    if set(provider_config) - {"base_url", "api_key"}:
        raise ValueError(f"{provider_label} accepts only base_url and api_key.")
    if set(model_config) - {"api_model", "clock_model"}:
        raise ValueError(f"{model_label} accepts only api_model and clock_model.")
    base_url = required_text(provider_config.get("base_url"), f"{provider_label}.base_url")
    api_key = required_text(provider_config.get("api_key"), f"{provider_label}.api_key")
    clock_model = required_text(model_config.get("clock_model", model), f"{model_label}.clock_model")
    api_model = required_text(model_config.get("api_model", model), f"{model_label}.api_model")
    return ModelSelection(provider, model, clock_model, api_model, normalize_model_endpoint(base_url), api_key)


def legacy_model(env_path: Path, model: str) -> ModelSelection:
    values = read_env_file(env_path)
    base_url = required_text(values.get("OPENAI_BASE_URL"), "OPENAI_BASE_URL in api_env_file")
    api_key = required_text(values.get("OPENAI_API_KEY") or values.get("MSWEA_API_KEY"), "API key in api_env_file")
    return ModelSelection(None, model, model, model, normalize_model_endpoint(base_url), api_key)
