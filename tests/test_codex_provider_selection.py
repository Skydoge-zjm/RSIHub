import json
import sys

import pytest

from evolve.integrations.harbor._model_selection import select_model
from scripts.examples.codex_baseline import run as campaign


def test_experiment_selects_a_provider_for_the_same_model(tmp_path, monkeypatch, capsys):
    providers = tmp_path / "model_providers.local.toml"
    providers.write_text(
        """
[providers.direct]
base_url = "https://direct.example/v1/"
api_key = "direct-test-secret"
[providers.direct.models."gpt-6.1-terra"]

[providers.relay]
api_env_file = "relay.env"
[providers.relay.models."gpt-6.1-terra"]
api_model = "relay/terra"
""",
        encoding="utf-8",
    )
    (tmp_path / "relay.env").write_text(
        "OPENAI_BASE_URL=https://relay.example/v1\nOPENAI_API_KEY=relay-test-secret\n", encoding="utf-8"
    )
    model = "gpt-6.1-terra"
    direct = select_model(providers, "direct", model)
    relay = select_model(providers, "relay", model)
    assert (direct.base_url, direct.api_key, direct.api_model) == (
        "https://direct.example/v1",
        "direct-test-secret",
        model,
    )
    assert (relay.base_url, relay.api_key, relay.api_model) == (
        "https://relay.example/v1",
        "relay-test-secret",
        "relay/terra",
    )
    assert direct.clock_model == relay.clock_model == model
    assert direct.effort == relay.effort

    experiment = tmp_path / "codex-baseline.toml"
    monkeypatch.setattr(campaign, "TASK_ROOT", tmp_path)
    monkeypatch.setattr(campaign, "read_plan", lambda: {"network": {"proxy_url": ""}})
    monkeypatch.setattr(
        campaign,
        "mount",
        lambda source, target, **kwargs: {"type": "bind", "source": str(source), "target": target, **kwargs},
    )
    monkeypatch.setattr(campaign, "check_images", lambda images: {"missing": []})
    monkeypatch.setattr(campaign, "check_bridge_binary", lambda images, assets: {"failed": []})
    monkeypatch.setattr(sys, "argv", ["run.py", "--experiment", str(experiment), "--check"])

    def write_experiment(provider, run_root=""):
        experiment.write_text(
            f'providers_file="{providers.name}"\nprovider="{provider}"\nmodel="{model}"\n{run_root}',
            encoding="utf-8",
        )

    for selection in (direct, relay):
        write_experiment(selection.provider)
        assert campaign.main() == 0
        run_root = tmp_path / "runtime" / f"codex-{campaign.MODE}-h0" / selection.provider / model
        manifest = (run_root / "manifest.json").read_text(encoding="utf-8")
        config = (run_root / "tb21.json").read_text(encoding="utf-8")
        assert json.loads(manifest)["model_selection"] == selection.receipt()
        assert json.loads(config)["agents"][0]["model_name"] == f"openai/{model}"
        assert selection.api_key not in manifest + config + capsys.readouterr().out

    write_experiment("relay", f'run_root="runtime/codex-{campaign.MODE}-h0/direct/{model}"\n')
    with pytest.raises(SystemExit, match="provider or API model"):
        campaign.main()


def test_unselected_provider_credentials_are_optional(tmp_path):
    providers = tmp_path / "providers.toml"
    providers.write_text(
        """
[providers.missing]
api_env_file = "missing.env"
[providers.missing.models.luna]
clock_model = "gpt-6-luna"

[providers.working]
base_url = "https://working.example/v1"
api_key = "test-secret"
[providers.working.models.luna]
api_model = "work/luna"
clock_model = "gpt-6-luna"
""",
        encoding="utf-8",
    )
    selected = select_model(providers, "working", "luna")
    assert selected.api_model == "work/luna"
    assert selected.clock_model == "gpt-6-luna"
    with pytest.raises(FileNotFoundError, match="missing.env"):
        select_model(providers, "missing", "luna")
    with pytest.raises(ValueError, match="missing under provider"):
        select_model(providers, "working", "terra")
