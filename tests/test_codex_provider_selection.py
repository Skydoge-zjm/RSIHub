import json
import sys

import pytest

from evolve.integrations.harbor._model_selection import read_toml, select_model
from scripts.examples.codex_baseline import run as campaign


def test_deepswe11_uses_the_frozen_build_split():
    assert campaign.SUITES["deepswe11"] == ("deepswe-1.1-split-v2/build", "deep")


def test_experiment_selects_a_provider_for_the_same_model(tmp_path, monkeypatch, capsys):
    providers = tmp_path / "providers.toml"
    providers.write_text(
        """
[providers.direct]
base_url = "https://direct.example/v1/"
api_key = "direct-test-secret"

[providers.relay]
base_url = "https://relay.example/v1"
api_key = "relay-test-secret"
max_transport_attempts = 10
""",
        encoding="utf-8",
    )
    models = tmp_path / "model_info.toml"
    models.write_text(
        """
[profiles."gpt-6.1-terra"]
reasoning_effort = "high"
tokens_per_second = 37
max_output_tokens = 32768
context_window = 131072

[models.direct."gpt-6.1-terra"]

[models.relay."gpt-6.1-terra"]
api_model = "relay/terra"
""",
        encoding="utf-8",
    )
    model = "gpt-6.1-terra"
    model_info = read_toml(models)
    direct = select_model(providers, model_info, "direct", model)
    relay = select_model(providers, model_info, "relay", model)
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
    assert direct.max_transport_attempts == 4
    assert relay.max_transport_attempts == 10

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
            f'provider="{provider}"\nmodel="{model}"\n{run_root}',
            encoding="utf-8",
        )

    for selection in (direct, relay):
        write_experiment(selection.provider)
        assert campaign.main() == 0
        run_root = tmp_path / "runtime" / f"codex-{campaign.MODE}-h0" / selection.provider / model
        manifest = (run_root / "manifest.json").read_text(encoding="utf-8")
        config = (run_root / "tb21.json").read_text(encoding="utf-8")
        receipt = json.loads(manifest)
        assert receipt["model_selection"] == selection.receipt()
        assert receipt["tokens_per_second"] == 37
        assert receipt["model_max_output_tokens"] == 32768
        assert receipt["max_transport_attempts"] == selection.max_transport_attempts
        agent = json.loads(config)["agents"][0]
        assert agent["model_name"] == f"openai/{model}"
        assert agent["env"]["MODEL_CONTEXT_WINDOW"] == "131072"
        assert selection.api_key not in manifest + config + capsys.readouterr().out

    write_experiment("relay", f'run_root="runtime/codex-{campaign.MODE}-h0/direct/{model}"\n')
    with pytest.raises(SystemExit, match="provider or API model"):
        campaign.main()


def test_unselected_provider_credentials_are_optional(tmp_path):
    providers = tmp_path / "providers.toml"
    providers.write_text(
        """
[providers.missing]
base_url = "https://missing.example/v1"
api_key = ""

[providers.working]
base_url = "https://working.example/v1"
api_key = "test-secret"
""",
        encoding="utf-8",
    )
    info = {
        "models": {
            "missing": {"luna": {}},
            "working": {"luna": {"api_model": "work/luna", "clock_model": "gpt-6-luna"}},
        }
    }
    selected = select_model(providers, info, "working", "luna")
    assert selected.api_model == "work/luna"
    assert selected.clock_model == "gpt-6-luna"
    with pytest.raises(ValueError, match=r"providers\.missing\.api_key"):
        select_model(providers, info, "missing", "luna")
    with pytest.raises(ValueError, match="missing under provider"):
        select_model(providers, info, "working", "terra")


@pytest.mark.parametrize("attempts", [0, -1, True, 1.5, "10"])
def test_provider_transport_attempts_must_be_a_positive_integer(tmp_path, attempts):
    providers = tmp_path / "providers.toml"
    providers.write_text(
        f'[providers.test]\nbase_url="https://example.test/v1"\n'
        f'api_key="secret"\nmax_transport_attempts={json.dumps(attempts)}\n',
        encoding="utf-8",
    )
    info = {"models": {"test": {"model": {}}}}

    with pytest.raises(ValueError, match=r"providers\.test\.max_transport_attempts"):
        select_model(providers, info, "test", "model")
