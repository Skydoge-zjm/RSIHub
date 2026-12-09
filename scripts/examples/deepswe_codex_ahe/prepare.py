"""Initialize the DeepSWE Codex AHE recipe for the existing workspace console."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

import yaml

from evolve.integrations.harbor._model_clock import parse_model_profiles
from evolve.integrations.harbor._model_selection import CLOCK_AGENT_URL, config_path, read_toml, select_model
from evolve.splits import discover_task_names, local_dataset_identity
from scripts.examples.codex_baseline import run as baseline

HERE = Path(__file__).resolve().parent
DATASET = baseline.TASK_ROOT / "datasets/deepswe-1.1-split-v2"
BUILD_DIGEST = "4994f420826e92307043a7156533240af11c697ef76ac2018a6c7df986dbc3e2"


def prepare(experiment: Path, workspace: Path) -> None:
    experiment, workspace = experiment.expanduser().resolve(), workspace.expanduser().resolve()
    if workspace.exists() and any(workspace.iterdir()):
        raise ValueError(f"Workspace already initialized: {workspace}")
    settings = read_toml(experiment)
    providers_file = config_path(experiment.parent, settings.get("providers_file", "providers.toml")).resolve()
    info_file = config_path(experiment.parent, settings.get("model_info_file", "model_info.toml"))
    model_info_text = info_file.read_text(encoding="utf-8-sig")
    model_info = tomllib.loads(model_info_text)
    profiles = parse_model_profiles(model_info)
    target, meta = (
        select_model(providers_file, model_info, settings[role]["provider"], settings[role]["model"])
        for role in ("target", "meta")
    )
    target_profile = profiles[target.clock_model]
    meta_profile = profiles[meta.clock_model]

    dataset = DATASET / "build"
    members = discover_task_names(dataset)
    identity = local_dataset_identity(dataset, members)
    if len(members) != 68 or identity.digest != BUILD_DIGEST:
        raise ValueError("The development dataset differs from the frozen 68-task split")
    selected = {"deepswe": {"tasks": [{"path": str(dataset / member)} for member in members]}}
    images = baseline.required_images(selected)
    missing = baseline.check_images(images)["missing"]
    if missing:
        raise ValueError(f"Missing {len(missing)} task or verifier images: {missing[:4]}")
    mounts = baseline.benchmark_mounts(baseline.TEMPLATE_ASSETS)
    bridge = baseline.TEMPLATE_ASSETS / "net-bridge"
    if not os.access(bridge, os.X_OK):
        raise ValueError(f"The installed inference bridge is unavailable: {bridge}")
    cfg = yaml.safe_load((HERE / "evolve.yaml").read_text())
    kwargs = cfg["evaluator"]["agent_kwargs"]
    if subprocess.check_output([baseline.CODEX / "bin/codex", "--version"], text=True).strip() != (
        f"codex-cli {kwargs['version']}"
    ):
        raise ValueError("The mounted Codex binary does not match the recipe version")
    cfg["evaluator"]["dataset"] = str(dataset)
    cfg["evaluator"]["model"] = f"openai/{target.clock_model}"
    kwargs["reasoning_effort"] = target_profile.reasoning_effort
    cfg["evaluator"]["agent_env"]["MODEL_CONTEXT_WINDOW"] = target_profile.context_window
    mutate = cfg["operators"]["mutate"]["config"]
    mutate["model"] = f"openai/{meta.api_model}"
    mutate["agent_kwargs"]["reasoning_effort"] = meta_profile.reasoning_effort
    missing = baseline.check_images([mutate["image"]])["missing"]
    if missing:
        raise ValueError(f"The meta-agent image is missing: {missing[0]}")
    version = subprocess.run(
        [
            "docker",
            "run",
            "--pull=never",
            "--rm",
            "--network",
            "none",
            "--entrypoint",
            "codex",
            mutate["image"],
            "--version",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    ).stdout.strip()
    if version != f"codex-cli {mutate['agent_kwargs']['version']}":
        raise ValueError("The debugger and mutator image does not contain the specified Codex version")
    network = baseline.read_plan()["network"]
    relay = network["proxy_relay"]
    pin = {
        "providers_file": str(providers_file),
        "target": target.receipt(),
        "meta": meta.receipt(),
        "target_max_transport_attempts": target.max_transport_attempts,
        "meta_max_transport_attempts": meta.max_transport_attempts,
        "clock_proxy": f"http://{relay['upstream_host']}:{relay['upstream_port']}",
        "meta_proxy": network["proxy_url"],
    }

    with tempfile.TemporaryDirectory(prefix="deepswe-ahe-recipe-") as temporary:
        recipe = Path(temporary)
        evaluator = recipe / "evaluator"
        evaluator.mkdir()
        (recipe / "evolve.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        (evaluator / "benchmark-mounts.json").write_text(json.dumps(mounts, indent=2) + "\n", encoding="utf-8")
        (evaluator / "clock-selection.json").write_text(json.dumps(pin, indent=2) + "\n", encoding="utf-8")
        (evaluator / "model-info.toml").write_text(model_info_text, encoding="utf-8")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "evolve",
                "init",
                str(workspace),
                "--recipe-path",
                str(recipe),
                "--seed",
                str(HERE / "seed"),
            ],
            env={**os.environ, "OPENAI_BASE_URL": CLOCK_AGENT_URL},
            check=True,
        )
    print(
        f"{workspace.name}: {len(members)} development tasks, {len(images)} task/score images, "
        f"target {target.model}/{target_profile.reasoning_effort} at {target_profile.tokens_per_second:g} tok/s, "
        f"meta {meta.model}/{meta_profile.reasoning_effort}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.experiment, args.workspace)


if __name__ == "__main__":
    main()
