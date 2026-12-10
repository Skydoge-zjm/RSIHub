#!/usr/bin/env python3
"""Prepare and run the two full Codex baselines sequentially at concurrency 8."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml
from harbor.models.job.config import JobConfig

from evolve.integrations.harbor._model_clock import (
    MODE,
    MODEL_INFO_TEXT,
    RATE_SNAPSHOT_ENV,
    ModelProfile,
    parse_model_profiles,
)
from evolve.integrations.harbor._model_selection import (
    CLOCK_AGENT_URL,
    ModelSelection,
    config_path,
    legacy_model,
    read_toml,
    required_text,
    select_model,
)

TASK_ROOT = Path.home() / "agent_rsi/harness-tax-rsihub"
TEMPLATE_ASSETS = TASK_ROOT / "runtime/codex-luna-full-baseline-20261203/assets"
SOURCE_DIR = Path(__file__).resolve().parent
CODEX = (
    Path.home()
    / ".nvm/versions/node/v26.13.1/lib/node_modules/@openai/codex/node_modules/@openai/codex-linux-x64/vendor/x86_64-unknown-linux-musl"
)
BASE_URL = CLOCK_AGENT_URL
SUITES = {
    "tb21": ("terminal-bench-2.1", "tb"),
    # The split-specific directory contains exactly the frozen 68-task D_build set.
    "deepswe11": ("deepswe-1.1-split-v2/build", "deep"),
}


def read_plan() -> dict:
    return yaml.safe_load((TASK_ROOT / "configs/experiment.yaml").read_text(encoding="utf-8"))


def task_dirs(dataset: str) -> list[Path]:
    return sorted(path.parent for path in (TASK_ROOT / "datasets" / dataset).glob("*/task.toml"))


def mount(source: Path, target: str, read_only: bool = True) -> dict:
    if not source.exists():
        raise FileNotFoundError(source)
    value = {"type": "bind", "source": str(source), "target": target}
    if read_only:
        value["read_only"] = True
    return value


def benchmark_mounts(assets: Path) -> list[dict]:
    return [
        mount(assets, "/opt/rsi-trial"),
        mount(CODEX, "/opt/rsi-codex-vendor"),
        mount(CODEX / "bin/codex", "/usr/local/bin/codex"),
        mount(CODEX / "bin/codex-code-mode-host", "/usr/local/bin/codex-code-mode-host"),
        mount(CODEX / "codex-path/rg", "/usr/local/bin/rg"),
    ]


def make_config(
    key: str,
    run_root: Path,
    assets: Path,
    package_proxy: str,
    model: str,
    effort: str,
    context_window: int,
) -> dict:
    dataset, suite_marker = SUITES[key]
    tasks = task_dirs(dataset)
    mounts = benchmark_mounts(assets)
    agent_env = {
        "OPENAI_API_KEY": "trial-local",
        "OPENAI_BASE_URL": BASE_URL,
        "OPENAI_API_BASE": BASE_URL,
        "RSI_SUITE": suite_marker,
        "CODEX_MANAGED_PACKAGE_ROOT": "/opt/rsi-codex-vendor",
        "MODEL_CONTEXT_WINDOW": str(context_window),
        "MODEL_CATALOG_JSON": "/opt/rsi-trial/cc-switch-model-catalog.json",
        "NO_PROXY": "localhost,127.0.0.1",
        "no_proxy": "localhost,127.0.0.1",
    }
    verifier = {}
    if suite_marker == "tb":
        agent_env.update(
            {
                "HTTP_PROXY": package_proxy,
                "HTTPS_PROXY": package_proxy,
                "http_proxy": package_proxy,
                "https_proxy": package_proxy,
            }
        )
        mounts.extend(
            [
                mount(Path("/home/zjm/.local/bin/uv"), "/opt/rsi-uv"),
                mount(TASK_ROOT / "runtime/uv-python", "/opt/rsi-verifier-python"),
            ]
        )
        verifier["env"] = {
            "UV_PYTHON_INSTALL_DIR": "/opt/rsi-verifier-python",
            "UV_HTTP_TIMEOUT": "45",
            "HTTP_PROXY": package_proxy,
            "HTTPS_PROXY": package_proxy,
            "http_proxy": package_proxy,
            "https_proxy": package_proxy,
            "NO_PROXY": "localhost,127.0.0.1",
            "no_proxy": "localhost,127.0.0.1",
        }
    config = {
        "job_name": f"{key}-codex-{model}-{MODE}-h0",
        "jobs_dir": str(run_root / "jobs"),
        "n_attempts": 1,
        "n_concurrent_trials": 8,
        "quiet": True,
        "retry": {"max_retries": 0},
        "environment": {"type": "docker", "delete": True, "mounts": mounts},
        "verifier": verifier,
        "agents": [
            {
                "import_path": "target:CodexTarget",
                "model_name": f"openai/{model}",
                "env": agent_env,
                "kwargs": {"version": "0.173.0", "reasoning_effort": effort, "web_search": "disabled"},
            }
        ],
        "tasks": [{"path": str(path)} for path in tasks],
    }
    JobConfig.model_validate(config)
    return config


def required_images(configs: dict[str, dict]) -> list[str]:
    required = set()
    for config in configs.values():
        for task in config["tasks"]:
            data = tomllib.loads((Path(task["path"]) / "task.toml").read_text(encoding="utf-8"))
            for table in (data.get("environment"), (data.get("verifier") or {}).get("environment")):
                if isinstance(table, dict) and table.get("docker_image"):
                    required.add(str(table["docker_image"]))
    return sorted(required)


def check_images(images: list[str]) -> dict:
    available = set(
        subprocess.check_output(
            ["docker", "image", "ls", "--format", "{{.Repository}}:{{.Tag}}"],
            text=True,
        ).splitlines()
    )
    missing = sorted(set(images) - available)
    return {"required": len(images), "available": len(images) - len(missing), "missing": missing}


def check_bridge_binary(images: list[str], assets: Path) -> dict:
    bridge = assets / "net-bridge"
    if not bridge.is_file() or not os.access(bridge, os.X_OK):
        raise SystemExit(f"static inference bridge is missing or not executable: {bridge}")
    probe = r"""
/opt/rsi-trial/net-bridge >/dev/null 2>&1
status=$?
test "$status" -eq 2
""".strip()

    def probe_image(image: str) -> tuple[str, str | None]:
        try:
            result = subprocess.run(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--network",
                    "none",
                    "--entrypoint",
                    "/bin/sh",
                    "--volume",
                    f"{assets}:/opt/rsi-trial:ro",
                    image,
                    "-c",
                    probe,
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
        except subprocess.TimeoutExpired:
            return image, "timeout"
        if result.returncode == 0:
            return image, None
        return image, ((result.stderr or "") + (result.stdout or "")).strip()[-300:] or f"exit={result.returncode}"

    failures = []
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(probe_image, image) for image in images]
        for future in as_completed(futures):
            image, error = future.result()
            if error:
                failures.append({"image": image, "error": error})
    failures.sort(key=lambda item: item["image"])
    return {"tested": len(images), "passed": len(images) - len(failures), "failed": failures}


def write_configs(
    run_root: Path, assets: Path, selection: ModelSelection, plan: dict, profiles: dict[str, ModelProfile]
) -> None:
    model = selection.clock_model
    profile = profiles.get(model)
    if profile is None:
        raise ValueError(f"Add profile {model!r} to model_info.toml.")
    effort = profile.reasoning_effort
    selected = selection.receipt() if selection.provider is not None else None
    package_proxy = plan["network"]["proxy_url"]
    run_root.mkdir(parents=True, exist_ok=True)
    manifest_path = run_root / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if (previous.get("agent_clock"), previous.get("model")) != (MODE, model):
            raise SystemExit("Use a new run directory for a different model or timing protocol.")
        if previous.get("model_selection") != selected:
            raise SystemExit("The provider or API model differs from the recorded run. Use a new run directory.")
        if previous.get("max_transport_attempts", 4) != selection.max_transport_attempts:
            raise SystemExit(
                "The provider's transport retry setting differs from the recorded run. Use a new run directory."
            )
        if (
            previous.get("reasoning_effort"),
            previous.get("tokens_per_second"),
            previous.get("model_max_output_tokens"),
            previous.get("model_context_window"),
        ) != (effort, profile.tokens_per_second, profile.max_output_tokens, profile.context_window):
            raise SystemExit("The model's clock profile differs from the recorded run. Use a new run directory.")
    configs = {}
    for key in SUITES:
        config = make_config(key, run_root, assets, package_proxy, model, effort, profile.context_window)
        (run_root / f"{key}.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        configs[key] = config
    images = required_images(configs)
    image_report = check_images(images)
    if image_report["missing"]:
        raise SystemExit("required task images are missing: " + ", ".join(image_report["missing"]))
    bridge_report = check_bridge_binary(images, assets)
    if bridge_report["failed"]:
        raise SystemExit("static bridge failed image preflight: " + json.dumps(bridge_report["failed"][:5]))
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "agent_clock": MODE,
        "reference_rates": {
            f"{name}/{item.reasoning_effort}": item.tokens_per_second for name, item in profiles.items()
        },
        "tokens_per_second": profile.tokens_per_second,
        "model": model,
        "model_context_window": profile.context_window,
        "model_max_output_tokens": profile.max_output_tokens,
        "max_transport_attempts": selection.max_transport_attempts,
        "reasoning_effort": effort,
        "target": "Codex CLI 0.173.0",
        "repetitions_per_task": 1,
        "concurrency_per_job": 8,
        "execution_order": ["tb21", "deepswe11"],
        "task_counts": {key: len(config["tasks"]) for key, config in configs.items()},
        "total_trials": sum(len(config["tasks"]) for config in configs.values()),
        "excluded_tasks": [],
        "images": image_report,
        "bridge": bridge_report,
    }
    if selected is not None:
        manifest["model_selection"] = selected
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def ensure_package_relay(plan: dict) -> None:
    relay = plan["network"]["proxy_relay"]
    subprocess.run(
        [
            sys.executable,
            str(TASK_ROOT / "scripts/proxy_relay.py"),
            "ensure",
            "--bind",
            str(relay["bind"]),
            "--port",
            str(relay["port"]),
            "--upstream-host",
            str(relay["upstream_host"]),
            "--upstream-port",
            str(relay["upstream_port"]),
        ],
        cwd=TASK_ROOT,
        check=True,
    )


async def run_one(key: str, run_root: Path, plan: dict, selection: ModelSelection, model_info_text: str) -> int:
    rel = plan["network"]["proxy_relay"]
    proxy = f"http://{rel['upstream_host']}:{rel['upstream_port']}"
    env = {
        **os.environ,
        "PYTHONPATH": str(SOURCE_DIR),
        "RSIHUB_AGENT_CLOCK": MODE,
        RATE_SNAPSHOT_ENV: model_info_text,
        "RSIHUB_CLOCK_UPSTREAM": selection.base_url,
        "RSIHUB_CLOCK_CREDENTIAL": selection.api_key,
        "RSIHUB_CLOCK_API_MODEL": selection.api_model,
        "RSIHUB_CLOCK_MAX_TRANSPORT_ATTEMPTS": str(selection.max_transport_attempts),
        "RSIHUB_CLOCK_PROXY": proxy,
        "RSIHUB_CLOCK_JOURNAL": str(run_root / f"{key}.model.jsonl"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "HARBOR_RESOURCE_CPU_SLOTS": "24",
        "HARBOR_RESOURCE_MEMORY_MB": "28672",
        "HARBOR_RESOURCE_POLICY": "calibrated-largest-fitting",
        "HARBOR_RESOURCE_MAX_ACTIVE": "8",
        "HARBOR_RESOURCE_CPU_FRACTION": "0.5",
        "HARBOR_RESOURCE_MEMORY_FRACTION": "0.25",
        "HARBOR_RESOURCE_MEMORY_FLOOR_MB": "1024",
        "HARBOR_RESOURCE_MEMORY_CAP_MB": "6144",
        "HARBOR_RESOURCE_MIN_AVAILABLE_MEMORY_MB": "3072",
        "RSIHUB_RESOURCE_LOG": str(run_root / f"{key}.resources.log"),
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
    }
    config = json.loads((run_root / f"{key}.json").read_text())
    job_dir = run_root / "jobs" / config["job_name"]
    with (run_root / f"{key}.log").open("ab") as log:
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "evolve.integrations.harbor._resource_scheduler",
            "run",
            "--config",
            str(run_root / f"{key}.json"),
            "--yes",
            stdout=log,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
            cwd=SOURCE_DIR,
        )
        selected_model = f"{selection.provider}/{selection.model}" if selection.provider else selection.model
        print(f"[{key}] started pid={process.pid} concurrency=8 clock={MODE} model={selected_model}", flush=True)
        waiting = asyncio.create_task(process.wait())
        try:
            while not waiting.done():
                await asyncio.wait((waiting,), timeout=15)
                for receipt in sorted(job_dir.glob("*/agent-clock.json")):
                    data = json.loads(receipt.read_text())
                    if data["stop_reason"] == "running":
                        print(
                            f"[{receipt.parent.name}] budget remaining {data['remaining_s']:.1f}s "
                            f"wall {data['wall_elapsed_s']:.1f}s output {data['output_tokens']}",
                            flush=True,
                        )
            return waiting.result()
        finally:
            if process.returncode is None:
                process.terminate()
                await process.wait()


async def run(run_root: Path, suites: list[str], plan: dict, selection: ModelSelection, model_info_text: str) -> int:
    ensure_package_relay(plan)
    codes = []
    for key in suites:
        started = time.time()
        code = await run_one(key, run_root, plan, selection, model_info_text)
        print(f"[{key}] finished exit={code} elapsed={time.time() - started:.1f}s", flush=True)
        codes.append(code)
    return 0 if all(code == 0 for code in codes) else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, help="TOML selecting a provider and model")
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--suite", choices=["all", *SUITES])
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--model", help="Override the selected model or use a clock model with the legacy endpoint")
    args = parser.parse_args()
    try:
        plan = read_plan()
        experiment_path = args.experiment.expanduser().resolve() if args.experiment else None
        experiment = read_toml(experiment_path) if experiment_path else {}
        fields = {"provider", "model", "providers_file", "model_info_file", "suite", "run_root"}
        if set(experiment) - fields:
            parser.error(f"experiment fields are {', '.join(sorted(fields))}")
        if experiment_path is None:
            model_info_text = MODEL_INFO_TEXT
            env_file = required_text(plan.get("api_env_file"), "api_env_file in configs/experiment.yaml")
            selection = legacy_model(Path(env_file).expanduser(), args.model or "deepseek-flash")
        else:
            config_dir = experiment_path.parent
            model_info_file = config_path(
                config_dir, required_text(experiment.get("model_info_file", "model_info.toml"), "model_info_file")
            )
            model_info_text = model_info_file.read_text(encoding="utf-8-sig")
            providers_file = config_path(
                config_dir, required_text(experiment.get("providers_file", "providers.toml"), "providers_file")
            )
            provider = required_text(experiment.get("provider"), "provider")
            model = args.model or required_text(experiment.get("model"), "model")
            selection = select_model(providers_file, tomllib.loads(model_info_text), provider, model)
        run_root = args.run_root
        if run_root is None and experiment_path is not None:
            if "run_root" in experiment:
                run_root = config_path(experiment_path.parent, required_text(experiment["run_root"], "run_root"))
            else:
                run_root = TASK_ROOT / "runtime" / f"codex-{MODE}-h0" / provider / model
        if run_root is None:
            parser.error("--run-root is required without an experiment file")
        run_root = run_root.expanduser().resolve()
        suite = args.suite or experiment.get("suite", "all")
        if suite not in ("all", *SUITES):
            parser.error("suite must be all, tb21 or deepswe11")
        assets = (args.assets or TEMPLATE_ASSETS).expanduser().resolve()
        profiles = parse_model_profiles(tomllib.loads(model_info_text))
        write_configs(run_root, assets, selection, plan, profiles)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(json.loads((run_root / "manifest.json").read_text()), indent=2))
    if args.check:
        return 0
    suites = list(SUITES) if suite == "all" else [suite]
    return asyncio.run(run(run_root, suites, plan, selection, model_info_text))


if __name__ == "__main__":
    raise SystemExit(main())
