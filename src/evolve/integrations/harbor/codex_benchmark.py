"""Shared Codex baseline and evolvable target for clocked benchmark trials."""

from __future__ import annotations

import asyncio
import shlex
import tomllib
import uuid
from pathlib import Path
from typing import Any

from harbor.environments.base import BaseEnvironment
from harbor.utils.templating import render_prompt_template

from evolve.integrations.harbor.codex_candidate import ResponsesCodexAgent

from ._clock_gateway import CODEX_STREAM_IDLE_TIMEOUT_MS
from ._codex_options import CodexCompactionOptions

BRIDGE_START = """set -eu
if [ -f /tmp/rsi-inference-bridge.pid ]; then
  kill "$(cat /tmp/rsi-inference-bridge.pid)" 2>/dev/null || true
fi
/opt/rsi-trial/net-bridge serve 18457 /opt/rsi-inference/relay.sock \
  </dev/null >/tmp/rsi-inference-bridge.log 2>&1 &
echo "$!" >/tmp/rsi-inference-bridge.pid
if /opt/rsi-trial/net-bridge check 18457 /opt/rsi-inference/relay.sock 10; then
  exit 0
fi
cat /tmp/rsi-inference-bridge.log 2>/dev/null >&2 || true
exit 1
"""

APT_MIRROR_SETUP = """set -eu
. /etc/os-release
case "${ID:-}" in
  ubuntu)
    suite="${VERSION_CODENAME:?missing Ubuntu codename}"
    mkdir -p /etc/apt/rsi-backup
    [ ! -f /etc/apt/sources.list ] || cp -a /etc/apt/sources.list /etc/apt/rsi-backup/sources.list
    for file in /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do
      [ ! -e "$file" ] || cp -a "$file" /etc/apt/rsi-backup/
    done
    rm -f /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources
    cat > /etc/apt/sources.list <<EOF
deb http://mirrors.aliyun.com/ubuntu $suite main restricted universe multiverse
deb http://mirrors.aliyun.com/ubuntu $suite-updates main restricted universe multiverse
deb http://mirrors.aliyun.com/ubuntu $suite-backports main restricted universe multiverse
deb http://mirrors.aliyun.com/ubuntu $suite-security main restricted universe multiverse
EOF
    ;;
  debian)
    suite="${VERSION_CODENAME:?missing Debian codename}"
    components="main contrib non-free"
    [ "${VERSION_ID%%.*}" -lt 12 ] 2>/dev/null || components="$components non-free-firmware"
    mkdir -p /etc/apt/rsi-backup
    [ ! -f /etc/apt/sources.list ] || cp -a /etc/apt/sources.list /etc/apt/rsi-backup/sources.list
    for file in /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do
      [ ! -e "$file" ] || cp -a "$file" /etc/apt/rsi-backup/
    done
    rm -f /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources
    cat > /etc/apt/sources.list <<EOF
deb http://mirrors.aliyun.com/debian $suite $components
deb http://mirrors.aliyun.com/debian $suite-updates $components
deb http://mirrors.aliyun.com/debian-security $suite-security $components
EOF
    ;;
  *)
    echo "APT mirror skipped for unsupported distribution: ${ID:-unknown}" >&2
    ;;
esac
cat > /etc/apt/apt.conf.d/99-rsi-mirror <<'EOF'
Acquire::Retries "3";
Acquire::http::Timeout "20";
Acquire::https::Timeout "20";
EOF
"""

DEEP_FINALIZE = """set -eu
cd /app
git -c safe.directory=/app add -A
if git -c safe.directory=/app diff --cached --quiet; then
  echo agent-head
else
  git -c safe.directory=/app \
    -c user.name=benchmark \
    -c user.email=benchmark@localhost \
    -c commit.gpgsign=false \
    -c core.hooksPath=/dev/null \
    commit -qm 'Submit working tree'
  echo adapter-finalized
fi
git -c safe.directory=/app rev-parse HEAD
"""


class CodexTarget(ResponsesCodexAgent):
    def build_cli_flags(self) -> str:
        values = []
        if self._get_env("RSIHUB_AGENT_CLOCK") == "model-rate-v1":
            values.append(f"-c model_providers.evolve_http.stream_idle_timeout_ms={CODEX_STREAM_IDLE_TIMEOUT_MS}")
            values.append("-c model_providers.evolve_http.request_max_retries=0")
            values.append("-c model_providers.evolve_http.stream_max_retries=0")
        if context_window := self._get_env("MODEL_CONTEXT_WINDOW"):
            values.append(f"-c model_context_window={context_window}")
        if model_catalog := self._get_env("MODEL_CATALOG_JSON"):
            values.append(f"-c model_catalog_json={model_catalog}")
        return " ".join([super().build_cli_flags(), *values]).strip()

    async def setup(self, environment: BaseEnvironment) -> None:
        mirror = await environment.exec(command=APT_MIRROR_SETUP, timeout_sec=30, user="root")
        if mirror.return_code:
            detail = ((mirror.stderr or "") + (mirror.stdout or "")).strip()[-800:]
            raise RuntimeError(f"APT mirror setup failed: {detail or 'no diagnostics'}")
        result = await environment.exec(command=BRIDGE_START, timeout_sec=20, user="root")
        if result.return_code:
            detail = ((result.stderr or "") + (result.stdout or "")).strip()[-800:]
            raise RuntimeError(f"inference relay unavailable: {detail or 'no diagnostics'}")
        await super().setup(environment)

    async def exec_as_agent(self, environment, command, env=None, cwd=None, timeout_sec=None):
        if "codex exec " not in command or "--skip-git-repo-check " not in command:
            return await super().exec_as_agent(environment, command=command, env=env, cwd=cwd, timeout_sec=timeout_sec)
        # Stopping docker compose exec alone can leave in-container tool processes alive.
        marker = f"RSI_CLOCK_EXEC_GROUP={uuid.uuid4().hex}"
        try:
            return await super().exec_as_agent(
                environment, command=f"export {marker}; {command}", env=env, cwd=cwd, timeout_sec=timeout_sec
            )
        except asyncio.CancelledError:
            cleanup = (
                "for f in /proc/[0-9]*/environ; do "
                f"if tr '\\000' '\\n' 2>/dev/null < \"$f\" | grep -Fxq {marker}; then "
                'p=${f#/proc/}; kill -KILL "${p%/environ}" 2>/dev/null || :; fi; done'
            )
            await environment.exec(command=cleanup, timeout_sec=10, user="root")
            raise

    async def finish_clocked_submission(self, environment):
        if self._get_env("RSI_SUITE") == "deep":
            result = await environment.exec(command=DEEP_FINALIZE, timeout_sec=45)
            (self.logs_dir / "submission.txt").write_text((result.stdout or "").strip() + "\n")
            if result.return_code:
                raise RuntimeError("DeepSWE submission finalization failed")

    async def install(self, environment: BaseEnvironment) -> None:
        await super().install(environment)
        await self.exec_as_agent(environment, command="set -eu; codex-code-mode-host --help > /dev/null")


class EvolvableCodexTarget(CodexTarget):
    """Load candidate behavior while the inherited adapter owns trial mechanics."""

    options_model = CodexCompactionOptions
    _skills_path = "/tmp/evolve-target-skills"
    _plugin_path = "/tmp/evolve-target-marketplace"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._target_root = Path(kwargs["extra_env"]["EVOLVE_CANDIDATE_SOURCE"]).resolve()
        self._has_skills = (self._target_root / "skills").is_dir()
        self._has_plugin = (self._target_root / ".agents/plugins/marketplace.json").is_file()
        self._candidate_error: Exception | None = None
        try:
            settings = self._behavior_options()
            super().__init__(*args, **(kwargs | settings))
        except (OSError, TypeError, ValueError) as exc:
            self._candidate_error = exc
            super().__init__(*args, **kwargs)

    def _behavior_options(self) -> dict[str, Any]:
        with (self._target_root / "codex.toml").open("rb") as file:
            settings = tomllib.load(file)
        if set(settings) - {"compaction", "codex"}:
            raise ValueError("unsupported candidate configuration section")
        codex = settings.get("codex", {})
        compact = settings.get("compaction", {})
        if not isinstance(codex, dict) or set(codex) - {"reasoning_summary"}:
            raise ValueError("unsupported candidate Codex setting")
        if not isinstance(compact, dict) or set(compact) - {
            "auto_compact_token_limit",
            "auto_compact_token_limit_scope",
            "tool_output_token_limit",
        }:
            raise ValueError("unsupported candidate compaction setting")
        prompt = self._target_root / "prompt.md"
        task_marker = "RSIHUB_TASK_INSTRUCTION_CHECK"
        if task_marker not in render_prompt_template(prompt, task_marker):
            raise ValueError("candidate prompt must include the task instruction")
        if self._has_plugin != (self._target_root / "plugins").is_dir():
            raise ValueError("candidate plugin requires both its marketplace and plugins directory")
        options = {**codex, **compact, "prompt_template_path": str(prompt)}
        if self._has_skills:
            options["skills_dir"] = self._skills_path
        if self._has_plugin:
            options["dangerously_bypass_hook_trust"] = True
        return options

    def build_cli_flags(self) -> str:
        return f"{super().build_cli_flags()} --disable multi_agent --disable multi_agent_v2"

    async def setup(self, environment: BaseEnvironment) -> None:
        if self._candidate_error is not None:
            raise RuntimeError("EVOLVE_CANDIDATE_INVALID: codex_target_config") from self._candidate_error
        await super().setup(environment)
        uploads = {}
        if self._has_skills:
            uploads["skills"] = self._skills_path
        if self._has_plugin:
            uploads.update(
                {
                    ".agents": f"{self._plugin_path}/.agents",
                    "plugins": f"{self._plugin_path}/plugins",
                }
            )
        if uploads:
            result = await self.exec_as_agent(environment, command="mkdir -p " + shlex.join(uploads.values()))
            if result.return_code:
                raise RuntimeError("Codex candidate asset directories could not be created")
            for source, destination in uploads.items():
                await environment.upload_dir(source_dir=self._target_root / source, target_dir=destination)

    def _build_register_skills_command(self) -> str | None:
        commands = [super()._build_register_skills_command()]
        if self._has_plugin:
            marketplace = shlex.quote(self._plugin_path)
            commands += [
                f"codex plugin marketplace add {marketplace} >/dev/null",
                "codex plugin add evolve-target@evolve-target >/dev/null",
            ]
        return " && ".join(command for command in commands if command) or None
