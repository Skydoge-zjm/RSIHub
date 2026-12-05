# DeepSWE 1.1 Codex AHE on xd610

The driver uses the frozen v2 development dataset. The seed passes the task
instruction directly to the baseline Codex adapter. Candidate files can add
task guidance, skills, a local plugin, or context limits. Harbor owns the
model, CLI, inference clock, submission commit, and verifier.

Initialize from the checkout on xd610 with the private provider registry and
the shared model profiles in the campaign's `configs/` directory.

```bash
cd ~/agent_rsi/RSIHub-harbor027
campaign=~/agent_rsi/harness-tax-rsihub
.venv/bin/python -m scripts.examples.deepswe_codex_ahe.prepare \
  --experiment "$campaign/configs/deepswe-codex-ahe.toml" \
  --workspace "$campaign/workspaces/deepswe11-terra-codex-ahe"
```

The template `experiment.example.toml` selects Terra as the Target and Sol as
the Debugger and Mutator. Preparation freezes both model mappings, the timing
profile, and the development dataset identity. Each invocation reads credentials
from `providers.toml`.

Use the workspace console for preflight and a one-task full-loop smoke.

```bash
export PATH="$HOME/agent_rsi/RSIHub-harbor027/.venv/bin:$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="$HOME/agent_rsi/harness-tax-rsihub/runtime/uv-cache"
export UV_OFFLINE=1
cd ~/agent_rsi/harness-tax-rsihub/workspaces/deepswe11-terra-codex-ahe
./evolve preflight .
./evolve smoke . --task python-statemachine-state-data-scoping
```

The score uses verified binary rewards. Harbor retries eligible infrastructure
exceptions once. A genuine agent-budget timeout scores zero. A residual
verifier timeout or invalid score leaves a trial ungraded. A 68-task
generation needs at least 64 scoreable trials for selection.
