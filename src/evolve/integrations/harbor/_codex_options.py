"""Harbor CLI option bindings for the Codex seeds' opt-in context limits."""

from typing import Annotated, Literal

from harbor.agents.installed.codex import CodexOptions
from harbor.agents.options import Cli


class CodexCompactionOptions(CodexOptions):
    auto_compact_token_limit: Annotated[
        int | None,
        Cli("-c", format="-c model_auto_compact_token_limit={value}"),
    ] = None
    auto_compact_token_limit_scope: Annotated[
        Literal["total", "body_after_prefix"] | None,
        Cli("-c", format="-c model_auto_compact_token_limit_scope={value}"),
    ] = None
    tool_output_token_limit: Annotated[int | None, Cli("-c", format="-c tool_output_token_limit={value}")] = None
