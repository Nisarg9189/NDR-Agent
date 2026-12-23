"""Turn off what Deep Agents adds by itself and a customer chat must not have.

Above all its summarizing: that makes its own model call, which skips the phone masking. Without it
a history is never compacted, which a short delivery chat does not need.

Deep Agents finds a profile by the model's provider name and says nothing when none matches, so
`ToolFilterMiddleware` stays as the second guard, and a test checks the profile took effect.
"""

from __future__ import annotations

from deepagents import GeneralPurposeSubagentProfile, HarnessProfile, register_harness_profile

GEMINI = "google_genai"
_BUILT_IN_TOOLS = frozenset(
    "ls read_file write_file edit_file delete glob grep execute write_todos task".split()
)


def register_profile(provider: str = GEMINI) -> None:
    """Call before `create_deep_agent`. It holds for every agent on `provider` in this process."""
    register_harness_profile(
        provider,
        HarnessProfile(
            excluded_tools=_BUILT_IN_TOOLS,
            excluded_middleware=frozenset({"SummarizationMiddleware"}),
            general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
        ),
    )
