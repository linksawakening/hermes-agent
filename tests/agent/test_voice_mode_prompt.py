"""Tests for voice-mode prompt guidance injection.

When ``voice_tts`` is active on the agent, the system prompt should:
  * include ``VOICE_MODE_GUIDANCE`` in the volatile tier
  * suppress platform hints from the stable tier (they encourage markdown
    constructs that TTS reads literally)
"""

from unittest.mock import patch

from agent.prompt_builder import VOICE_MODE_GUIDANCE
from agent.system_prompt import build_system_prompt_parts


def _make_agent(**overrides):
    from types import SimpleNamespace

    base = dict(
        load_soul_identity=False,
        skip_context_files=True,
        valid_tool_names=[],
        _task_completion_guidance=False,
        _tool_use_enforcement=False,
        _environment_probe=False,
        _kanban_worker_guidance="",
        _memory_store=None,
        _memory_manager=None,
        model="",
        provider="",
        platform="telegram",
        pass_session_id=False,
        session_id="",
        voice_tts=False,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _prompt_parts(agent):
    with (
        patch("run_agent.load_soul_md", return_value=""),
        patch("run_agent.build_nous_subscription_prompt", return_value=""),
        patch("run_agent.build_environment_hints", return_value=""),
        patch("run_agent.build_context_files_prompt", return_value=""),
    ):
        return build_system_prompt_parts(agent)


class TestVoiceModeGuidance:
    def test_guidance_in_volatile_when_voice_tts(self):
        """VOICE_MODE_GUIDANCE appears in volatile tier when voice_tts=True."""
        agent = _make_agent(voice_tts=True, platform="telegram")
        parts = _prompt_parts(agent)
        assert VOICE_MODE_GUIDANCE in parts["volatile"]

    def test_guidance_absent_when_voice_off(self):
        """VOICE_MODE_GUIDANCE absent when voice_tts=False (default)."""
        agent = _make_agent(voice_tts=False, platform="telegram")
        parts = _prompt_parts(agent)
        assert VOICE_MODE_GUIDANCE not in parts["volatile"]

    def test_guidance_absent_by_default(self):
        """voice_tts defaults to False — no guidance without explicit opt-in."""
        agent = _make_agent(platform="telegram")
        parts = _prompt_parts(agent)
        assert VOICE_MODE_GUIDANCE not in parts["volatile"]


class TestPlatformHintSuppression:
    def test_platform_hint_suppressed_when_voice_tts(self):
        """Platform hints are suppressed when voice_tts is active."""
        agent = _make_agent(voice_tts=True, platform="telegram")
        parts = _prompt_parts(agent)
        # Telegram hint mentions "Telegram" — should not appear in stable
        assert "Telegram" not in parts["stable"]

    def test_platform_hint_present_when_voice_off(self):
        """Platform hints are present when voice_tts is inactive."""
        agent = _make_agent(voice_tts=False, platform="telegram")
        parts = _prompt_parts(agent)
        assert "Telegram" in parts["stable"]
