"""Tests for double-buffered context window compaction.

Reference: https://marklubin.me/posts/hopping-context-windows/

Tests cover the three phases of the algorithm (checkpoint, concurrent
append, swap), generation tracking, renewal policies, and integration
with the CompactResult type used by the existing compaction pipeline.
"""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch

import pytest

from letta.schemas.enums import MessageRole
from letta.schemas.letta_message_content import TextContent
from letta.schemas.llm_config import LLMConfig
from letta.schemas.message import Message
from letta.schemas.user import User
from letta.services.summarizer.double_buffer import (
    ActionKind,
    DoubleBufferConfig,
    DoubleBufferManager,
    RenewalPolicy,
    compact_via_double_buffer,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

CONTEXT_WINDOW = 1000  # tokens (easy math)


@pytest.fixture
def actor() -> User:
    return User(name="test-user")


@pytest.fixture
def llm_config() -> LLMConfig:
    return LLMConfig(
        model="openai/gpt-5-mini",
        model_endpoint_type="openai",
        context_window=CONTEXT_WINDOW,
    )


def _make_message(role: MessageRole = MessageRole.user, text: str = "hello") -> Message:
    return Message(
        role=role,
        content=[TextContent(text=text)],
        created_at=datetime.now(timezone.utc),
    )


def _make_messages(n: int, *, include_system: bool = True) -> list[Message]:
    """Build a message list with an optional system prompt at index 0."""
    msgs: list[Message] = []
    if include_system:
        msgs.append(_make_message(role=MessageRole.system, text="You are a helpful assistant."))
    for i in range(n):
        role = MessageRole.user if i % 2 == 0 else MessageRole.assistant
        msgs.append(_make_message(role=role, text=f"Message {i}"))
    return msgs


@pytest.fixture
def default_config() -> DoubleBufferConfig:
    return DoubleBufferConfig(
        checkpoint_threshold=0.70,
        swap_threshold=0.95,
        max_generations=3,
        renewal_policy=RenewalPolicy.recurse,
    )


@pytest.fixture
def manager(default_config: DoubleBufferConfig) -> DoubleBufferManager:
    return DoubleBufferManager(config=default_config, context_window=CONTEXT_WINDOW)


def _mock_summarize_fn(return_text: str = "This is the summary.") -> AsyncMock:
    """Create an async mock summarize function."""
    fn = AsyncMock(return_value=return_text)
    return fn


# ---------------------------------------------------------------------------
# DoubleBufferConfig validation
# ---------------------------------------------------------------------------


class TestDoubleBufferConfig:
    def test_valid_defaults(self):
        cfg = DoubleBufferConfig()
        assert cfg.checkpoint_threshold == 0.70
        assert cfg.swap_threshold == 0.95
        assert cfg.max_generations == 5
        assert cfg.renewal_policy == RenewalPolicy.recurse

    def test_invalid_threshold_order(self):
        with pytest.raises(ValueError, match="Thresholds must satisfy"):
            DoubleBufferConfig(checkpoint_threshold=0.95, swap_threshold=0.70)

    def test_invalid_max_generations(self):
        with pytest.raises(ValueError, match="max_generations must be >= 1"):
            DoubleBufferConfig(max_generations=0)

    def test_equal_thresholds_invalid(self):
        with pytest.raises(ValueError, match="Thresholds must satisfy"):
            DoubleBufferConfig(checkpoint_threshold=0.80, swap_threshold=0.80)


# ---------------------------------------------------------------------------
# Phase 1: Checkpoint
# ---------------------------------------------------------------------------


class TestCheckpointPhase:
    @pytest.mark.asyncio
    async def test_no_action_below_checkpoint_threshold(self, manager, actor, llm_config):
        """Below checkpoint threshold -> no action taken."""
        messages = _make_messages(5)
        summarize_fn = _mock_summarize_fn()

        # Patch count_tokens to return below checkpoint (700 for 0.70 * 1000)
        with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=500):
            action = await manager.evaluate(messages, actor, llm_config, summarize_fn)

        assert action.kind == ActionKind.none
        summarize_fn.assert_not_called()
        assert not manager.has_back_buffer

    @pytest.mark.asyncio
    async def test_checkpoint_triggers_at_threshold(self, manager, actor, llm_config):
        """At or above checkpoint threshold -> checkpoint action, back buffer created."""
        messages = _make_messages(10)
        summarize_fn = _mock_summarize_fn("Checkpoint summary")

        with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=750):
            action = await manager.evaluate(messages, actor, llm_config, summarize_fn)

        assert action.kind == ActionKind.checkpoint
        assert action.summary_text == "Checkpoint summary"
        assert action.generation == 1
        assert manager.has_back_buffer
        assert manager.back_buffer_generation == 1
        summarize_fn.assert_called_once()

    @pytest.mark.asyncio
    async def test_checkpoint_not_re_triggered_while_back_buffer_exists(self, manager, actor, llm_config):
        """Once a back buffer exists, further evaluates at checkpoint level don't re-checkpoint."""
        messages = _make_messages(10)
        summarize_fn = _mock_summarize_fn()

        with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=750):
            # First call: checkpoint
            action1 = await manager.evaluate(messages, actor, llm_config, summarize_fn)
            assert action1.kind == ActionKind.checkpoint

            # Second call: should be none (back buffer already exists, not at swap threshold)
            action2 = await manager.evaluate(messages, actor, llm_config, summarize_fn)
            assert action2.kind == ActionKind.none

        # summarize_fn called only once (during first checkpoint)
        assert summarize_fn.call_count == 1

    @pytest.mark.asyncio
    async def test_checkpoint_with_empty_messages_does_nothing(self, manager, actor, llm_config):
        """If there are no non-system messages, checkpoint is a no-op."""
        messages = [_make_message(role=MessageRole.system, text="system prompt")]
        summarize_fn = _mock_summarize_fn()

        with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=750):
            action = await manager.evaluate(messages, actor, llm_config, summarize_fn)

        assert action.kind == ActionKind.none
        summarize_fn.assert_not_called()


# ---------------------------------------------------------------------------
# Phase 2: Concurrent append
# ---------------------------------------------------------------------------


class TestConcurrentPhase:
    @pytest.mark.asyncio
    async def test_new_messages_appended_to_back_buffer(self, manager, actor, llm_config):
        """After checkpoint, new messages in active buffer are synced to back buffer."""
        messages = _make_messages(5)
        summarize_fn = _mock_summarize_fn()

        # Trigger checkpoint
        with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=750):
            await manager.evaluate(messages, actor, llm_config, summarize_fn)

        assert manager.has_back_buffer
        back_count_after_checkpoint = len(manager._back.messages)

        # Add new messages
        new_msg = _make_message(role=MessageRole.user, text="new message after checkpoint")
        messages.append(new_msg)

        # Evaluate again (still below swap threshold)
        with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=800):
            action = await manager.evaluate(messages, actor, llm_config, summarize_fn)

        assert action.kind == ActionKind.none
        # Back buffer should now have the new message
        assert len(manager._back.messages) > back_count_after_checkpoint
        back_ids = {m.id for m in manager._back.messages}
        assert new_msg.id in back_ids

    @pytest.mark.asyncio
    async def test_duplicate_messages_not_appended_twice(self, manager, actor, llm_config):
        """Messages already in back buffer are not duplicated."""
        messages = _make_messages(5)
        summarize_fn = _mock_summarize_fn()

        with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=750):
            await manager.evaluate(messages, actor, llm_config, summarize_fn)

        # Evaluate twice with same messages
        with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=800):
            await manager.evaluate(messages, actor, llm_config, summarize_fn)
            count_first = len(manager._back.messages)
            await manager.evaluate(messages, actor, llm_config, summarize_fn)
            count_second = len(manager._back.messages)

        assert count_first == count_second


# ---------------------------------------------------------------------------
# Phase 3: Swap
# ---------------------------------------------------------------------------


class TestSwapPhase:
    @pytest.mark.asyncio
    async def test_swap_triggers_at_swap_threshold(self, manager, actor, llm_config):
        """When active buffer hits swap threshold with a back buffer ready, swap occurs."""
        messages = _make_messages(10)
        summarize_fn = _mock_summarize_fn("Checkpoint summary")

        # Phase 1: checkpoint
        with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=750):
            action = await manager.evaluate(messages, actor, llm_config, summarize_fn)
            assert action.kind == ActionKind.checkpoint

        # Phase 3: swap
        with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=960):
            action = await manager.evaluate(messages, actor, llm_config, summarize_fn)

        assert action.kind == ActionKind.swap
        assert action.summary_text == "Checkpoint summary"
        assert action.generation == 1
        # Back buffer should be cleared after swap
        assert not manager.has_back_buffer
        # Active generation should be updated
        assert manager.generation == 1

    @pytest.mark.asyncio
    async def test_swap_returns_back_buffer_messages(self, manager, actor, llm_config):
        """Swap returns the back buffer's message list as the new active messages."""
        messages = _make_messages(5)
        summarize_fn = _mock_summarize_fn("summary")

        # Checkpoint
        with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=750):
            await manager.evaluate(messages, actor, llm_config, summarize_fn)

        # Add a new message only present in the extended list
        extra = _make_message(role=MessageRole.user, text="extra message")
        messages.append(extra)

        # Swap
        with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=960):
            action = await manager.evaluate(messages, actor, llm_config, summarize_fn)

        assert action.kind == ActionKind.swap
        swapped_ids = {m.id for m in action.messages}
        assert extra.id in swapped_ids

    @pytest.mark.asyncio
    async def test_stop_the_world_fallback_when_no_back_buffer_at_swap_threshold(self, manager, actor, llm_config):
        """If token count is above swap threshold but no back buffer exists,
        perform stop-the-world: checkpoint THEN swap in one call.
        We NEVER just skip compaction."""
        messages = _make_messages(10)
        summarize_fn = _mock_summarize_fn("emergency checkpoint")

        # Token count above swap threshold but no prior checkpoint
        with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=960):
            action = await manager.evaluate(messages, actor, llm_config, summarize_fn)

        # Should have done checkpoint AND swap (stop-the-world)
        assert action.kind == ActionKind.swap
        assert not manager.has_back_buffer  # back buffer consumed by swap
        assert action.summary_text == "emergency checkpoint"
        # summarize_fn called once for the checkpoint
        summarize_fn.assert_called_once()


# ---------------------------------------------------------------------------
# Generation tracking & renewal
# ---------------------------------------------------------------------------


class TestGenerationAndRenewal:
    @pytest.mark.asyncio
    async def test_generation_increments_on_each_swap(self, actor, llm_config):
        """Each checkpoint->swap cycle increments the generation counter."""
        config = DoubleBufferConfig(checkpoint_threshold=0.70, swap_threshold=0.95, max_generations=10)
        mgr = DoubleBufferManager(config=config, context_window=CONTEXT_WINDOW)
        messages = _make_messages(10)
        summarize_fn = _mock_summarize_fn("summary")

        for expected_gen in range(1, 4):
            # Checkpoint
            with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=750):
                await mgr.evaluate(messages, actor, llm_config, summarize_fn)
            # Swap
            with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=960):
                action = await mgr.evaluate(messages, actor, llm_config, summarize_fn)
            assert action.kind == ActionKind.swap
            assert action.generation == expected_gen

    @pytest.mark.asyncio
    async def test_recurse_renewal_at_max_generations(self, actor, llm_config):
        """When max_generations is hit with recurse policy, a meta-summary is produced."""
        config = DoubleBufferConfig(checkpoint_threshold=0.70, swap_threshold=0.95, max_generations=2, renewal_policy=RenewalPolicy.recurse)
        mgr = DoubleBufferManager(config=config, context_window=CONTEXT_WINDOW)
        messages = _make_messages(10)

        call_count = 0

        async def counting_summarize(msgs):
            nonlocal call_count
            call_count += 1
            if call_count <= 2:
                return f"summary gen {call_count}"
            return "meta-summary of all prior summaries"

        # Gen 1: checkpoint + swap
        with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=750):
            await mgr.evaluate(messages, actor, llm_config, counting_summarize)
        with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=960):
            action1 = await mgr.evaluate(messages, actor, llm_config, counting_summarize)
        assert action1.generation == 1

        # Gen 2: checkpoint + swap -> hits max_generations, triggers recurse
        with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=750):
            await mgr.evaluate(messages, actor, llm_config, counting_summarize)
        with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=960):
            action2 = await mgr.evaluate(messages, actor, llm_config, counting_summarize)
        # After renewal, generation resets to 0
        assert action2.generation == 0
        assert action2.summary_text == "meta-summary of all prior summaries"

    @pytest.mark.asyncio
    async def test_dump_renewal_at_max_generations(self, actor, llm_config):
        """When max_generations is hit with dump policy, a fresh summary is produced."""
        config = DoubleBufferConfig(checkpoint_threshold=0.70, swap_threshold=0.95, max_generations=1, renewal_policy=RenewalPolicy.dump)
        mgr = DoubleBufferManager(config=config, context_window=CONTEXT_WINDOW)
        messages = _make_messages(10)

        call_count = 0

        async def counting_summarize(msgs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return "initial summary"
            return "fresh dump summary"

        # Gen 1 -> immediately at max_generations
        with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=750):
            await mgr.evaluate(messages, actor, llm_config, counting_summarize)
        with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=960):
            action = await mgr.evaluate(messages, actor, llm_config, counting_summarize)

        assert action.generation == 0
        assert action.summary_text == "fresh dump summary"


# ---------------------------------------------------------------------------
# State management
# ---------------------------------------------------------------------------


class TestStateManagement:
    def test_reset_clears_everything(self, manager):
        """reset() should clear both buffers and all internal state."""
        manager._active.generation = 5
        manager._active.summary_text = "something"
        manager._back = manager._active  # just to make it non-None
        manager._checkpoint_in_progress = True

        manager.reset()

        assert manager.generation == 0
        assert not manager.has_back_buffer
        assert not manager._checkpoint_in_progress
        assert manager.active_summary == ""

    def test_token_limit_properties(self, manager):
        assert manager.checkpoint_token_limit == 700  # 0.70 * 1000
        assert manager.swap_token_limit == 950  # 0.95 * 1000


# ---------------------------------------------------------------------------
# compact_via_double_buffer integration
# ---------------------------------------------------------------------------


class TestCompactViaDoubleBuffer:
    @pytest.mark.asyncio
    async def test_returns_none_on_no_action(self, actor, llm_config):
        """When manager does nothing, compact_via_double_buffer returns None."""
        config = DoubleBufferConfig()
        mgr = DoubleBufferManager(config=config, context_window=CONTEXT_WINDOW)
        messages = _make_messages(3)
        summarize_fn = _mock_summarize_fn()

        with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=100):
            result = await compact_via_double_buffer(
                actor=actor,
                agent_id="agent-123",
                agent_llm_config=llm_config,
                messages=messages,
                timezone="UTC",
                manager=mgr,
                summarize_fn=summarize_fn,
            )

        assert result is None

    @pytest.mark.asyncio
    async def test_returns_none_on_checkpoint(self, actor, llm_config):
        """Checkpoint seeds the back buffer but returns None (no message change)."""
        config = DoubleBufferConfig(checkpoint_threshold=0.70, swap_threshold=0.95)
        mgr = DoubleBufferManager(config=config, context_window=CONTEXT_WINDOW)
        messages = _make_messages(10)
        summarize_fn = _mock_summarize_fn("checkpoint summary")

        with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=750):
            result = await compact_via_double_buffer(
                actor=actor,
                agent_id="agent-123",
                agent_llm_config=llm_config,
                messages=messages,
                timezone="UTC",
                manager=mgr,
                summarize_fn=summarize_fn,
            )

        assert result is None
        assert mgr.has_back_buffer

    @pytest.mark.asyncio
    async def test_returns_compact_result_on_swap(self, actor, llm_config):
        """On swap, compact_via_double_buffer returns a CompactResult."""
        from letta.services.summarizer.compact import CompactResult

        config = DoubleBufferConfig(checkpoint_threshold=0.70, swap_threshold=0.95)
        mgr = DoubleBufferManager(config=config, context_window=CONTEXT_WINDOW)
        messages = _make_messages(10)
        summarize_fn = _mock_summarize_fn("the summary")

        # Checkpoint
        with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=750):
            await compact_via_double_buffer(
                actor=actor,
                agent_id="agent-123",
                agent_llm_config=llm_config,
                messages=messages,
                timezone="UTC",
                manager=mgr,
                summarize_fn=summarize_fn,
            )

        # Swap
        with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=960):
            result = await compact_via_double_buffer(
                actor=actor,
                agent_id="agent-123",
                agent_llm_config=llm_config,
                messages=messages,
                timezone="UTC",
                manager=mgr,
                summarize_fn=summarize_fn,
            )

        assert result is not None
        assert isinstance(result, CompactResult)
        assert result.summary_text == "the summary"
        assert result.summary_message.role == MessageRole.summary
        # System prompt should be first, summary second
        assert result.compacted_messages[0].role == MessageRole.system
        assert result.compacted_messages[1].role == MessageRole.summary

    @pytest.mark.asyncio
    async def test_compact_result_includes_agent_id(self, actor, llm_config):
        """The summary message in the CompactResult should carry the agent_id."""
        config = DoubleBufferConfig(checkpoint_threshold=0.70, swap_threshold=0.95)
        mgr = DoubleBufferManager(config=config, context_window=CONTEXT_WINDOW)
        messages = _make_messages(10)
        summarize_fn = _mock_summarize_fn("summary")

        with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=750):
            await compact_via_double_buffer(
                actor=actor,
                agent_id="agent-xyz",
                agent_llm_config=llm_config,
                messages=messages,
                timezone="UTC",
                manager=mgr,
                summarize_fn=summarize_fn,
            )

        with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=960):
            result = await compact_via_double_buffer(
                actor=actor,
                agent_id="agent-xyz",
                agent_llm_config=llm_config,
                messages=messages,
                timezone="UTC",
                manager=mgr,
                summarize_fn=summarize_fn,
            )

        assert result is not None
        assert result.summary_message.agent_id == "agent-xyz"


# ---------------------------------------------------------------------------
# CompactionSettings integration
# ---------------------------------------------------------------------------


class TestCompactionSettingsIntegration:
    def test_double_buffer_mode_accepted(self):
        """CompactionSettings accepts 'double_buffer' as a valid mode."""
        from letta.services.summarizer.summarizer_config import CompactionSettings

        settings = CompactionSettings(mode="double_buffer")
        assert settings.mode == "double_buffer"

    def test_double_buffer_custom_thresholds(self):
        from letta.services.summarizer.summarizer_config import CompactionSettings

        settings = CompactionSettings(
            mode="double_buffer",
            checkpoint_threshold=0.60,
            swap_threshold=0.90,
            max_generations=3,
            renewal_policy="dump",
        )
        assert settings.checkpoint_threshold == 0.60
        assert settings.swap_threshold == 0.90
        assert settings.max_generations == 3
        assert settings.renewal_policy == "dump"

    def test_default_prompt_for_double_buffer(self):
        from letta.services.summarizer.summarizer_config import get_default_prompt_for_mode

        prompt = get_default_prompt_for_mode("double_buffer")
        assert len(prompt) > 0
        # Should use the sliding-window prompt
        from letta.prompts.summarizer_prompt import SLIDING_PROMPT

        assert prompt == SLIDING_PROMPT

    def test_set_mode_specific_prompt_double_buffer(self):
        from letta.services.summarizer.summarizer_config import CompactionSettings

        settings = CompactionSettings(mode="double_buffer")
        settings.set_mode_specific_prompt()
        assert settings.prompt is not None
        assert len(settings.prompt) > 0


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


class TestErrorHandling:
    @pytest.mark.asyncio
    async def test_checkpoint_failure_propagates(self, manager, actor, llm_config):
        """If the summarize function raises during checkpoint, the error propagates."""

        async def failing_summarize(msgs):
            raise RuntimeError("LLM is down")

        messages = _make_messages(10)

        with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=750):
            with pytest.raises(RuntimeError, match="LLM is down"):
                await manager.evaluate(messages, actor, llm_config, failing_summarize)

        # checkpoint_in_progress should be reset even on failure
        assert not manager._checkpoint_in_progress
        # back buffer should not have been created
        assert not manager.has_back_buffer

    @pytest.mark.asyncio
    async def test_swap_with_renewal_failure_propagates(self, actor, llm_config):
        """If renewal fails during swap, the error propagates."""
        config = DoubleBufferConfig(checkpoint_threshold=0.70, swap_threshold=0.95, max_generations=1)
        mgr = DoubleBufferManager(config=config, context_window=CONTEXT_WINDOW)
        messages = _make_messages(10)

        call_count = 0

        async def failing_on_renewal(msgs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return "initial summary"
            raise RuntimeError("renewal LLM call failed")

        # Checkpoint
        with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=750):
            await mgr.evaluate(messages, actor, llm_config, failing_on_renewal)

        # Swap should fail during renewal
        with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=960):
            with pytest.raises(RuntimeError, match="renewal LLM call failed"):
                await mgr.evaluate(messages, actor, llm_config, failing_on_renewal)


# ---------------------------------------------------------------------------
# Full lifecycle scenario
# ---------------------------------------------------------------------------


class TestFullLifecycle:
    @pytest.mark.asyncio
    async def test_checkpoint_concurrent_swap_cycle(self, actor, llm_config):
        """Walk through a complete checkpoint -> concurrent -> swap lifecycle."""
        config = DoubleBufferConfig(checkpoint_threshold=0.70, swap_threshold=0.95, max_generations=5)
        mgr = DoubleBufferManager(config=config, context_window=CONTEXT_WINDOW)
        summarize_fn = _mock_summarize_fn("lifecycle summary")

        # --- Phase 0: Below threshold, nothing happens ---
        messages = _make_messages(3)
        with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=300):
            action = await mgr.evaluate(messages, actor, llm_config, summarize_fn)
        assert action.kind == ActionKind.none
        assert not mgr.has_back_buffer

        # --- Phase 1: Hit checkpoint threshold ---
        messages = _make_messages(15)
        with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=720):
            action = await mgr.evaluate(messages, actor, llm_config, summarize_fn)
        assert action.kind == ActionKind.checkpoint
        assert mgr.has_back_buffer

        # --- Phase 2: Concurrent -- new messages arrive ---
        extra1 = _make_message(role=MessageRole.user, text="concurrent msg 1")
        extra2 = _make_message(role=MessageRole.assistant, text="concurrent msg 2")
        messages.extend([extra1, extra2])

        with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=850):
            action = await mgr.evaluate(messages, actor, llm_config, summarize_fn)
        assert action.kind == ActionKind.none
        back_ids = {m.id for m in mgr._back.messages}
        assert extra1.id in back_ids
        assert extra2.id in back_ids

        # --- Phase 3: Hit swap threshold ---
        with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=960):
            action = await mgr.evaluate(messages, actor, llm_config, summarize_fn)
        assert action.kind == ActionKind.swap
        assert not mgr.has_back_buffer
        assert mgr.generation == 1

        # The swapped messages should contain the extras
        swapped_ids = {m.id for m in action.messages}
        assert extra1.id in swapped_ids
        assert extra2.id in swapped_ids

    @pytest.mark.asyncio
    async def test_multiple_swap_cycles(self, actor, llm_config):
        """Multiple checkpoint-swap cycles accumulate generations correctly."""
        config = DoubleBufferConfig(checkpoint_threshold=0.70, swap_threshold=0.95, max_generations=10)
        mgr = DoubleBufferManager(config=config, context_window=CONTEXT_WINDOW)
        messages = _make_messages(10)
        summarize_fn = _mock_summarize_fn("summary")

        for cycle in range(1, 4):
            with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=750):
                await mgr.evaluate(messages, actor, llm_config, summarize_fn)
            with patch("letta.services.summarizer.double_buffer.count_tokens", new_callable=AsyncMock, return_value=960):
                action = await mgr.evaluate(messages, actor, llm_config, summarize_fn)
            assert action.kind == ActionKind.swap
            assert action.generation == cycle
            assert mgr.generation == cycle
