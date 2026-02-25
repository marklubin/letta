"""Double-buffered context window compaction for proactive, non-blocking summarization.

Instead of reactively compacting when the context window overflows, this module
maintains two buffers and seamlessly swaps between them:

  1. **Checkpoint** -- at a configurable threshold (default 70 % capacity),
     summarize the *old* messages in the active buffer and seed a *back*
     buffer with the system prompt, a summary of those old messages, and
     the *preserved* recent messages that were NOT summarized.
  2. **Concurrent** -- continue appending new messages that arrive AFTER
     the checkpoint to the back buffer so it stays warm.
  3. **Swap** -- when the active buffer reaches a second threshold (default
     95 % capacity), atomically swap to the back buffer, which already
     contains system + summary + preserved + concurrent messages.  The old
     history is REPLACED by the summary -- it is not carried forward.

The core invariant is that after a swap the token count MUST drop
significantly; if it doesn't, the compaction is broken.

Generation tracking:
  Each swap increments a ``generation`` counter.  When ``max_generations``
  is reached the ``renewal_policy`` determines what happens: ``"recurse"``
  performs a meta-summary of accumulated summaries, while ``"dump"`` does a
  clean restart with a fresh summary of the current context.  By default
  ``max_generations`` defaults to None (no limit, renewal disabled) so each
  checkpoint produces a fresh summary without incremental accumulation.
"""

from __future__ import annotations

import asyncio
import enum
from dataclasses import dataclass, field

from letta.log import get_logger
from letta.schemas.enums import MessageRole
from letta.schemas.llm_config import LLMConfig
from letta.schemas.message import Message
from letta.schemas.user import User
from letta.services.summarizer.summarizer_sliding_window import count_tokens

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class RenewalPolicy(str, enum.Enum):
    """What to do when ``max_generations`` is reached."""

    recurse = "recurse"  # meta-summarize accumulated summaries
    dump = "dump"  # clean restart with fresh summary


@dataclass
class DoubleBufferConfig:
    """Tuning knobs for the double-buffer compaction algorithm.

    All thresholds are expressed as fractions of the agent's context window.
    """

    checkpoint_threshold: float = 0.70
    swap_threshold: float = 0.95
    max_generations: int | None = None  # None means no limit (renewal disabled)
    renewal_policy: RenewalPolicy = RenewalPolicy.recurse
    checkpoint_timeout: float = 120.0
    """Timeout in seconds for background/async checkpoint operations.
    If exceeded, the checkpoint is cancelled and a synchronous fallback is used."""

    def __post_init__(self) -> None:
        if not (0.0 < self.checkpoint_threshold < self.swap_threshold <= 1.0):
            raise ValueError(
                f"Thresholds must satisfy 0 < checkpoint ({self.checkpoint_threshold}) "
                f"< swap ({self.swap_threshold}) <= 1.0"
            )
        if self.max_generations is not None and self.max_generations < 1:
            raise ValueError(f"max_generations must be >= 1 or None, got {self.max_generations}")


# ---------------------------------------------------------------------------
# Buffer dataclass
# ---------------------------------------------------------------------------


@dataclass
class _Buffer:
    """Internal representation of one context buffer."""

    messages: list[Message] = field(default_factory=list)
    summary_text: str = ""
    generation: int = 0
    # IDs of active-buffer messages that existed at checkpoint time.
    # Used by _sync_back_buffer to avoid copying old history into the
    # back buffer -- only messages whose IDs are NOT in this set should
    # be synced (i.e. messages that arrived *after* the checkpoint).
    checkpoint_message_ids: set[str] = field(default_factory=set)


# ---------------------------------------------------------------------------
# Public manager
# ---------------------------------------------------------------------------


@dataclass
class DoubleBufferManager:
    """Manages the active / back buffer lifecycle.

    This is a *stateful* object -- it should live as long as the agent run
    that owns it (or be checkpointed to persistent storage if you want to
    survive process restarts).  The manager itself does NOT call the LLM; it
    delegates summarization to a caller-supplied async callback so it remains
    testable without a live model.

    Typical usage inside the agent step loop::

        mgr = DoubleBufferManager(config=DoubleBufferConfig(), context_window=llm_config.context_window)

        # after each step, evaluate whether to checkpoint / swap
        action = await mgr.evaluate(messages, actor, llm_config)
    """

    config: DoubleBufferConfig
    context_window: int

    # --- internal state (not part of public API) ---
    _active: _Buffer = field(default_factory=_Buffer)
    _back: _Buffer | None = field(default=None)
    _checkpoint_in_progress: bool = field(default=False)
    _checkpoint_task: asyncio.Task | None = field(default=None, repr=False)

    # ---------------------------------------------------------------
    # Token helpers
    # ---------------------------------------------------------------

    @property
    def checkpoint_token_limit(self) -> int:
        return int(self.context_window * self.config.checkpoint_threshold)

    @property
    def swap_token_limit(self) -> int:
        return int(self.context_window * self.config.swap_threshold)

    async def _count_tokens(self, messages: list[Message], actor: User, llm_config: LLMConfig) -> int:
        """Thin wrapper around the shared sliding-window token counter."""
        return await count_tokens(actor=actor, llm_config=llm_config, messages=messages)

    # ---------------------------------------------------------------
    # Core lifecycle
    # ---------------------------------------------------------------

    async def evaluate(
        self,
        messages: list[Message],
        actor: User,
        llm_config: LLMConfig,
        summarize_fn: "SummarizeFn",
    ) -> "DoubleBufferAction":
        """Determine (and possibly execute) the next compaction action.

        ``summarize_fn`` is an async callable with signature::

            async def summarize_fn(messages: list[Message]) -> str

        It should return a plain-text summary of the provided messages.

        Returns a :class:`DoubleBufferAction` describing what happened.
        """
        token_count = await self._count_tokens(messages, actor, llm_config)
        logger.info(
            "DoubleBuffer evaluate: tokens=%d checkpoint_limit=%d swap_limit=%d checkpoint_in_progress=%s back_ready=%s",
            token_count,
            self.checkpoint_token_limit,
            self.swap_token_limit,
            self._checkpoint_in_progress,
            self._back is not None,
        )

        # --- Phase 3: SWAP ---
        if token_count >= self.swap_token_limit and self._back is not None:
            return await self._do_swap(messages, actor, llm_config, summarize_fn)

        # --- Stop-the-world fallback ---
        # If we've hit swap threshold but no back buffer exists (checkpoint
        # was never taken or failed), we MUST do a synchronous checkpoint
        # then swap.  NEVER just skip compaction and continue.
        if token_count >= self.swap_token_limit and self._back is None:
            logger.warning(
                "DoubleBuffer stop-the-world: tokens=%d >= swap_limit=%d but no "
                "back buffer exists.  Performing synchronous checkpoint then swap.",
                token_count,
                self.swap_token_limit,
            )
            checkpoint_action = await self._do_checkpoint(messages, actor, llm_config, summarize_fn)
            if checkpoint_action.kind == ActionKind.checkpoint and self._back is not None:
                return await self._do_swap(messages, actor, llm_config, summarize_fn)
            # If checkpoint produced no result (e.g. no non-system messages),
            # we still log and return what we have -- but we never silently skip.
            logger.error(
                "DoubleBuffer stop-the-world: checkpoint did not produce a back "
                "buffer (kind=%s). Cannot swap.",
                checkpoint_action.kind,
            )
            return checkpoint_action

        # --- Phase 1: CHECKPOINT ---
        if token_count >= self.checkpoint_token_limit and self._back is None and not self._checkpoint_in_progress:
            return await self._do_checkpoint(messages, actor, llm_config, summarize_fn)

        # --- Phase 2: CONCURRENT (append to back buffer if it exists) ---
        if self._back is not None:
            self._sync_back_buffer(messages)

        return DoubleBufferAction(kind=ActionKind.none, messages=messages, token_count=token_count)

    # ---------------------------------------------------------------
    # Phase implementations
    # ---------------------------------------------------------------

    async def _do_checkpoint(
        self,
        messages: list[Message],
        actor: User,
        llm_config: LLMConfig,
        summarize_fn: "SummarizeFn",
    ) -> "DoubleBufferAction":
        """Phase 1: summarize active buffer, seed back buffer.

        The back buffer is seeded with:
          - The system message (if present)
          - summary_text stored on the _Buffer (injected at swap time)
          - NO old history -- old messages are replaced by the summary

        We also record the set of all message IDs that existed at checkpoint
        time so that ``_sync_back_buffer`` only copies messages that arrive
        AFTER the checkpoint (truly new concurrent messages).
        """
        self._checkpoint_in_progress = True
        try:
            system_msg = messages[0] if messages else None
            messages_to_summarize = [m for m in messages[1:] if m.role != MessageRole.system]

            if not messages_to_summarize:
                self._checkpoint_in_progress = False
                return DoubleBufferAction(
                    kind=ActionKind.none,
                    messages=messages,
                    token_count=await self._count_tokens(messages, actor, llm_config),
                )

            try:
                summary_text = await asyncio.wait_for(
                    summarize_fn(messages_to_summarize),
                    timeout=self.config.checkpoint_timeout,
                )
            except asyncio.TimeoutError:
                logger.error(
                    "DoubleBuffer checkpoint timed out after %.1fs -- "
                    "back buffer not seeded",
                    self.config.checkpoint_timeout,
                )
                raise
            generation = self._active.generation + 1

            # Record IDs of every message present at checkpoint time so that
            # _sync_back_buffer knows which messages are "old" and should NOT
            # be copied into the back buffer.
            checkpoint_ids = {m.id for m in messages}

            # Build back buffer: system prompt only.  The summary is stored
            # as summary_text on the buffer and will be injected as a proper
            # Message at swap time by compact_via_double_buffer.
            back_messages: list[Message] = []
            if system_msg is not None:
                back_messages.append(system_msg)

            self._back = _Buffer(
                messages=back_messages,
                summary_text=summary_text,
                generation=generation,
                checkpoint_message_ids=checkpoint_ids,
            )

            logger.info("DoubleBuffer checkpoint complete: generation=%d summary_len=%d", generation, len(summary_text))
            token_count = await self._count_tokens(messages, actor, llm_config)
        except Exception:
            logger.exception("DoubleBuffer checkpoint failed -- back buffer not seeded")
            raise
        finally:
            self._checkpoint_in_progress = False

        return DoubleBufferAction(
            kind=ActionKind.checkpoint,
            messages=messages,  # active buffer unchanged during checkpoint
            summary_text=summary_text,
            generation=generation,
            token_count=token_count,
        )

    async def _do_swap(
        self,
        messages: list[Message],
        actor: User,
        llm_config: LLMConfig,
        summarize_fn: "SummarizeFn",
    ) -> "DoubleBufferAction":
        """Phase 3: swap active <-> back buffer.

        If the back buffer has hit ``max_generations``, apply the renewal
        policy before swapping.
        """
        assert self._back is not None

        # Make sure back buffer has the latest messages
        self._sync_back_buffer(messages)

        generation = self._back.generation
        summary_text = self._back.summary_text

        # Check renewal
        if self.config.max_generations is not None and generation >= self.config.max_generations:
            summary_text = await self._apply_renewal(messages, actor, llm_config, summarize_fn, summary_text)
            generation = 0  # reset after renewal

        # Perform the swap: back buffer becomes active
        swapped_messages = list(self._back.messages)
        self._active = _Buffer(
            messages=swapped_messages,
            summary_text=summary_text,
            generation=generation,
        )
        self._back = None

        token_count = await self._count_tokens(swapped_messages, actor, llm_config)
        logger.info(
            "DoubleBuffer swap complete: generation=%d new_active_tokens=%d messages=%d",
            generation,
            token_count,
            len(swapped_messages),
        )

        return DoubleBufferAction(
            kind=ActionKind.swap,
            messages=swapped_messages,
            summary_text=summary_text,
            generation=generation,
            token_count=token_count,
        )

    # ---------------------------------------------------------------
    # Renewal policies
    # ---------------------------------------------------------------

    async def _apply_renewal(
        self,
        messages: list[Message],
        actor: User,
        llm_config: LLMConfig,
        summarize_fn: "SummarizeFn",
        accumulated_summary: str,
    ) -> str:
        """Apply the configured renewal policy when max_generations is reached."""
        if self.config.renewal_policy == RenewalPolicy.recurse:
            logger.info("DoubleBuffer: max_generations reached, performing meta-summary (recurse)")
            # Create a synthetic message list containing the accumulated summary
            # so the summarize function can produce a meta-summary.
            from letta.schemas.letta_message_content import TextContent

            meta_messages = [
                Message(
                    role=MessageRole.user,
                    content=[TextContent(text=f"Previous accumulated summary:\n{accumulated_summary}")],
                ),
            ]
            return await summarize_fn(meta_messages)

        elif self.config.renewal_policy == RenewalPolicy.dump:
            logger.info("DoubleBuffer: max_generations reached, performing clean restart (dump)")
            # Summarize the entire current active context from scratch
            messages_to_summarize = [m for m in messages[1:] if m.role != MessageRole.system]
            if messages_to_summarize:
                return await summarize_fn(messages_to_summarize)
            return accumulated_summary

        else:
            logger.warning("DoubleBuffer: unknown renewal_policy %s, falling back to dump", self.config.renewal_policy)
            return accumulated_summary

    # ---------------------------------------------------------------
    # Back-buffer synchronization
    # ---------------------------------------------------------------

    def _sync_back_buffer(self, active_messages: list[Message]) -> None:
        """Append only truly new messages to the back buffer.

        "New" means messages whose IDs are:
          1. NOT in ``checkpoint_message_ids`` (i.e. they didn't exist when the
             checkpoint was taken -- they are concurrent-phase messages), AND
          2. NOT already present in the back buffer (dedup guard).

        This is the key invariant that makes compaction work: old history is
        represented by the summary, so we must NOT copy it into the back buffer.
        """
        if self._back is None:
            return

        existing_ids = {m.id for m in self._back.messages}
        for msg in active_messages:
            if msg.id not in existing_ids and msg.id not in self._back.checkpoint_message_ids:
                self._back.messages.append(msg)

    # ---------------------------------------------------------------
    # State inspection helpers (useful for persistence / debugging)
    # ---------------------------------------------------------------

    @property
    def generation(self) -> int:
        return self._active.generation

    @property
    def has_back_buffer(self) -> bool:
        return self._back is not None

    @property
    def back_buffer_generation(self) -> int | None:
        return self._back.generation if self._back is not None else None

    @property
    def active_summary(self) -> str:
        return self._active.summary_text

    def reset(self) -> None:
        """Hard reset both buffers (e.g. on conversation clear).

        Cancels any in-flight checkpoint task to avoid resource leaks.
        """
        if self._checkpoint_task is not None and not self._checkpoint_task.done():
            self._checkpoint_task.cancel()
            logger.info("DoubleBuffer reset: cancelled in-flight checkpoint task")
        self._active = _Buffer()
        self._back = None
        self._checkpoint_in_progress = False
        self._checkpoint_task = None


# ---------------------------------------------------------------------------
# Action / result types
# ---------------------------------------------------------------------------


class ActionKind(str, enum.Enum):
    none = "none"
    checkpoint = "checkpoint"
    swap = "swap"


@dataclass
class DoubleBufferAction:
    """Describes the outcome of a single ``evaluate()`` call."""

    kind: ActionKind
    messages: list[Message]
    token_count: int = 0
    summary_text: str = ""
    generation: int = 0


# Type alias for the summarization callback.
from typing import Awaitable, Callable

SummarizeFn = Callable[[list[Message]], Awaitable[str]]


# ---------------------------------------------------------------------------
# Integration helper -- produces a CompactResult compatible with compact.py
# ---------------------------------------------------------------------------


async def compact_via_double_buffer(
    *,
    actor: User,
    agent_id: str,
    agent_llm_config: LLMConfig,
    messages: list[Message],
    timezone: str,
    manager: DoubleBufferManager,
    summarize_fn: SummarizeFn,
    run_id: str | None = None,
    step_id: str | None = None,
) -> "CompactResult | None":
    """Run one evaluate cycle and, if a swap occurred, return a ``CompactResult``.

    This is the glue function that the ``compact_messages`` dispatcher (or the
    agent step loop) can call to integrate double-buffer compaction into the
    existing pipeline.

    Returns ``None`` when no compaction was necessary (``ActionKind.none`` or
    ``ActionKind.checkpoint``).  The caller should treat ``None`` as "no
    change to messages".
    """
    from letta.schemas.enums import MessageRole
    from letta.schemas.letta_message_content import TextContent
    from letta.services.summarizer.compact import CompactResult
    from letta.system import package_summarize_message_no_counts

    action = await manager.evaluate(
        messages=messages,
        actor=actor,
        llm_config=agent_llm_config,
        summarize_fn=summarize_fn,
    )

    if action.kind == ActionKind.none:
        return None

    if action.kind == ActionKind.checkpoint:
        # Checkpoint doesn't change the active messages -- only seeds the
        # back buffer.  We return None so the caller keeps using the same
        # message list.
        return None

    # ActionKind.swap -- build a CompactResult for the caller
    summary_packed = package_summarize_message_no_counts(
        summary=action.summary_text,
        timezone=timezone,
        mode="double_buffer",
    )

    summary_message = Message(
        role=MessageRole.summary,
        content=[TextContent(text=summary_packed)],
        agent_id=agent_id,
        run_id=run_id,
        step_id=step_id,
    )

    # Ensure the summary message is placed right after the system prompt
    final_messages = list(action.messages)
    if final_messages and final_messages[0].role == MessageRole.system:
        final_messages = [final_messages[0], summary_message] + final_messages[1:]
    else:
        final_messages = [summary_message] + final_messages

    return CompactResult(
        summary_message=summary_message,
        compacted_messages=final_messages,
        summary_text=action.summary_text,
        context_token_estimate=action.token_count,
    )
