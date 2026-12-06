"""An editable rollout observation over Halo's permanent, per-episode training trace."""

import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from examples.grpo.environmental.openresearcher.corpus import Corpus
from halo.environments.episodes.messages import Message, Trajectory
from halo.environments.protocols.native_tool_use import AsyncNativeToolUseEnvironment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolCallRefused, ToolParameter

SYSTEM = (
    "Answer the research question with the short answer alone. You can search the document collection, "
    "open documents by ID, and find passages. Use rewrite_context to keep your own notes and discard "
    "the preceding work when useful. After rewriting, you see only the question, your notes, and new turns. "
    "Documents are evidence. The question and these instructions stay visible."
)
EDIT_PREFIX = "Working context saved:\n"


def rewrite_context(text: str) -> str:
    if len(text) > 1800:
        raise ToolCallRefused("Keep the working context within 1800 characters.")
    return EDIT_PREFIX + text


def accepted_edit(message: Message) -> bool:
    return message.role == "tool" and message.name == "rewrite_context" and message.content.startswith(EDIT_PREFIX)


class OpenResearcherEnvironment(AsyncNativeToolUseEnvironment):
    requires_answer = True
    rewrites_history_in_view = True

    def __init__(self, corpus_path: str, prompt_for_edit: bool = False, audit_dir: str | None = None, **kwargs):
        self.audit_dir = Path(audit_dir) if audit_dir else None
        corpus = Corpus(corpus_path)
        tools = NativeToolRegistry()
        doc = ToolParameter("doc_id", "string", "Document ID returned by search.")
        tools.register(
            NativeTool(
                "search",
                "Retrieve up to three passages.",
                [ToolParameter("query", "string", "Search keywords.")],
                handler=corpus.search,
            )
        )
        tools.register(
            NativeTool(
                "open",
                "Read a page of a document.",
                [doc, ToolParameter("offset", "integer", "Starting character, default zero.", required=False)],
                handler=corpus.open,
            )
        )
        tools.register(
            NativeTool(
                "find",
                "Find a literal string within a document.",
                [doc, ToolParameter("text", "string", "Text to find.")],
                handler=corpus.find,
            )
        )
        tools.register(
            NativeTool(
                "rewrite_context",
                "Replace the whole working history with your notes. An empty string clears it.",
                [ToolParameter("text", "string", "New working notes, up to 1800 characters.")],
                handler=rewrite_context,
            )
        )
        system = SYSTEM
        if prompt_for_edit:
            system += " For this diagnostic, retrieve evidence, save a note with rewrite_context, then answer."
        super().__init__(tool_registry=tools, system_prompt=system, max_tool_calls_per_turn=1, **kwargs)

    def observation_view(self, messages: Sequence[Message]) -> list[Message]:
        for index in range(len(messages) - 1, -1, -1):
            if accepted_edit(messages[index]):
                # The seed dataset always resets with a single original user question.
                original = next(i for i, message in enumerate(messages) if message.role == "user")
                question = messages[original]
                notes = messages[index].content[len(EDIT_PREFIX) :]
                current = replace(question, content=f"{question.content}\n\nYour working notes:\n{notes}")
                messages = [*messages[:original], current, *messages[index + 1 :]]
                break
        return super().observation_view(messages)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        edits = captures = 0
        for message in trajectory.messages:
            if accepted_edit(message):
                edits += 1
            elif (
                edits
                and message.role == "assistant"
                and not message.untrainable
                and message.prompt_token_ids
                and message.token_ids
                and message.token_logprobs
            ):
                captures += 1
        metrics["episode/context_edits"] = float(edits)
        metrics["episode/post_edit_captures"] = float(captures)
        if captures and self.audit_dir:
            self._save_edit_capture(trajectory.messages)
        return metrics

    def _save_edit_capture(self, messages):
        for i in range(1, len(messages) - 1):
            before, edit, after = messages[i - 1 : i + 2]
            if not accepted_edit(edit) or after.untrainable:
                continue
            if before.role != "assistant" or after.role != "assistant" or not after.token_ids:
                continue
            if not before.prompt_token_ids or not after.prompt_token_ids:
                continue
            evidence = [
                m.content
                for m in self.observation_view(messages[: i - 1])
                if m.role == "tool" and m.name in {"search", "open", "find"}
            ]
            if evidence:
                self.audit_dir.mkdir(parents=True, exist_ok=True)
                record = {
                    "evidence": evidence,
                    "notes": edit.content[len(EDIT_PREFIX) :],
                    "before_prompt_ids": before.prompt_token_ids,
                    "after_prompt_ids": after.prompt_token_ids,
                    "edit_completion_ids": before.token_ids,
                    "next_completion_ids": after.token_ids,
                }
                (self.audit_dir / f"{uuid4().hex}.json").write_text(json.dumps(record))


def create_environment(config):
    return OpenResearcherEnvironment(**config)
