"""Atlas agent runtime.

The runtime is an explicit state machine rather than a single ReAct loop:

    THINK -> (ACT -> OBSERVE)* -> REFLECT -> (THINK ... | FINAL)

It supports optional planning, approval callbacks for dangerous tools, memory
injection, and event streaming so callers can observe every transition.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import json
import logging
import os
import re
import uuid
from enum import Enum
from typing import Any, Optional

from .context import ExecutionContext, PendingToolCall, default_approval_callback
from .hooks import HookRunner, make_hook_handler
from .llm import LlmProvider, LlmRequest
from .mcp import connect_mcp_servers
from .memory import ContextOptimizer, LongTermMemory, SessionMemory, make_memory_tools
from .planning import Plan, Task, acreate_plan, areflect, create_plan, reflect
from .rag_tools import build_context, make_rag_tools
from .skills import aresolve_skills, load_skill_catalog, resolve_skills
from .tools.registry import all_tools, execute, execute_async, register, schemas
from .types import AgentEventHandler, AgentEvent, AgentResult, ContentItem, ContentType, Message

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = (
    "You are Atlas, a helpful autonomous agent. Use tools when needed. "
    "If the request lacks information you need (for example the exact error message "
    "or the command that failed) and you cannot get it with the tools you are allowed "
    "to use, stop and ask the user for it instead of exploring unrelated files. "
    "If a tool call is denied, do not retry it or a similar command."
)

# Raw tool-call markup some models (DeepSeek's DSML, Qwen/Hermes <tool_call>,
# DeepSeek's older special tokens) write as plain text when no tools are
# offered. It is never a usable answer.
_RAW_TOOL_MARKUP = re.compile(r"<[｜|]{1,2}DSML[｜|]{1,2}|<tool_call>|<｜tool▁calls?▁begin｜>")


def _has_raw_tool_markup(text: str) -> bool:
    return bool(text) and bool(_RAW_TOOL_MARKUP.search(text))


def _visible(text: str) -> str:
    """Escape control and invisible characters (e.g. terminal escape codes), which
    could hide part of what the user is asked to approve."""
    return "".join(
        c if c.isprintable() or c in "\n\t\u3000" else c.encode("unicode_escape").decode("ascii")
        for c in text.replace("\r\n", "\n")
    )


class State(str, Enum):
    THINK = "think"
    ACT = "act"
    OBSERVE = "observe"
    REFLECT = "reflect"
    FINAL = "final"


class Agent:
    def __init__(
        self,
        provider: LlmProvider,
        *,
        context: Optional[ExecutionContext] = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        use_planning: bool = False,
        skills_prompt: str = "",
        skills_dir: Optional[str] = None,
        long_term: Optional[LongTermMemory] = None,
        rag_store: Optional[Any] = None,
        session: Optional[SessionMemory] = None,
        session_id: Optional[str] = None,
        session_store_dir: str = ".sessions",
        approval_callback=default_approval_callback,
        dangerously_skip_permissions: bool = False,
        verbose: bool = False,
        log_level: int = logging.INFO,
        trace: bool = False,
        mcp_config: Optional[str] = None,
        settings_path: Optional[str] = None,
        hooks_config: Optional[dict] = None,
        code_execution: Optional[str] = None,
        # --- multi-agent orchestration ---
        name: Optional[str] = None,
        description: str = "",
        sub_agents: Optional[list] = None,
        orchestrator: bool = False,
        execution_mode: str = "auto",
        max_delegation_depth: int = 5,
        max_tokens: Optional[int] = None,
        context_budget_tokens: Optional[int] = None,
    ):
        self.provider = provider
        # How much history (approx. tokens) is sent per LLM call; older steps
        # beyond it are dropped. argument > DEFAULT_CONTEXT_TOKENS env > 32000.
        self.context_budget_tokens = context_budget_tokens or int(
            os.environ.get("DEFAULT_CONTEXT_TOKENS") or 32000
        )
        # Output-token budget per LLM call. Reasoning models (e.g. DeepSeek
        # behind an LLM router) spend part of it on hidden reasoning, so make
        # it configurable: argument > DEFAULT_MAX_TOKENS env > 2048.
        self.max_tokens = max_tokens or int(os.environ.get("DEFAULT_MAX_TOKENS") or 2048)
        self.ctx = context or ExecutionContext()
        self.system_prompt = system_prompt
        self._run_cache: dict[str, str] = {}  # see _once_per_run
        self._plan_message: Optional[Message] = None  # the current run's plan (use_planning)
        self.use_planning = use_planning
        self.skills_prompt = skills_prompt
        # Load the skill catalog (name + description + triggers only) at init
        # when a skills directory is provided. Bodies stay unloaded until run()
        # resolves which skills actually apply to the query (Progressive
        # Disclosure: cheap catalog now, full bodies only on demand).
        self.skills = load_skill_catalog(skills_dir)
        self.long_term = long_term
        self.rag_store = rag_store
        if self.rag_store is not None:
            # Expose the rag_search tool so the agent can query the local
            # document index at runtime. ``is not None`` (not truthiness) guards
            # against stores whose __len__ may be 0.
            for spec in make_rag_tools(self.rag_store):
                register(spec)
        # session_id lets a previous transcript be resumed; it takes precedence
        # over an explicitly passed ``session`` object (which is still honored).
        if session is None and (session_id is not None or session_store_dir):
            session = SessionMemory.load_or_create(session_id, session_store_dir)
        elif session is not None and session_id is not None and session.session_id is None:
            # Tag an existing in-memory session with a persistent id.
            session.session_id = session_id
            session.store_dir = session_store_dir
            session.load()
        self.session = session
        # Expose the (possibly generated) id so callers can resume later.
        self.session_id = self.session.session_id if self.session else session_id
        # Guard against callers passing None explicitly, which would otherwise
        # override the default and crash _authorize with a TypeError.
        self.approval_callback = approval_callback or default_approval_callback
        # When True, dangerous tools skip human approval entirely. Off by default
        # so the agent never executes risky actions without explicit consent.
        self.dangerously_skip_permissions = dangerously_skip_permissions

        # Built-in hook runner: loads hook definitions from a Claude Code-style
        # settings file (or an explicit dict) and runs them on lifecycle events
        # (PreToolUse / PostToolUse / Stop / UserPromptSubmit / ...). The runner
        # is registered as an internal event handler so every emitted event can
        # trigger its configured commands. PreToolUse blocking is handled
        # separately in _authorize so it can stop a tool before it executes.
        if hooks_config is not None:
            self.hooks = HookRunner(hooks_config)
        elif settings_path is not None:
            self.hooks = HookRunner.from_file(settings_path)
        else:
            self.hooks = HookRunner()
        self.ctx.event_handlers.append(make_hook_handler(self.hooks))
        self.tool_schemas = schemas()

        # Sandboxed code execution (execute_python / bash tools). The tools are
        # registered as dangerous, so they flow through the same approval/hook
        # pipeline as other risky tools. A backend is enabled here only when
        # requested; otherwise the tools report they are disabled.
        if code_execution is not None:
            from .tools.sandbox import enable_code_execution

            # The E2B API key is read from the environment (E2B_API_KEY) by the
            # E2B backend itself, so callers never pass secrets into the Agent.
            enable_code_execution(code_execution, self.ctx.cwd)
        self.code_execution = code_execution
        # --- multi-agent orchestration ---
        self.name = name
        self.description = description
        self.sub_agents = list(sub_agents) if sub_agents else []
        self.orchestrator = orchestrator
        self.execution_mode = execution_mode
        self.max_delegation_depth = max_delegation_depth
        if self.orchestrator and self.sub_agents:
            from .orchestration import register_delegate_tools

            # Register one delegate_to_<name> tool per child so the parent's LLM
            # can pick a specialist. Delegation depth is tracked per call.
            register_delegate_tools(self)
        if self.long_term is not None:
            self.ctx.metadata["long_term"] = self.long_term
            # Expose remember/recall/forget tools so the agent can manage
            # its own long-term memory at runtime.
            for spec in make_memory_tools(self.long_term):
                register(spec)

        # MCP: a path to an mcp.json whose servers are connected and whose
        # tools are registered automatically at the start of arun().
        self.mcp_config = mcp_config
        self._mcp_manager = None
        self._mcp_connected = False

        self.verbose = verbose
        if verbose:
            self._logger = logging.getLogger(f"lumichy_agent.Agent")
            self._logger.setLevel(log_level)
            if not self._logger.handlers:
                _handler = logging.StreamHandler()
                _handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s"))
                self._logger.addHandler(_handler)
            self.ctx.event_handlers.append(self._log_event)

        # --- tracing ---
        # Enabling trace records every runtime transition and tool call into an
        # AgentTrace keyed by trace_id, so runs can be audited afterwards.
        # Children spawned via delegate_to_* inherit the parent's trace_id as
        # their parent_trace_id (see _run_delegate in orchestration.py).
        if trace:
            self.ctx.trace_enabled = True
            self.ctx.parent_trace_id = getattr(self, "parent_trace_id", None)
            self.ctx.ensure_trace(agent_name=self.name or self.description or "agent")

    def new_conversation(
        self,
        session: Optional[SessionMemory] = None,
        session_id: Optional[str] = None,
        user: str = "",
        _delegates: Optional[dict[str, "Agent"]] = None,
    ) -> "Agent":
        """Return an agent with the same setup that shares no conversation state.

        For serving several conversations from one configured agent. History,
        events and trace start empty; earlier turns come only from ``session``.
        Sub-agents are copied the same way, so they cannot carry one
        conversation into another. With ``user``, long-term memory is that
        user's own store as well.

        Still shared: the working directory, the RAG store, the code execution
        backend and whatever custom tools keep themselves.
        """
        from .orchestration import delegate_tool_name

        other = copy.copy(self)
        other.ctx = dataclasses.replace(
            self.ctx,
            messages=[],
            metadata=dict(self.ctx.metadata),
            event_handlers=list(self.ctx.event_handlers),
            approved_prefixes=set(self.ctx.approved_prefixes),
            rejected_ids=set(),
            _events=[],
            trace_id=uuid.uuid4().hex,
            trace=None,
        )
        other.ctx.ensure_trace(agent_name=self.name or self.description or "agent")
        other.session = session
        other.session_id = session_id or (session.session_id if session else None)
        other._run_cache = {}
        other._plan_message = None
        other._mcp_manager = None
        other._mcp_connected = False
        if self.long_term is not None and user:
            other.long_term = self.long_term.for_user(user)
            other.ctx.metadata["long_term"] = other.long_term
        # One table for the whole tree: the tool registry is global, so a child
        # can call its siblings' delegate tools too.
        delegates = {} if _delegates is None else _delegates
        other.ctx.metadata["delegates"] = delegates
        other.sub_agents = []
        for i, child in enumerate(self.sub_agents):
            clone = child.new_conversation(user=user, _delegates=delegates)
            delegates[delegate_tool_name(child, i)] = clone
            other.sub_agents.append(clone)
        return other

    def _log_event(self, ev: AgentEvent) -> None:
        """Built-in verbose logger, attached to the context when ``verbose=True``.

        Logs each runtime transition plus the system/user prompts so the
        internal flow is observable without external instrumentation. Each line
        is truncated to 200 characters to keep the output readable.
        """

        def _t(text: str) -> str:
            text = str(text)
            return text if len(text) <= 200 else text[:197] + "..."

        if ev.kind == "system":
            self._logger.info("SYSTEM  -> %s", _t(ev.data.get("prompt")))
        elif ev.kind == "user":
            self._logger.info("USER    -> %s", _t(ev.data.get("prompt")))
        elif ev.kind == "think":
            text = ev.data.get("text", "")
            preview = text if text else "(no text, awaiting tool results)"
            self._logger.info("THINK   -> %s", _t(preview))
        elif ev.kind == "tool_call":
            args = json.dumps(ev.data.get("args", {}), ensure_ascii=False)
            self._logger.info("ACT     -> %s(%s)", ev.data.get("name"), _t(args))
        elif ev.kind == "tool_result":
            status = "ERROR" if ev.data.get("is_error") else "ok"
            self._logger.info("OBSERVE -> %s = %s [%s]", ev.data.get("name"), _t(ev.data.get("output")), status)
        elif ev.kind == "reflect":
            self._logger.info("REFLECT -> %s", _t(ev.data.get("decision")))
        elif ev.kind == "plan":
            self._logger.info("PLAN    ->\n%s", _t(ev.data.get("plan")))
        elif ev.kind == "final":
            self._logger.info("FINAL   -> %s", _t(ev.data.get("output")))

    def _once_per_run(self, key: str, make):
        """Prompt parts that depend only on the user's message are built once per run.

        _system() runs before every LLM call; choosing skills costs an LLM call
        and RAG an embedding call each time. A stable prompt also keeps the
        provider's prefix cache usable.
        """
        if key not in self._run_cache:
            self._run_cache[key] = make()
        return self._run_cache[key]

    async def _aprepare_prompt(self, query: str) -> None:
        """Fill the per-run prompt parts without blocking the event loop."""
        if self.skills and query:
            self._run_cache["skills"] = await aresolve_skills(query, self.skills, self.provider)
        if self.rag_store is not None and query:
            self._run_cache["rag"] = await asyncio.to_thread(build_context, self.rag_store, query, top_k=5)

    def _system(self) -> Message:
        prompt = self.system_prompt
        if self.skills_prompt:
            prompt += "\n\n" + self.skills_prompt

        # Latest user input drives both memory recall and RAG retrieval.
        query = ""
        for m in reversed(self.ctx.messages):
            if m.role == "user":
                query = m.text()
                break

        # Resolve skills at run time: pick the relevant ones for this query and
        # disclose only their bodies (Progressive Disclosure). No LLM call (or a
        # silent failure) leaves the static skills_prompt untouched.
        if self.skills and query:
            dynamic = self._once_per_run("skills", lambda: resolve_skills(query, self.skills, self.provider))
            if dynamic:
                prompt += f"\n\n{dynamic}"

        if self.long_term is not None and len(self.long_term):
            # Retrieve memories relevant to the latest user input when present,
            # otherwise fall back to listing everything.
            items = self.long_term.recall(query, top_k=10) if query else list(self.long_term.search(""))
            if items:
                recall = "\n".join(f"- {k}: {v}" for k, v, _ in items)
                prompt += f"\n\nRelevant long-term memories:\n{recall}"
        if self.rag_store is not None and query:
            # Pre-inject the most relevant document chunks into the system
            # prompt so the agent can answer grounded in local docs even before
            # it decides to call rag_search explicitly.
            ctx_block = self._once_per_run("rag", lambda: build_context(self.rag_store, query, top_k=5))
            if ctx_block:
                prompt += f"\n\n{ctx_block}"
        if self.verbose or self.ctx.trace_enabled:
            self.ctx.emit("system", prompt=prompt)
        return Message(role="system", content=[ContentItem.text_item(prompt)])

    _WRAP_UP_PROMPT = (
        "You have reached the step limit for this task and cannot call tools any more. "
        "Using only the information gathered so far, give the user your best answer now, "
        "and state clearly what is still unknown or unfinished."
    )

    _WRAP_UP_RETRY = (
        " Do not write any tool-call syntax or markup: reply in plain prose only."
    )

    def _wrap_up_request(self, retry: bool = False) -> LlmRequest:
        """Final, tool-free request used when the step limit is reached.

        The instruction is a *user* message. As a trailing system message
        (with tools removed) DeepSeek kept "calling tools" by writing its raw
        tool-call markup (``<｜DSML｜ calls>``) as the answer, every time, after a
        long tool history. A user turn is answered properly. An LLM router may
        see it as a new task and re-route it; that is harmless here because
        the whole history is sent along.
        The note is not added to the agent's history or session.
        """
        req = self._build_request()
        text = self._WRAP_UP_PROMPT + (self._WRAP_UP_RETRY if retry else "")
        note = Message(role="user", content=[ContentItem.text_item(text)])
        return dataclasses.replace(req, messages=[*req.messages, note], tools=[])

    def _record_wrap_up(self, resp) -> str:
        logger.warning("agent hit max_iterations=%d; asked the model to wrap up", self.ctx.max_iterations)
        if _has_raw_tool_markup(resp.text()):
            text = (
                f"(Stopped after {self.ctx.max_iterations} model turns without a final answer; "
                "the model kept trying to call tools. Please give more details, e.g. the exact "
                "error message, or allow the needed tools, and ask again.)"
            )
            resp = dataclasses.replace(resp, content=[ContentItem.text_item(text)])
        msg = Message(role="assistant", content=list(resp.content))
        self.ctx.add_message(msg)
        if self.session:
            self.session.add(msg)
        return resp.text()

    def _build_request(self) -> LlmRequest:
        base = [self._system()] + self.ctx.messages
        optimized = ContextOptimizer.optimize(base, budget_tokens=self.context_budget_tokens)
        # Always read the live registry so tools registered after __init__
        # (e.g. MCP tools connected at run start) are included.
        return LlmRequest(
            messages=optimized,
            tools=schemas(),
            temperature=0.3,
            max_tokens=self.max_tokens,
            session_id=self.session_id,
        )

    # A reply cut off by max_tokens before any visible output (typical for
    # reasoning models that spend the budget thinking) is retried once with
    # this many times the budget, instead of ending the run with no answer.
    _TRUNCATED_RETRY_FACTOR = 4

    @staticmethod
    def _truncated_empty(resp) -> bool:
        return resp.finish_reason == "length" and not resp.text() and not resp.tool_calls

    def _retry_request(self, req: LlmRequest) -> LlmRequest:
        bigger = req.max_tokens * self._TRUNCATED_RETRY_FACTOR
        logger.warning(
            "LLM reply hit max_tokens=%d with no output; retrying once with max_tokens=%d",
            req.max_tokens, bigger,
        )
        return dataclasses.replace(req, max_tokens=bigger)

    def _complete(self, req: LlmRequest):
        resp = self.provider.complete(req)
        if self._truncated_empty(resp):
            resp = self.provider.complete(self._retry_request(req))
        return resp

    async def _acomplete(self, req: LlmRequest):
        resp = await self.provider.acomplete(req)
        if self._truncated_empty(resp):
            resp = await self.provider.acomplete(self._retry_request(req))
        return resp

    def _set_plan_message(self, plan: Plan) -> None:
        """Put this run's plan into the context, replacing the previous run's.

        System messages are never trimmed, so in a multi-turn chat the plans of
        finished tasks would otherwise pile up and compete with the current one.
        """
        old = self._plan_message
        self.ctx.messages[:] = [m for m in self.ctx.messages if m is not old]
        self._plan_message = Message(role="system", content=[ContentItem.text_item(plan.render())])
        self.ctx.add_message(self._plan_message)

    def close_interrupted_turn(self, reason: str) -> None:
        """Make the history valid again after run()/arun() was cut short.

        Call it when a run raised (Ctrl+C, LLM error) and the same agent will be
        used again. If the last message holds tool calls that got no result, the
        next request would be rejected with 400, so answer them with a note.
        Everything done so far is kept, and the session is saved.
        """
        last = self.ctx.messages[-1] if self.ctx.messages else None
        calls = [c for c in last.content if c.type == ContentType.TOOL_CALL] if last else []
        if calls:
            note = Message(role="tool")
            text = f"No result: {reason}. The tool may or may not have been executed."
            for c in calls:
                note.add(ContentItem.tool_result(c.data["call_id"], text, is_error=True))
            self.ctx.add_message(note)
            if self.session:
                self.session.add(note)
        if self.session is not None:
            self.session.save()

    def run(self, user_input: str) -> AgentResult:
        # Resume a previous session by replaying its persisted transcript --
        # only on the first run of this Agent. Later runs already hold the
        # transcript in self.ctx; replaying again would duplicate the history.
        if self.session is not None and not self.ctx.messages:
            for m in self.session.messages():
                self.ctx.add_message(m)
        self.ctx.add_message(Message(role="user", content=[ContentItem.text_item(user_input)]))
        self._run_cache = {}
        if self.verbose or self.ctx.trace_enabled:
            self.ctx.emit("user", prompt=user_input)
        if self.session:
            self.session.add(self.ctx.messages[-1])

        plan: Optional[Plan] = None
        if self.use_planning:
            plan = create_plan(self.provider, user_input)
            self.ctx.emit("plan", plan=plan.render())
            self._set_plan_message(plan)

        state = State.THINK
        tool_calls = 0
        tokens = 0
        last_result = ""

        llm_turns = 0
        hit_step_limit = False
        while True:
            if state == State.THINK:
                # max_iterations limits model turns. Counting every state
                # transition (THINK/ACT/OBSERVE) left only ~1/3 of it for work.
                if llm_turns >= self.ctx.max_iterations:
                    hit_step_limit = True
                    break
                llm_turns += 1
                req = self._build_request()
                resp = self._complete(req)
                tokens += resp.tokens_used
                self.ctx.emit("think", text=resp.text())
                assistant = Message(role="assistant", content=list(resp.content))
                if resp.tool_calls:
                    for tc in resp.tool_calls:
                        call = self._to_call(tc)
                        assistant.add(call.to_content())
                        self.ctx.emit(
                            "tool_call",
                            name=call.name,
                            args=call.args,
                            span_id=call.call_id,
                        )
                        state = State.ACT
                self.ctx.add_message(assistant)
                if self.session:
                    self.session.add(assistant)
                if state != State.ACT:
                    # No tool calls -> final answer.
                    state = State.FINAL
                    last_result = resp.text()
                    break

            elif state == State.ACT:
                # Execute all queued tool calls from the last assistant message.
                pending_calls = [c for c in self.ctx.messages[-1].content if c.type == ContentType.TOOL_CALL]
                result_msg = Message(role="tool")
                # Approval and hooks run up front, one call at a time; only the
                # executions run concurrently when parallel mode is requested.
                to_run = self._screen_calls(pending_calls, result_msg)

                if to_run:
                    if self.execution_mode == "parallel" and len(to_run) > 1:
                        # Parallel: run each approved tool on its own thread.
                        from concurrent.futures import ThreadPoolExecutor

                        def _run_one(call):
                            res = execute(call, self.ctx)
                            return res

                        with ThreadPoolExecutor(max_workers=len(to_run)) as ex:
                            results = list(ex.map(_run_one, to_run))
                    else:
                        results = [execute(call, self.ctx) for call in to_run]
                    names = {call.call_id: call.name for call in to_run}
                    for res in results:
                        tool_calls += 1
                        self.ctx.emit(
                            "tool_result", name=res.call_id, tool=names.get(res.call_id),
                            output=res.output, is_error=res.is_error,
                        )
                        result_msg.add(res.to_content())
                        last_result = res.output
                # Always feed tool results (including denials) back to the model so
                # it knows the call was blocked and must not claim success. Without
                # this, a fully-denied turn leaves the model blind to the rejection.
                if result_msg.content:
                    self.ctx.add_message(result_msg)
                    if self.session:
                        self.session.add(result_msg)
                state = State.OBSERVE

            elif state == State.OBSERVE:
                if plan:
                    state = State.REFLECT
                else:
                    state = State.THINK

            elif state == State.REFLECT:
                decision = reflect(self.provider, plan, last_result)  # type: ignore[arg-type]
                self.ctx.emit("reflect", decision=decision)
                if decision.startswith("DONE"):
                    state = State.FINAL
                    final_req = self._build_request()
                    final_resp = self._complete(final_req)
                    tokens += final_resp.tokens_used
                    final_msg = Message(role="assistant", content=list(final_resp.content))
                    self.ctx.add_message(final_msg)
                    if self.session:
                        self.session.add(final_msg)
                    last_result = final_resp.text()
                    break
                elif decision.startswith("FAIL"):
                    last_result = "The goal could not be achieved."
                    break
                elif decision.startswith("REVISE:"):
                    new_task = decision.split(":", 1)[1].strip()
                    plan.tasks.insert(0, Task(description=new_task))
                    state = State.THINK
                else:
                    # CONTINUE
                    state = State.THINK
        if hit_step_limit:
            # Step limit reached without a final answer: ask once more, with
            # no tools, so the run ends with an answer instead of whatever the
            # last tool happened to print.
            final_resp = self._complete(self._wrap_up_request())
            tokens += final_resp.tokens_used
            if _has_raw_tool_markup(final_resp.text()):
                final_resp = self._complete(self._wrap_up_request(retry=True))
                tokens += final_resp.tokens_used
            last_result = self._record_wrap_up(final_resp) or last_result

        result = AgentResult(
            output=last_result or "(no response)",
            messages=list(self.ctx.messages),
            tool_calls=tool_calls,
            tokens_used=tokens,
            events=self.ctx.events(),
            trace_id=self.ctx.trace_id,
            trace=self.ctx.trace,
        )
        self.ctx.emit("final", output=result.output)
        if self.session is not None:
            self.session.save()
        return result

    async def _connect_mcp(self) -> None:
        """Connect to MCP servers (from ``mcp_config``) and register their tools.

        Idempotent: only connects once per Agent instance.
        """
        if not self.mcp_config or self._mcp_connected:
            return
        self._mcp_manager = connect_mcp_servers(self.mcp_config)
        await self._mcp_manager.__aenter__()
        tool_names = await self._mcp_manager.register_all()
        # MCP tools are registered after __init__, so refresh the cached schema.
        self.tool_schemas = schemas()
        self._mcp_connected = True
        if self.verbose:
            self._logger.info("MCP     -> registered tools: %s", ", ".join(tool_names) if tool_names else "(none)")

    async def _disconnect_mcp(self) -> None:
        if self._mcp_manager is not None:
            try:
                await self._mcp_manager.__aexit__(None, None, None)
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass
            self._mcp_manager = None
            self._mcp_connected = False

    async def arun(self, user_input: str) -> AgentResult:
        """Async variant of :meth:`run`.

        LLM calls use the provider's native async client, and tool execution is
        offloaded to a worker thread so the event loop stays responsive. The
        behaviour and return value are identical to :meth:`run`.

        If ``mcp_config`` was supplied, the MCP servers are connected and their
        tools registered automatically before the run starts.
        """
        await self._connect_mcp()
        try:
            return await self._arun_inner(user_input)
        finally:
            await self._disconnect_mcp()

    async def _arun_inner(self, user_input: str) -> AgentResult:
        # Resume a previous session by replaying its persisted transcript --
        # only on the first run of this Agent. Later runs already hold the
        # transcript in self.ctx; replaying again would duplicate the history.
        if self.session is not None and not self.ctx.messages:
            for m in self.session.messages():
                self.ctx.add_message(m)
        self.ctx.add_message(Message(role="user", content=[ContentItem.text_item(user_input)]))
        self._run_cache = {}
        if self.verbose or self.ctx.trace_enabled:
            self.ctx.emit("user", prompt=user_input)
        if self.session:
            self.session.add(self.ctx.messages[-1])

        await self._aprepare_prompt(user_input)
        plan: Optional[Plan] = None
        if self.use_planning:
            plan = await acreate_plan(self.provider, user_input)
            self.ctx.emit("plan", plan=plan.render())
            self._set_plan_message(plan)

        state = State.THINK
        tool_calls = 0
        tokens = 0
        last_result = ""

        llm_turns = 0
        hit_step_limit = False
        while True:
            if state == State.THINK:
                # max_iterations limits model turns. Counting every state
                # transition (THINK/ACT/OBSERVE) left only ~1/3 of it for work.
                if llm_turns >= self.ctx.max_iterations:
                    hit_step_limit = True
                    break
                llm_turns += 1
                req = self._build_request()
                resp = await self._acomplete(req)
                tokens += resp.tokens_used
                self.ctx.emit("think", text=resp.text())
                assistant = Message(role="assistant", content=list(resp.content))
                if resp.tool_calls:
                    for tc in resp.tool_calls:
                        call = self._to_call(tc)
                        assistant.add(call.to_content())
                        self.ctx.emit(
                            "tool_call",
                            name=call.name,
                            args=call.args,
                            span_id=call.call_id,
                        )
                        state = State.ACT
                self.ctx.add_message(assistant)
                if self.session:
                    self.session.add(assistant)
                if state != State.ACT:
                    state = State.FINAL
                    last_result = resp.text()
                    break

            elif state == State.ACT:
                pending_calls = [c for c in self.ctx.messages[-1].content if c.type == ContentType.TOOL_CALL]
                result_msg = Message(role="tool")
                # Approval and hooks run up front, one call at a time; only the
                # executions run concurrently when parallel mode is requested.
                to_run = self._screen_calls(pending_calls, result_msg)

                if to_run:
                    if self.execution_mode == "parallel" and len(to_run) > 1:
                        results = await asyncio.gather(
                            *(execute_async(call, self.ctx) for call in to_run)
                        )
                    else:
                        results = [await execute_async(call, self.ctx) for call in to_run]
                    names = {call.call_id: call.name for call in to_run}
                    for res in results:
                        tool_calls += 1
                        self.ctx.emit(
                            "tool_result", name=res.call_id, tool=names.get(res.call_id),
                            output=res.output, is_error=res.is_error,
                        )
                        result_msg.add(res.to_content())
                        last_result = res.output
                # Always feed tool results (including denials) back to the model so
                # it knows the call was blocked and must not claim success.
                if result_msg.content:
                    self.ctx.add_message(result_msg)
                    if self.session:
                        self.session.add(result_msg)
                state = State.OBSERVE

            elif state == State.OBSERVE:
                state = State.REFLECT if plan else State.THINK

            elif state == State.REFLECT:
                decision = await areflect(self.provider, plan, last_result)  # type: ignore[arg-type]
                self.ctx.emit("reflect", decision=decision)
                if decision.startswith("DONE"):
                    state = State.FINAL
                    final_req = self._build_request()
                    final_resp = await self._acomplete(final_req)
                    tokens += final_resp.tokens_used
                    final_msg = Message(role="assistant", content=list(final_resp.content))
                    self.ctx.add_message(final_msg)
                    if self.session:
                        self.session.add(final_msg)
                    last_result = final_resp.text()
                    break
                elif decision.startswith("FAIL"):
                    last_result = "The goal could not be achieved."
                    break
                elif decision.startswith("REVISE:"):
                    new_task = decision.split(":", 1)[1].strip()
                    plan.tasks.insert(0, Task(description=new_task))
                    state = State.THINK
                else:
                    state = State.THINK
        if hit_step_limit:
            final_resp = await self._acomplete(self._wrap_up_request())
            tokens += final_resp.tokens_used
            if _has_raw_tool_markup(final_resp.text()):
                final_resp = await self._acomplete(self._wrap_up_request(retry=True))
                tokens += final_resp.tokens_used
            last_result = self._record_wrap_up(final_resp) or last_result

        result = AgentResult(
            output=last_result or "(no response)",
            messages=list(self.ctx.messages),
            tool_calls=tool_calls,
            tokens_used=tokens,
            events=self.ctx.events(),
            trace_id=self.ctx.trace_id,
            trace=self.ctx.trace,
        )
        self.ctx.emit("final", output=result.output)
        if self.session is not None:
            self.session.save()
        return result

    def _to_call(self, tc: dict) -> "object":
        from .types import ToolCall
        call_id = tc.get("id") or f"call_{uuid.uuid4().hex[:8]}"
        return ToolCall(call_id=call_id, name=tc["name"], args=tc.get("args", {}), args_error=tc.get("args_error"))

    def _from_content(self, item: ContentItem):
        from .types import ToolCall
        return ToolCall(call_id=item.data["call_id"], name=item.data["name"], args=item.data["args"],
                        args_error=item.data.get("args_error"))

    def _screen_calls(self, pending_calls: list[ContentItem], result_msg: Message) -> list[Any]:
        """Return the calls that may run; answer the others in ``result_msg``."""
        to_run: list[Any] = []
        for c in pending_calls:
            call = self._from_content(c)
            if call.args_error:
                refusal = f"The tool call {call.name} was NOT executed: {call.args_error}."
            else:
                # PreToolUse hooks can block execution before any approval logic runs.
                allowed, pre_reason = self._pre_tool_use_allowed(call)
                if not allowed:
                    refusal = (
                        f"The tool call {call.name} was blocked by a PreToolUse "
                        f"hook ({pre_reason}) and was NOT executed. The operation "
                        f"failed; no file was created or changed. You MUST tell the "
                        f"user the action was blocked and never claim it succeeded."
                    )
                    self.ctx.deny(call.call_id)
                elif not self._authorize(call):
                    refusal = (
                        f"The tool call {call.name} was denied by the approval "
                        f"hook and was NOT executed. The operation failed; no file "
                        f"was created or changed. You MUST tell the user the action "
                        f"was blocked and never claim it succeeded. Do not retry it "
                        f"or a similar command; if you need its output, ask the user "
                        f"to run it and share the result."
                    )
                else:
                    to_run.append(call)
                    continue
            self.ctx.emit("tool_result", name=call.call_id, tool=call.name, output=refusal, is_error=True)
            result_msg.add(ContentItem.tool_result(call.call_id, refusal, is_error=True))
        return to_run

    def _pre_tool_use_allowed(self, call) -> tuple[bool, str]:
        """Run PreToolUse hooks; return (allowed, reason).

        Hook commands receive the tool name/args on stdin and may print
        ``{"permissionDecision": "deny", "permissionReason": "..."}`` to block
        the call. A blocked call is treated exactly like an approval denial.
        """
        if not self.hooks.has_hooks_for("PreToolUse"):
            return True, ""
        outcomes = self.hooks.run(
            "PreToolUse",
            {"tool_name": call.name, "tool_input": call.args, "call_id": call.call_id},
        )
        for o in outcomes:
            if o.blocked:
                reason = o.reason or "blocked by PreToolUse hook"
                return False, reason
        return True, ""

    def _authorize(self, call) -> bool:
        if self.ctx.is_approved(call):
            return True
        if self.ctx.is_rejected(call):
            return False
        spec = next((t for t in all_tools() if t.name == call.name), None)
        # An unknown tool has nothing to approve: execute() reports the error.
        if spec is None or not spec.requires_approval(call.args, self.ctx):
            return True
        # Dangerous tools need human approval. When dangerously_skip_permissions
        # is set, bypass approval entirely (use with care).
        if self.dangerously_skip_permissions:
            return True
        pending = PendingToolCall(call=call, context=self.ctx)
        self.approval_callback(pending)
        if pending.decided():
            # External callback made a decision; honor it.
            return pending.was_approved()
        # No external decision -> fall back to the built-in interactive prompt
        # so dangerous tools still require a human unless explicitly skipped.
        return self._prompt_approval(pending)

    def _prompt_approval(self, pending: PendingToolCall) -> bool:
        """Built-in human approval prompt used when no external callback decides.

        Prints the dangerous tool call and asks the user at the console. Returns
        True only when the user explicitly types an affirmative answer.
        """
        call = pending.call
        print(f"\n[APPROVAL REQUIRED] dangerous tool: {call.name}")
        # Show everything: approving code or file content that was cut off
        # would mean approving something the user has not seen.
        for name, value in (call.args or {}).items():
            text = _visible(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False))
            if "\n" in text:
                print(f"   {name}:")
                print("\n".join(f"   | {line}" for line in text.split("\n")))
            else:
                print(f"   {name}: {text}")
        try:
            answer = input("   Allow this action? [y/N] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            answer = ""
        if answer in {"y", "yes"}:
            pending.approve()
            print(f"   [APPROVED] {call.name}")
            return True
        pending.reject()
        print(f"   [DENIED] {call.name}")
        return False
