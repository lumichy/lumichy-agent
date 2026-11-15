"""Atlas agent runtime.

The runtime is an explicit state machine rather than a single ReAct loop:

    THINK -> (ACT -> OBSERVE)* -> REFLECT -> (THINK ... | FINAL)

It supports optional planning, approval callbacks for dangerous tools, memory
injection, and event streaming so callers can observe every transition.
"""

from __future__ import annotations

import asyncio
import json
import logging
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
from .skills import load_skill_catalog, resolve_skills
from .tools.registry import all_tools, execute, execute_async, register, schemas
from .types import AgentEventHandler, AgentEvent, AgentResult, ContentItem, ContentType, Message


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
        system_prompt: str = "You are Atlas, a helpful autonomous agent. Use tools when needed.",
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
    ):
        self.provider = provider
        self.ctx = context or ExecutionContext()
        self.system_prompt = system_prompt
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
            dynamic = resolve_skills(query, self.skills, self.provider)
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
            ctx_block = build_context(self.rag_store, query, top_k=5)
            if ctx_block:
                prompt += f"\n\n{ctx_block}"
        if self.verbose or self.ctx.trace_enabled:
            self.ctx.emit("system", prompt=prompt)
        return Message(role="system", content=[ContentItem.text_item(prompt)])

    def _build_request(self) -> LlmRequest:
        base = [self._system()] + self.ctx.messages
        optimized = ContextOptimizer.optimize(base, budget_tokens=10000)
        # Always read the live registry so tools registered after __init__
        # (e.g. MCP tools connected at run start) are included.
        return LlmRequest(
            messages=optimized,
            tools=schemas(),
            temperature=0.3,
            session_id=self.session_id,
        )

    def run(self, user_input: str) -> AgentResult:
        # Resume a previous session by replaying its persisted transcript.
        if self.session is not None:
            for m in self.session.messages():
                self.ctx.add_message(m)
        self.ctx.add_message(Message(role="user", content=[ContentItem.text_item(user_input)]))
        if self.verbose or self.ctx.trace_enabled:
            self.ctx.emit("user", prompt=user_input)
        if self.session:
            self.session.add(self.ctx.messages[-1])

        plan: Optional[Plan] = None
        if self.use_planning:
            plan = create_plan(self.provider, user_input)
            self.ctx.emit("plan", plan=plan.render())
            self.ctx.add_message(Message(role="system", content=[ContentItem.text_item(plan.render())]))

        state = State.THINK
        tool_calls = 0
        tokens = 0
        last_result = ""

        for _ in range(self.ctx.max_iterations):
            if state == State.THINK:
                req = self._build_request()
                resp = self.provider.complete(req)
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
                # Run the tool executions themselves in parallel when the
                # orchestrator requests it; approval/pre-tool hooks still run
                # up front (sequentially) so blocked calls never execute.
                to_run: list[Any] = []  # list of (call, denial_or_None)
                for c in pending_calls:
                    call = self._from_content(c)
                    # PreToolUse hooks can block execution before any approval
                    # logic runs.
                    allowed, pre_reason = self._pre_tool_use_allowed(call)
                    if not allowed:
                        msg = (
                            f"The tool call {call.name} was blocked by a PreToolUse "
                            f"hook ({pre_reason}) and was NOT executed. The operation "
                            f"failed; no file was created or changed. You MUST tell the "
                            f"user the action was blocked and never claim it succeeded."
                        )
                        self.ctx.emit("tool_result", name=call.call_id, output=msg, is_error=True)
                        result_msg.add(ContentItem.tool_result(call.call_id, msg, is_error=True))
                        self.ctx.deny(call.call_id)
                        continue
                    decision = self._authorize(call)
                    if not decision:
                        msg = (
                            f"The tool call {call.name} was denied by the approval "
                            f"hook and was NOT executed. The operation failed; no file "
                            f"was created or changed. You MUST tell the user the action "
                            f"was blocked and never claim it succeeded."
                        )
                        self.ctx.emit("tool_result", name=call.call_id, output=msg, is_error=True)
                        result_msg.add(ContentItem.tool_result(call.call_id, msg, is_error=True))
                        continue
                    to_run.append(call)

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
                    for res in results:
                        tool_calls += 1
                        self.ctx.emit(
                            "tool_result", name=res.call_id, output=res.output, is_error=res.is_error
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
                    final_resp = self.provider.complete(final_req)
                    tokens += final_resp.tokens_used
                    self.ctx.add_message(Message(role="assistant", content=list(final_resp.content)))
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
        # Resume a previous session by replaying its persisted transcript.
        if self.session is not None:
            for m in self.session.messages():
                self.ctx.add_message(m)
        self.ctx.add_message(Message(role="user", content=[ContentItem.text_item(user_input)]))
        if self.verbose or self.ctx.trace_enabled:
            self.ctx.emit("user", prompt=user_input)
        if self.session:
            self.session.add(self.ctx.messages[-1])

        plan: Optional[Plan] = None
        if self.use_planning:
            plan = await acreate_plan(self.provider, user_input)
            self.ctx.emit("plan", plan=plan.render())
            self.ctx.add_message(Message(role="system", content=[ContentItem.text_item(plan.render())]))

        state = State.THINK
        tool_calls = 0
        tokens = 0
        last_result = ""

        for _ in range(self.ctx.max_iterations):
            if state == State.THINK:
                req = self._build_request()
                resp = await self.provider.acomplete(req)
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
                # Approve/block up front (sequentially); only the executions run
                # concurrently when parallel mode is requested.
                to_run: list[Any] = []
                for c in pending_calls:
                    call = self._from_content(c)
                    allowed, pre_reason = self._pre_tool_use_allowed(call)
                    if not allowed:
                        msg = (
                            f"The tool call {call.name} was blocked by a PreToolUse "
                            f"hook ({pre_reason}) and was NOT executed. The operation "
                            f"failed; no file was created or changed. You MUST tell the "
                            f"user the action was blocked and never claim it succeeded."
                        )
                        self.ctx.emit("tool_result", name=call.call_id, output=msg, is_error=True)
                        result_msg.add(ContentItem.tool_result(call.call_id, msg, is_error=True))
                        self.ctx.deny(call.call_id)
                        continue
                    decision = self._authorize(call)
                    if not decision:
                        msg = (
                            f"The tool call {call.name} was denied by the approval "
                            f"hook and was NOT executed. The operation failed; no file "
                            f"was created or changed. You MUST tell the user the action "
                            f"was blocked and never claim it succeeded."
                        )
                        self.ctx.emit("tool_result", name=call.call_id, output=msg, is_error=True)
                        result_msg.add(ContentItem.tool_result(call.call_id, msg, is_error=True))
                        continue
                    to_run.append(call)

                if to_run:
                    if self.execution_mode == "parallel" and len(to_run) > 1:
                        results = await asyncio.gather(
                            *(execute_async(call, self.ctx) for call in to_run)
                        )
                    else:
                        results = [await execute_async(call, self.ctx) for call in to_run]
                    for res in results:
                        tool_calls += 1
                        self.ctx.emit(
                            "tool_result", name=res.call_id, output=res.output, is_error=res.is_error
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
                    final_resp = await self.provider.acomplete(final_req)
                    tokens += final_resp.tokens_used
                    self.ctx.add_message(Message(role="assistant", content=list(final_resp.content)))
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
        return ToolCall(call_id=call_id, name=tc["name"], args=tc.get("args", {}))

    def _from_content(self, item: ContentItem):
        from .types import ToolCall
        return ToolCall(call_id=item.data["call_id"], name=item.data["name"], args=item.data["args"])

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
        if spec and not spec.dangerous:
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
        if call.args:
            pretty = json.dumps(call.args, ensure_ascii=False)
            preview = pretty if len(pretty) <= 300 else pretty[:297] + "..."
            print(f"   args: {preview}")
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
