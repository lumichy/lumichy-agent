"""A2A server: authentication, and no state shared between conversations."""

import asyncio
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
import httpx

from lumichy_agent.a2a import A2AClient, TaskState
from lumichy_agent.a2a.server import A2AServer, build_a2a_app
from lumichy_agent.agent import Agent
from lumichy_agent.llm import LlmProvider, LlmResponse
from lumichy_agent.memory import LongTermMemory
from lumichy_agent.types import ContentItem

URL = "http://test/"
KEYS = {"alice": "key-a", "bob": "key-b"}


class EchoProvider(LlmProvider):
    """Answers with every user message it was sent.

    "call <tool> <json args>" as the latest message calls that tool first.
    A first call containing "wait" blocks until ``release`` is set; "fail" raises.
    """

    def __init__(self):
        super().__init__("echo")
        self.requests = []
        self.waiting = asyncio.Event()
        self.release = asyncio.Event()
        self.active = self.max_active = 0

    def complete(self, request):
        raise NotImplementedError

    async def acomplete(self, request):
        self.requests.append(request)
        said = [m.text() for m in request.messages if m.role == "user"]
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(0)
            if "wait" in said[-1] and request.messages[-1].role == "user":
                self.waiting.set()
                await self.release.wait()
            if said[-1] == "fail":
                raise RuntimeError("provider is down")
        finally:
            self.active -= 1
        if request.messages[-1].role == "user" and said[-1].startswith("call "):
            _, name, args = said[-1].split(" ", 2)
            return LlmResponse(content=[], tool_calls=[{"id": "c1", "name": name, "args": json.loads(args)}])
        return LlmResponse(content=[ContentItem.text_item(" | ".join(said))])


def make_server(api_keys=KEYS, agent=None, **kwargs):
    return A2AServer(agent or Agent(EchoProvider(), name="demo"), base_url=URL, api_keys=api_keys, **kwargs)


def client(server, key=None):
    return A2AClient(URL, api_key=key, transport=httpx.ASGITransport(app=server.app))


def answer(task):
    assert task.state == TaskState.COMPLETED, task
    return task.status.message.as_text()


# ---- authentication -------------------------------------------------------

@pytest.mark.parametrize("api_keys", [None, {}, "", "  ", {"alice": ""}, {"a": "same", "b": "same"}])
def test_server_refuses_to_start_without_usable_keys(api_keys):
    with pytest.raises(ValueError):
        build_a2a_app(Agent(EchoProvider()), base_url=URL, api_keys=api_keys)


@pytest.mark.parametrize("path", ["", "message/send"])
@pytest.mark.parametrize("header", [None, "Bearer wrong", "Bearer ", "Bearer", "Basic key-a", "key-a", "Bearer \xe9"])
async def test_requests_without_a_valid_key_are_rejected(path, header):
    server = make_server()
    headers = {"Authorization": header.encode("latin-1")} if header is not None else {}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app)) as http:
        resp = await http.post(URL + path, headers=headers, json={
            "id": 1, "method": "message/send", "params": {"message": {"role": "user", "parts": [{"text": "hi"}]}},
        })
    assert resp.status_code == 401
    assert resp.headers["www-authenticate"] == "Bearer"
    assert server.agent.provider.requests == []


async def test_key_is_accepted_for_both_endpoints():
    server = make_server("key\n")
    async with client(server, "key") as c:
        assert answer(await c.send_message("hi")) == "hi"
        assert answer(await c.send_streaming("hi")) == "hi"


async def test_card_is_public_and_announces_the_key_but_not_the_prompt():
    server = make_server(agent=Agent(EchoProvider(), name="demo", system_prompt="internal instructions"))
    async with client(server) as c:
        card = await c.get_agent_card()
    assert card.securitySchemes == {"bearer": {"type": "http", "scheme": "bearer"}}
    assert card.security == [{"bearer": []}]
    assert "internal instructions" not in json.dumps(card.to_dict())


async def test_unauthenticated_mode_must_be_chosen():
    server = make_server(None, allow_unauthenticated=True)
    async with client(server) as c:
        assert answer(await c.send_message("hi")) == "hi"
        assert (await c.get_agent_card()).security is None


# ---- separate conversations ----------------------------------------------

@pytest.mark.parametrize("store_dir", [".sessions", ""])
async def test_history_stays_within_a_conversation(store_dir):
    server = make_server(agent=Agent(EchoProvider(), session_store_dir=store_dir))
    async with client(server, "key-a") as a, client(server, "key-b") as b:
        first = await a.send_message("alice-1")
        assert answer(await b.send_message("bob-1")) == "bob-1"
        # Without a contextId a new conversation starts, also for the same user.
        assert answer(await a.send_message("alice-other")) == "alice-other"
        assert answer(await a.send_message("alice-2", context_id=first.contextId)) == "alice-1 | alice-2"
        # Another user's contextId leads to a conversation of one's own.
        assert answer(await b.send_message("bob-2", context_id=first.contextId)) == "bob-2"
        assert answer(await a.send_message("alice-3", context_id=first.contextId)) == "alice-1 | alice-2 | alice-3"
    ids = {r.session_id for r in server.agent.provider.requests}
    assert len(ids) == 4 and None not in ids
    assert server.agent.ctx.messages == []


async def test_conversation_continues_after_a_restart():
    async with client(make_server(), "key-a") as c:
        first = await c.send_message("one", context_id="../../x")
    async with client(make_server(), "key-a") as c:
        assert answer(await c.send_message("two", context_id=first.contextId)) == "one | two"


async def test_concurrent_requests():
    server = make_server()
    async with client(server, "key-a") as a, client(server, "key-b") as b:
        same = await asyncio.gather(*(a.send_message(f"m{i}", context_id="c") for i in range(3)))
        assert [answer(t) for t in same] == ["m0", "m0 | m1", "m0 | m1 | m2"]
        assert server.agent.provider.max_active == 1  # one conversation: one after another
        other = await asyncio.gather(*(c.send_message(t) for c, t in [(a, "x"), (b, "y"), (a, "z")]))
        assert [answer(t) for t in other] == ["x", "y", "z"]
        assert server.agent.provider.max_active == 3


async def test_tasks_of_another_user_look_nonexistent():
    server = make_server()
    async with client(server, "key-a") as a, client(server, "key-b") as b:
        task = await a.send_message("secret")
        assert [t.id for t in await a.list_tasks()] == [task.id]
        assert await b.list_tasks() == []
        assert await b.list_tasks(context_id=task.contextId) == []
        for call in (
            b.get_task(task.id), b.cancel_task(task.id),
            b.send_message("hi", task_id=task.id), b.send_streaming("hi", task_id=task.id),
        ):
            with pytest.raises(httpx.HTTPStatusError) as e:
                await call
            assert e.value.response.status_code == 404
        assert len((await a.get_task(task.id)).history) == 2


async def test_long_term_memory_is_per_user(tmp_path):
    memory = LongTermMemory(str(tmp_path / "mem.json"))
    memory.add("owner", "the owner likes green")
    server = make_server(agent=Agent(EchoProvider(), long_term=memory))
    async with client(server, "key-a") as a, client(server, "key-b") as b:
        await a.send_message('call remember {"key": "color", "value": "alice likes red"}')
        await b.send_message("what does alice likes")
        system = server.agent.provider.requests[-1].messages[0].text()
        assert "alice likes red" not in system and "owner likes" not in system
        task = await b.send_message('call recall {"query": "alice likes"}')
        assert task.state == TaskState.COMPLETED
        output = server.agent.provider.requests[-1].messages[-1].content[0].data["output"]
        assert output == "No relevant memories found."
        # Alice still has it in a new conversation.
        await a.send_message("what does alice likes")
        assert "alice likes red" in server.agent.provider.requests[-1].messages[0].text()
    assert "color" not in memory._data


async def test_sub_agents_do_not_carry_history_over():
    child = Agent(EchoProvider(), name="helper", description="helps")
    server = make_server(agent=Agent(EchoProvider(), sub_agents=[child], orchestrator=True))
    async with client(server, "key-a") as a, client(server, "key-b") as b:
        await a.send_message('call delegate_to_helper {"task": "from alice"}')
        await b.send_message('call delegate_to_helper {"task": "from bob"}')
    said = [[m.text() for m in r.messages if m.role == "user"] for r in child.provider.requests]
    assert said == [["from alice"], ["from bob"]]


async def test_mcp_connections_survive_concurrent_conversations(tmp_path):
    pytest.importorskip("mcp")
    script = Path(__file__).parents[1] / "examples" / "_mcp_weather_server.py"
    config = tmp_path / "mcp.json"
    config.write_text(json.dumps({"mcpServers": {"weather": {
        "command": sys.executable, "args": [str(script)], "autoApprove": ["weather"],
    }}}), encoding="utf-8")
    server = make_server(agent=Agent(EchoProvider(), mcp_config=str(config)))
    async with client(server, "key-a") as a, client(server, "key-b") as b:
        # Alice is connected and still thinking while Bob's run would connect,
        # finish and disconnect; her tool call must not use his closed connection.
        first = asyncio.create_task(a.send_message('call weather {"city": "Tokyo wait"}'))
        await asyncio.wait_for(server.agent.provider.waiting.wait(), 20)
        second = asyncio.create_task(b.send_message('call weather {"city": "Tokyo"}'))
        await asyncio.wait({second}, timeout=3)
        server.agent.provider.release.set()
        await asyncio.gather(first, second)
    outputs = [r.messages[-1].content[0].data["output"] for r in server.agent.provider.requests
               if r.messages[-1].role == "tool"]
    assert len(outputs) == 2 and all("Tokyo" in o and "rror" not in o for o in outputs), outputs


# ---- cancel and failure ---------------------------------------------------

async def test_cancel_ends_the_waiting_request_and_the_conversation_goes_on():
    server = make_server()
    async with client(server, "key-a") as a:
        sending = asyncio.create_task(a.send_message("wait", context_id="c"))
        await asyncio.wait_for(server.agent.provider.waiting.wait(), 5)
        [running] = await a.list_tasks()
        with pytest.raises(httpx.HTTPStatusError) as e:
            await a.send_message("more", task_id=running.id)
        assert e.value.response.status_code == 409
        assert (await a.cancel_task(running.id)).state == TaskState.CANCELED
        assert (await asyncio.wait_for(sending, 5)).state == TaskState.CANCELED
        assert answer(await a.send_message("next", context_id="c")) == "wait | next"
    assert server._running_tasks == {}


async def test_stream_delivers_the_result_even_when_the_task_ends_first():
    server = make_server()
    task, message = server._accept({"message": {"role": "user", "parts": [{"text": "hi"}]}}, "alice")
    states = []
    async for line in server._stream(task, message):
        event = json.loads(line[len("data:"):])
        states.append((event.get("task") or event["statusUpdate"])["status"]["state"])
        await asyncio.sleep(0.1)  # a slow reader: the task finishes meanwhile
    assert states == ["working", "working", "completed"]


async def test_failed_task_is_reported_and_can_be_followed_up():
    server = make_server()
    async with client(server, "key-a") as a:
        task = await a.send_message("fail")
        assert task.state == TaskState.FAILED
        assert answer(await a.send_message("again", task_id=task.id)) == "fail | again"
