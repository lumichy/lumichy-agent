"""Agent Card の生成と解析。

A2A では、エージェントは自身を「Agent Card」として公開する。クライアントは
Card を読むことで、そのエージェントの名前・説明・能力（スキル）・入力/出力
モードを知り、適切に呼び出せる。

``build_agent_card`` で :class:`~lumichy_agent.Agent` から自動生成し、
``agent_card_from_url`` でリモートエージェントの Card を取得する。
"""

from __future__ import annotations

import json
from typing import Any, Optional

from .models import AgentCapabilities, AgentCard, AgentSkill


def build_agent_card(
    *,
    name: str,
    description: str,
    url: str,
    skills: Optional[list[AgentSkill]] = None,
    version: str = "1.0",
    streaming: bool = True,
    provider: Optional[dict[str, Any]] = None,
    documentation_url: Optional[str] = None,
    bearer_auth: bool = False,
) -> AgentCard:
    """Agent Card を組み立てる。

    Args:
        name: エージェント名。
        description: エージェントの用途説明。
        url: エージェントのベースURL（JSON-RPCエンドポイント）。
        skills: 公開するスキル一覧（省略時は空）。
        version: A2Aプロトコルバージョン。
        streaming: SSEストリーミング対応か。
        provider: プロバイダ情報（任意）。
        documentation_url: ドキュメントURL（任意）。
        bearer_auth: 呼び出しに Bearer トークンが必要か。
    """
    return AgentCard(
        name=name,
        description=description,
        url=url,
        version=version,
        capabilities=AgentCapabilities(streaming=streaming, pushNotifications=False),
        defaultInputModes=["text/plain"],
        defaultOutputModes=["text/plain"],
        skills=skills or [],
        provider=provider,
        documentationUrl=documentation_url,
        securitySchemes={"bearer": {"type": "http", "scheme": "bearer"}} if bearer_auth else None,
        security=[{"bearer": []}] if bearer_auth else None,
    )


def build_agent_card_from_agent(
    agent: Any,
    *,
    base_url: str,
    **kwargs: Any,
) -> AgentCard:
    """:class:`~lumichy_agent.Agent` から Agent Card を自動生成する。

    ``agent.name`` / ``agent.description`` を Card の name / description に使い、
    登録済みツールをスキルとして公開する。

    Args:
        agent: 公開対象の Agent インスタンス。
        base_url: このエージェントを公開するベースURL。
        **kwargs: :func:`build_agent_card` へ渡す追加オプション。
    """
    name = getattr(agent, "name", None) or "lumichy-agent"
    # Card は認証なしで誰でも読めるので、system_prompt で代用してはいけない。
    description = getattr(agent, "description", None) or name

    skills: list[AgentSkill] = []
    try:
        from ..tools.registry import schemas

        for s in schemas():
            params = s.get("parameters", {})
            required = params.get("required", [])
            args_desc = ", ".join(required) if required else "無し"
            skills.append(
                AgentSkill(
                    id=s["name"],
                    name=s["name"],
                    description=f"{s.get('description', '')} (引数: {args_desc})",
                    tags=["tool"],
                )
            )
    except Exception:  # noqa: BLE001 - ツール一覧取得に失敗してもCardは作れる
        pass

    return build_agent_card(
        name=name,
        description=description,
        url=base_url.rstrip("/") + "/",
        skills=skills,
        **kwargs,
    )


async def agent_card_from_url(url: str, *, timeout: float = 30.0) -> AgentCard:
    """リモートエージェントの Agent Card を取得する。

    Args:
        url: Agent Card の URL（通常は `/.well-known/agent.json`）。
        timeout: タイムアウト秒数。

    Returns:
        取得した :class:`AgentCard`。
    """
    import httpx

    headers = {"A2A-Version": "1.0"}
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.get(url, headers=headers)
        resp.raise_for_status()
        data = resp.json()
    return agent_card_from_dict(data)


def agent_card_from_dict(data: dict[str, Any]) -> AgentCard:
    """JSON dict から AgentCard を構築する。"""
    caps = data.get("capabilities", {})
    skills_data = data.get("skills", [])
    return AgentCard(
        name=data.get("name", ""),
        description=data.get("description", ""),
        url=data.get("url", ""),
        version=data.get("version", "1.0"),
        capabilities=AgentCapabilities(
            streaming=caps.get("streaming", True),
            pushNotifications=caps.get("pushNotifications", False),
            extendedAgentCard=caps.get("extendedAgentCard", False),
        ),
        defaultInputModes=data.get("defaultInputModes", ["text/plain"]),
        defaultOutputModes=data.get("defaultOutputModes", ["text/plain"]),
        skills=[
            AgentSkill(
                id=s.get("id", ""),
                name=s.get("name", ""),
                description=s.get("description", ""),
                tags=s.get("tags", []),
            )
            for s in skills_data
        ],
        provider=data.get("provider"),
        documentationUrl=data.get("documentationUrl"),
        iconUrl=data.get("iconUrl"),
        securitySchemes=data.get("securitySchemes"),
        security=data.get("security"),
    )


def save_agent_card(card: AgentCard, path: str) -> None:
    """Agent Card を JSON ファイルに保存する。"""
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(card.to_dict(), fh, indent=2, ensure_ascii=False)
