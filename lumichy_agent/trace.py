"""トレース機能（監査用の実行記録）。

1回の :class:`Agent` 実行全体を一意な ``trace_id`` で識別し、各状態遷移や
ツール呼び出しを :class:`TraceEvent` として蓄積する。結果は JSON として
出力でき、事後監査（audit）や可視化ツールに渡すことができる。

階層型マルチエージェント（``delegate_to_*``）で子エージェントが実行された
場合、子は親の ``trace_id`` を ``parent_trace_id`` として受け継ぐことで、
分散トレースのように親子の実行を関連付けて追跡できる。
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass
from typing import Any, Optional


@dataclass
class TraceEvent:
    """監査可能な1件のトレース記録。

    Attributes:
        id: このイベントを一意に識別するID。
        trace_id: 属する実行全体のトレースID。
        parent_trace_id: 親トレースID（子エージェント実行時のみ設定）。
        span_id: 処理単位（スパン）のID。ツール呼び出しごとに割り当てる。
        kind: イベント種別（think / tool_call / tool_result / final など）。
        name: ツール名や遷移名（なければ None）。
        input: 入力（ツール引数など）。
        output: 出力（ツール結果など）。
        duration_ms: 処理にかかった時間（ミリ秒）。
        timestamp: 発生時刻（Unixエポック秒）。
        agent_name: エージェント名（階層識別用。なければ None）。
        error: エラー情報（なければ None）。
    """

    id: str
    trace_id: str
    span_id: str
    kind: str
    timestamp: float
    parent_trace_id: Optional[str] = None
    name: Optional[str] = None
    input: Any = None
    output: Any = None
    duration_ms: float = 0.0
    agent_name: Optional[str] = None
    error: Optional[str] = None


class AgentTrace:
    """1回のAgent実行のトレースを蓄積し、JSONへシリアライズする。

    ``record()`` でイベントを追加し、``to_dict()`` / ``to_json()`` /
    ``save()`` で監査用に出力する。ツール呼び出しは ``span_begin()`` /
    ``span_end()`` で開始・完了を対にして記録できる（``duration_ms`` の
    算出に使用）。

    Args:
        trace_id: この実行のトレースID。省略時は自動生成。
        parent_trace_id: 親トレースID。子エージェント実行時のみ指定。
        agent_name: この実行を行ったエージェント名。
    """

    def __init__(
        self,
        trace_id: Optional[str] = None,
        parent_trace_id: Optional[str] = None,
        agent_name: Optional[str] = None,
    ) -> None:
        self.trace_id = trace_id or uuid.uuid4().hex
        self.parent_trace_id = parent_trace_id
        self.agent_name = agent_name
        self.started_at = time.time()
        # span_id ごとの開始時刻（span_end で経過時間を計算するため）
        self._span_starts: dict[str, float] = {}
        self.events: list[TraceEvent] = []

    # ------------------------------------------------------------------
    # 記録
    # ------------------------------------------------------------------
    def record(
        self,
        kind: str,
        *,
        span_id: Optional[str] = None,
        name: Optional[str] = None,
        input: Any = None,
        output: Any = None,
        duration_ms: float = 0.0,
        error: Optional[str] = None,
    ) -> TraceEvent:
        """1件のイベントを記録して返す。

        Args:
            kind: イベント種別（think / tool_call / tool_result / final など）。
            span_id: 処理単位ID。省略時は自動生成。
            name: ツール名など。
            input: 入力（ツール引数など）。
            output: 出力（ツール結果など）。
            duration_ms: 処理時間（ミリ秒）。
            error: エラー情報。
        """
        ev = TraceEvent(
            id=uuid.uuid4().hex,
            trace_id=self.trace_id,
            parent_trace_id=self.parent_trace_id,
            span_id=span_id or uuid.uuid4().hex,
            kind=kind,
            timestamp=time.time(),
            name=name,
            input=input,
            output=output,
            duration_ms=duration_ms,
            agent_name=self.agent_name,
            error=error,
        )
        self.events.append(ev)
        return ev

    def span_begin(
        self,
        *,
        span_id: str,
        name: Optional[str] = None,
        input: Any = None,
    ) -> None:
        """処理（スパン）の開始を記録する。

        ``span_end()`` と対で使い、経過時間を自動計算する。開始時に
        ``tool_call`` イベントを記録する。

        Args:
            span_id: 処理単位ID（ツール呼び出しIDなど）。
            name: ツール名など。
            input: 入力（ツール引数など）。
        """
        self._span_starts[span_id] = time.time()
        self.record("tool_call", span_id=span_id, name=name, input=input)

    def span_end(
        self,
        *,
        span_id: str,
        output: Any = None,
        error: Optional[str] = None,
        name: Optional[str] = None,
    ) -> None:
        """処理（スパン）の完了を記録する。

        開始時に記録した ``tool_call`` に対応する ``tool_result`` イベントを
        追加し、``duration_ms`` を開始時刻との差で算出する。

        Args:
            span_id: ``span_begin()`` で指定した処理単位ID。
            output: 出力（ツール結果など）。
            error: エラー情報。
            name: ツール名（あれば記録）。
        """
        start = self._span_starts.pop(span_id, None)
        duration_ms = (time.time() - start) * 1000.0 if start is not None else 0.0
        self.record(
            "tool_result",
            span_id=span_id,
            name=name,
            output=output,
            duration_ms=duration_ms,
            error=error,
        )

    # ------------------------------------------------------------------
    # 出力
    # ------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """トレース全体をdictに変換する（JSON化の元になる）。"""
        return {
            "trace_id": self.trace_id,
            "parent_trace_id": self.parent_trace_id,
            "agent_name": self.agent_name,
            "started_at": self.started_at,
            "event_count": len(self.events),
            "events": [asdict(ev) for ev in self.events],
        }

    def to_json(self, indent: int = 2, ensure_ascii: bool = False) -> str:
        """トレース全体をJSON文字列に変換する。

        Args:
            indent: インデント幅。
            ensure_ascii: False（既定）で日本語をそのまま出力する。
        """
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=ensure_ascii)

    def save(self, path: str, *, indent: int = 2, ensure_ascii: bool = False) -> None:
        """トレースをJSONファイルとして保存する。

        Args:
            path: 保存先ファイルパス。
            indent: インデント幅。
            ensure_ascii: False（既定）で日本語をそのまま出力する。
        """
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.to_json(indent=indent, ensure_ascii=ensure_ascii))
