"""研究工作台的本地持久化与审计报告导出。"""

from __future__ import annotations

import html
import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional

from .llm import split_sources

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = ROOT / "data" / "workbench.db"

DEMO_PROJECT_NAME = "示例：论文摘要核查"
DEMO_SESSION_TITLE = "示例：减肥干预研究"
DEMO_SOURCES = (
    "研究纳入 120 名受试者，干预组 60 人、对照组 60 人。"
    "8 周后干预组体重平均下降 2.1 kg，对照组下降 0.3 kg。未报告不良事件。\n\n"
    "作者结论：该饮食干预能显著减轻体重。"
)
DEMO_QUESTION = "这项研究说明了什么？请区分有数据支持的结论、作者推断和需要进一步验证的问题。"
DEMO_ANSWER = (
    "研究显示，8 周后干预组体重平均下降 2.1 kg，对照组下降 0.3 kg，"
    "组间差异约 1.8 kg [S1]。作者据此认为该饮食干预能显著减轻体重 [S2]。"
    "但资料没有报告统计学检验，“显著”是否具有统计意义无法确认；"
    "样本仅 120 人、随访 8 周，也不能证明长期有效或可推广。"
)
DEMO_RESULT = {
    "answer": DEMO_ANSWER,
    "claims": [
        {
            "text": "8 周后干预组体重平均下降 2.1 kg，对照组下降 0.3 kg。",
            "support": "source",
            "source_ids": ["S1"],
            "confidence": 0.95,
            "audit": "supported",
            "audit_reason": "资料原文直接给出。",
        },
        {
            "text": "作者认为该饮食干预能显著减轻体重。",
            "support": "source",
            "source_ids": ["S2"],
            "confidence": 0.9,
            "audit": "supported",
            "audit_reason": "与作者结论一致。",
        },
        {
            "text": "资料没有报告统计学检验，因此“显著”的统计意义无法确认。",
            "support": "inference",
            "source_ids": [],
            "confidence": 0.75,
            "audit": "uncertain",
            "audit_reason": "资料未提及检验方法，属于基于缺失信息的推断。",
        },
        {
            "text": "该干预的长期效果尚不能确定。",
            "support": "unverified",
            "source_ids": [],
            "confidence": 0.55,
            "audit": "uncertain",
            "audit_reason": "随访仅 8 周，资料没有长期数据。",
        },
    ],
    "open_questions": [
        "组间 1.8 kg 差异是否达到统计学显著？",
        "8 周之后体重变化是否维持？",
        "研究是否预先注册，是否存在选择性报告？",
    ],
    "meta": {
        "model": "示例",
        "audit": "ok",
        "mock": True,
        "sources_count": 2,
        "overall_confidence": 0.7,
    },
}


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class WorkbenchStore:
    def __init__(self, path: Optional[Path] = None) -> None:
        configured = os.environ.get("WORKBENCH_DB", "").strip()
        self.path = Path(path or configured or DEFAULT_DB_PATH)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=5)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    @contextmanager
    def _transaction(self):
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _init_schema(self) -> None:
        with self._transaction() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                    title TEXT NOT NULL,
                    sources TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    result_json TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_sessions_project ON sessions(project_id);
                CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
                """
            )

    @staticmethod
    def _id() -> str:
        return uuid.uuid4().hex[:12]

    def create_project(self, name: str) -> dict:
        name = name.strip()
        if not name:
            raise ValueError("项目名称不能为空")
        project_id = self._id()
        now = _now()
        with self._transaction() as connection:
            connection.execute(
                "INSERT INTO projects(id, name, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (project_id, name[:100], now, now),
            )
        return {"id": project_id, "name": name[:100], "created_at": now, "updated_at": now}

    def create_session(self, project_id: str, title: str, sources: str = "") -> dict:
        title = title.strip() or "未命名研究"
        now = _now()
        session_id = self._id()
        with self._transaction() as connection:
            if not connection.execute(
                "SELECT 1 FROM projects WHERE id = ?", (project_id,)
            ).fetchone():
                raise ValueError("项目不存在")
            connection.execute(
                "INSERT INTO sessions(id, project_id, title, sources, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (session_id, project_id, title[:120], sources[:500000], now, now),
            )
            connection.execute(
                "UPDATE projects SET updated_at = ? WHERE id = ?", (now, project_id)
            )
        return self.get_session(session_id)

    def ensure_default(self) -> str:
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT id FROM sessions ORDER BY updated_at DESC LIMIT 1"
            ).fetchone()
            if row:
                return row["id"]
        project = self.create_project("我的研究项目")
        session = self.create_session(project["id"], "首个研究", "")
        return session["id"]

    def ensure_demo(self) -> dict:
        project_id = None
        session_id = None
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT id FROM projects WHERE name = ? ORDER BY updated_at DESC LIMIT 1",
                (DEMO_PROJECT_NAME,),
            ).fetchone()
            if row:
                project_id = row["id"]
                session = connection.execute(
                    "SELECT id FROM sessions WHERE project_id = ? "
                    "ORDER BY updated_at DESC LIMIT 1",
                    (project_id,),
                ).fetchone()
                if session:
                    session_id = session["id"]
        if session_id:
            return self.get_session(session_id)
        if project_id is None:
            project_id = self.create_project(DEMO_PROJECT_NAME)["id"]
        session = self.create_session(project_id, DEMO_SESSION_TITLE, DEMO_SOURCES)
        self.append_message(session["id"], "user", DEMO_QUESTION)
        self.append_message(session["id"], "assistant", DEMO_ANSWER, DEMO_RESULT)
        return self.get_session(session["id"])

    def list_workbench(self) -> dict:
        current_session_id = self.ensure_default()
        with self._transaction() as connection:
            projects = [dict(row) for row in connection.execute(
                "SELECT id, name, created_at, updated_at FROM projects ORDER BY updated_at DESC"
            )]
            sessions = [dict(row) for row in connection.execute(
                "SELECT s.id, s.project_id, s.title, s.created_at, s.updated_at, "
                "COUNT(m.id) AS message_count FROM sessions s "
                "LEFT JOIN messages m ON m.session_id = s.id "
                "GROUP BY s.id ORDER BY s.updated_at DESC"
            )]
        for project in projects:
            project["sessions"] = [
                session for session in sessions if session["project_id"] == project["id"]
            ]
        return {"projects": projects, "current_session_id": current_session_id}

    def get_session(self, session_id: str) -> dict:
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT s.*, p.name AS project_name FROM sessions s "
                "JOIN projects p ON p.id = s.project_id WHERE s.id = ?",
                (session_id,),
            ).fetchone()
            if not row:
                raise ValueError("研究会话不存在")
            messages = []
            for message in connection.execute(
                "SELECT id, role, content, result_json, created_at FROM messages "
                "WHERE session_id = ? ORDER BY id",
                (session_id,),
            ):
                result = json.loads(message["result_json"]) if message["result_json"] else None
                messages.append(
                    {
                        "id": message["id"],
                        "role": message["role"],
                        "content": message["content"],
                        "result": result,
                        "created_at": message["created_at"],
                    }
                )
        return {**dict(row), "messages": messages}

    def update_session(
        self, session_id: str, title: Optional[str] = None, sources: Optional[str] = None
    ) -> dict:
        current = self.get_session(session_id)
        new_title = current["title"] if title is None else (title.strip() or "未命名研究")
        new_sources = current["sources"] if sources is None else sources[:500000]
        now = _now()
        with self._transaction() as connection:
            connection.execute(
                "UPDATE sessions SET title = ?, sources = ?, updated_at = ? WHERE id = ?",
                (new_title[:120], new_sources, now, session_id),
            )
        return self.get_session(session_id)

    def append_message(
        self, session_id: str, role: str, content: str, result: Optional[dict] = None
    ) -> dict:
        if role not in ("user", "assistant"):
            raise ValueError("消息角色非法")
        now = _now()
        result_json = json.dumps(result, ensure_ascii=False) if result is not None else None
        with self._transaction() as connection:
            if not connection.execute(
                "SELECT 1 FROM sessions WHERE id = ?", (session_id,)
            ).fetchone():
                raise ValueError("研究会话不存在")
            cursor = connection.execute(
                "INSERT INTO messages(session_id, role, content, result_json, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (session_id, role, content[:20000], result_json, now),
            )
            connection.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id)
            )
            message_id = cursor.lastrowid
        return {
            "id": message_id,
            "session_id": session_id,
            "role": role,
            "content": content,
            "result": result,
            "created_at": now,
        }


def render_audit_report(session: dict) -> str:
    sources = split_sources(session.get("sources", ""), max_sources=50, max_chars=20000)
    messages = session.get("messages", [])
    assistants = [message for message in messages if message["role"] == "assistant"]
    totals = {"source": 0, "inference": 0, "unverified": 0}
    for message in assistants:
        result = message.get("result") or {}
        for claim in result.get("claims", []):
            support = claim.get("support")
            if support in totals:
                totals[support] += 1

    esc = html.escape
    source_html = "".join(
        f'<section class="source"><b>[{esc(source["id"])}]</b><p>{esc(source["text"])}</p></section>'
        for source in sources
    ) or '<p class="muted">本次研究没有附加资料。</p>'

    turns = []
    current_user = None
    for message in messages:
        if message["role"] == "user":
            current_user = message["content"]
            continue
        result = message.get("result") or {}
        claims = result.get("claims", [])
        claim_html = "".join(
            "<tr>"
            f'<td>{esc(str(claim.get("text", "")))}</td>'
            f'<td>{esc(str(claim.get("support", "")))}</td>'
            f'<td>{esc(str(claim.get("audit", "")))}</td>'
            f'<td>{round(float(claim.get("confidence", 0)) * 100)}%</td>'
            f'<td>{esc(", ".join(claim.get("source_ids", [])))}</td>'
            "</tr>"
            for claim in claims
        )
        questions = "".join(
            f"<li>{esc(str(question))}</li>" for question in result.get("open_questions", [])
        ) or "<li>无</li>"
        turns.append(
            '<section class="turn">'
            f'<h2>研究问题</h2><p class="question">{esc(current_user or "（未记录问题）")}</p>'
            f'<h3>模型回答</h3><p class="answer">{esc(str(result.get("answer", message["content"])))}</p>'
            '<table><thead><tr><th>断言</th><th>支持类型</th><th>核查</th><th>置信度</th><th>来源</th></tr></thead>'
            f"<tbody>{claim_html}</tbody></table>"
            f"<h3>待验证问题</h3><ul>{questions}</ul></section>"
        )
        current_user = None

    body = "".join(turns) or '<p class="muted">本次研究还没有对话。</p>'
    generated = _now()
    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{esc(session['title'])} · 研究审计报告</title>
<style>
body{{max-width:1040px;margin:0 auto;padding:36px 28px;background:#f6f8fc;color:#172033;font:14px/1.7 "Segoe UI","Microsoft YaHei",sans-serif}}
h1{{margin:0 0 6px;font-size:28px}}h2{{font-size:17px;margin-top:26px}}h3{{font-size:14px;margin-top:18px}}
.meta,.muted{{color:#62708a}}.summary{{display:flex;gap:10px;margin:18px 0}}.summary div{{background:#fff;border:1px solid #e3e9f3;border-radius:9px;padding:10px 16px}}
.source,.turn{{background:#fff;border:1px solid #e3e9f3;border-radius:10px;padding:14px 16px;margin:10px 0}}
.question{{border-left:3px solid #0e7490;padding-left:10px}}.answer{{white-space:pre-wrap}}
table{{width:100%;border-collapse:collapse;font-size:12px}}th,td{{padding:8px;border:1px solid #e3e9f3;text-align:left;vertical-align:top}}th{{background:#eef3fa}}
footer{{margin-top:24px;color:#62708a;font-size:11px}}@media print{{body{{background:#fff;padding:12px}}.turn,.source{{break-inside:avoid}}}}
</style></head><body>
<h1>{esc(session['title'])}</h1>
<div class="meta">项目：{esc(session['project_name'])} · 生成时间：{esc(generated)}</div>
<div class="summary"><div>有来源 <b>{totals['source']}</b></div><div>推断 <b>{totals['inference']}</b></div><div>未验证 <b>{totals['unverified']}</b></div></div>
<h2>研究资料</h2>{source_html}
{body}
<footer>本报告记录模型输出与自动核查结果，不代表人工事实认证。有来源仅表示与所附资料相符，仍需研究者复核原始文献。</footer>
</body></html>"""
