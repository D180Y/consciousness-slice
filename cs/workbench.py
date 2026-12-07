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


MAX_DOCUMENT_CHUNKS = 2000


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
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                    name TEXT NOT NULL,
                    kind TEXT NOT NULL DEFAULT '',
                    pages INTEGER NOT NULL DEFAULT 0,
                    chars INTEGER NOT NULL DEFAULT 0,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS document_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    ordinal INTEGER NOT NULL,
                    page INTEGER,
                    text TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS session_documents (
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (session_id, document_id)
                );
                CREATE TABLE IF NOT EXISTS self_loss_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    kind TEXT NOT NULL CHECK(kind IN ('hit', 'appeal')),
                    question TEXT NOT NULL,
                    matched_question TEXT NOT NULL DEFAULT '',
                    similarity REAL NOT NULL DEFAULT 0,
                    saved_model_calls INTEGER NOT NULL DEFAULT 0,
                    saved_chars INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS context_loss_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    history_trimmed INTEGER NOT NULL DEFAULT 0,
                    history_deduped INTEGER NOT NULL DEFAULT 0,
                    source_deduped INTEGER NOT NULL DEFAULT 0,
                    saved_chars INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_sessions_project ON sessions(project_id);
                CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
                CREATE INDEX IF NOT EXISTS idx_documents_project ON documents(project_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_document ON document_chunks(document_id, ordinal);
                CREATE INDEX IF NOT EXISTS idx_self_loss_session ON self_loss_events(session_id, id);
                """
            )
            columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(context_loss_events)")
            }
            if "sentence_deduped" not in columns:
                connection.execute(
                    "ALTER TABLE context_loss_events ADD COLUMN "
                    "sentence_deduped INTEGER NOT NULL DEFAULT 0"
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
            documents = [
                dict(document)
                for document in connection.execute(
                    "SELECT d.id, d.name, d.kind, d.pages, d.chars, d.chunk_count, "
                    "sd.created_at AS mounted_at FROM session_documents sd "
                    "JOIN documents d ON d.id = sd.document_id "
                    "WHERE sd.session_id = ? ORDER BY sd.created_at, d.name",
                    (session_id,),
                )
            ]
        return {**dict(row), "messages": messages, "documents": documents}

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

    # --- 项目资料库 -------------------------------------------------------
    def create_document(
        self, project_id: str, name: str, kind: str, chunks: list
    ) -> dict:
        """保存一份文档及其分块；chunk 形如 {"text": str, "page": int|None}。"""
        name = (name or "").strip() or "未命名文档"
        cleaned = []
        pages = set()
        for chunk in list(chunks or [])[:MAX_DOCUMENT_CHUNKS]:
            if not isinstance(chunk, dict):
                continue
            text = str(chunk.get("text", "")).strip()
            if not text:
                continue
            page = chunk.get("page")
            try:
                page = int(page) if page is not None else None
            except (TypeError, ValueError):
                page = None
            if page is not None:
                pages.add(page)
            cleaned.append((page, text))
        if not cleaned:
            raise ValueError("文档里没有可提取的文字")
        document_id = self._id()
        now = _now()
        chars = sum(len(text) for _, text in cleaned)
        page_count = max(pages) if pages else 0
        with self._transaction() as connection:
            if not connection.execute(
                "SELECT 1 FROM projects WHERE id = ?", (project_id,)
            ).fetchone():
                raise ValueError("项目不存在")
            connection.execute(
                "INSERT INTO documents(id, project_id, name, kind, pages, chars, "
                "chunk_count, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    document_id,
                    project_id,
                    name[:200],
                    (kind or "")[:20],
                    page_count,
                    chars,
                    len(cleaned),
                    now,
                ),
            )
            connection.executemany(
                "INSERT INTO document_chunks(document_id, ordinal, page, text) "
                "VALUES (?, ?, ?, ?)",
                [
                    (document_id, index, page, text)
                    for index, (page, text) in enumerate(cleaned)
                ],
            )
            connection.execute(
                "UPDATE projects SET updated_at = ? WHERE id = ?", (now, project_id)
            )
        return self.get_document(document_id)

    def get_document(self, document_id: str) -> dict:
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT id, project_id, name, kind, pages, chars, chunk_count, created_at "
                "FROM documents WHERE id = ?",
                (document_id,),
            ).fetchone()
            if not row:
                raise ValueError("文档不存在")
            chunks = [
                {"page": chunk["page"], "text": chunk["text"]}
                for chunk in connection.execute(
                    "SELECT page, text FROM document_chunks WHERE document_id = ? "
                    "ORDER BY ordinal",
                    (document_id,),
                )
            ]
        return {**dict(row), "chunks": chunks}

    def list_documents(self, project_id: str) -> list:
        with self._transaction() as connection:
            rows = connection.execute(
                "SELECT id, project_id, name, kind, pages, chars, chunk_count, created_at "
                "FROM documents WHERE project_id = ? ORDER BY created_at DESC, rowid DESC",
                (project_id,),
            )
            return [dict(row) for row in rows]

    def project_chunk_texts(self, project_id: str) -> list:
        """返回项目内所有文档分块文本，用于导入时统计重复比例。"""
        with self._transaction() as connection:
            rows = connection.execute(
                "SELECT dc.text FROM documents d "
                "JOIN document_chunks dc ON dc.document_id = d.id "
                "WHERE d.project_id = ? ORDER BY d.created_at, dc.ordinal",
                (project_id,),
            )
            return [row["text"] for row in rows]

    def mount_document(self, session_id: str, document_id: str) -> dict:
        now = _now()
        with self._transaction() as connection:
            session = connection.execute(
                "SELECT project_id FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
            if not session:
                raise ValueError("研究会话不存在")
            document = connection.execute(
                "SELECT project_id FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
            if not document:
                raise ValueError("文档不存在")
            if document["project_id"] != session["project_id"]:
                raise ValueError("该文档不属于当前项目")
            connection.execute(
                "INSERT OR IGNORE INTO session_documents(session_id, document_id, created_at) "
                "VALUES (?, ?, ?)",
                (session_id, document_id, now),
            )
            connection.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id)
            )
        return self.get_document(document_id)

    def unmount_document(self, session_id: str, document_id: str) -> None:
        with self._transaction() as connection:
            connection.execute(
                "DELETE FROM session_documents WHERE session_id = ? AND document_id = ?",
                (session_id, document_id),
            )
            connection.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?", (_now(), session_id)
            )

    def session_attached_sources(self, session_id: str) -> list:
        """返回会话已挂载文档的分块，附带文件名与页码，供聊天上下文使用。"""
        with self._transaction() as connection:
            rows = connection.execute(
                "SELECT dc.text, dc.page, d.name AS document, d.id AS document_id "
                "FROM session_documents sd "
                "JOIN documents d ON d.id = sd.document_id "
                "JOIN document_chunks dc ON dc.document_id = d.id "
                "WHERE sd.session_id = ? ORDER BY sd.created_at, d.name, dc.ordinal",
                (session_id,),
            )
            return [
                {
                    "text": row["text"],
                    "page": row["page"],
                    "document": row["document"],
                    "document_id": row["document_id"],
                }
                for row in rows
            ]

    # --- 自流失事件 -------------------------------------------------------
    def recent_turns(self, session_id: str, limit: int = 50) -> list:
        """按时间顺序返回最近的问答对，供重复提问检测使用。"""
        limit = max(1, limit)
        with self._transaction() as connection:
            rows = list(
                connection.execute(
                    "SELECT id, role, content, result_json, created_at FROM messages "
                    "WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                    (session_id, limit * 4),
                )
            )
        rows.reverse()
        turns = []
        pending = None
        for row in rows:
            if row["role"] == "user":
                pending = row
            elif row["role"] == "assistant" and pending is not None:
                result = (
                    json.loads(row["result_json"]) if row["result_json"] else None
                )
                turns.append(
                    {
                        "question": pending["content"],
                        "question_id": pending["id"],
                        "created_at": pending["created_at"],
                        "answer": row["content"],
                        "answer_id": row["id"],
                        "result": result,
                    }
                )
                pending = None
        return turns[-limit:]

    def record_self_loss_event(
        self,
        session_id: str,
        kind: str,
        question: str,
        matched_question: str = "",
        similarity: float = 0.0,
        saved_model_calls: int = 0,
        saved_chars: int = 0,
    ) -> dict:
        if kind not in ("hit", "appeal"):
            raise ValueError("自流失事件类型非法")
        now = _now()
        with self._transaction() as connection:
            if not connection.execute(
                "SELECT 1 FROM sessions WHERE id = ?", (session_id,)
            ).fetchone():
                raise ValueError("研究会话不存在")
            cursor = connection.execute(
                "INSERT INTO self_loss_events(session_id, kind, question, "
                "matched_question, similarity, saved_model_calls, saved_chars, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    session_id,
                    kind,
                    (question or "")[:6000],
                    (matched_question or "")[:6000],
                    float(similarity),
                    int(saved_model_calls),
                    int(saved_chars),
                    now,
                ),
            )
            event_id = cursor.lastrowid
        return {
            "id": event_id,
            "session_id": session_id,
            "kind": kind,
            "saved_model_calls": int(saved_model_calls),
            "saved_chars": int(saved_chars),
            "created_at": now,
        }

    def self_loss_stats(self, session_id: str) -> dict:
        with self._transaction() as connection:
            if not connection.execute(
                "SELECT 1 FROM sessions WHERE id = ?", (session_id,)
            ).fetchone():
                raise ValueError("研究会话不存在")
            row = connection.execute(
                "SELECT "
                "COALESCE(SUM(CASE WHEN kind = 'hit' THEN 1 ELSE 0 END), 0) AS hits, "
                "COALESCE(SUM(CASE WHEN kind = 'appeal' THEN 1 ELSE 0 END), 0) AS appeals, "
                "COALESCE(SUM(saved_model_calls), 0) AS saved_model_calls, "
                "COALESCE(SUM(saved_chars), 0) AS saved_chars "
                "FROM self_loss_events WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        hits = int(row["hits"])
        appeals = int(row["appeals"])
        return {
            "session_id": session_id,
            "hits": hits,
            "appeals": appeals,
            "saved_model_calls": int(row["saved_model_calls"]),
            "saved_chars": int(row["saved_chars"]),
            "false_kill_rate": round(appeals / hits, 3) if hits else 0.0,
        }

    def record_context_loss_event(
        self,
        session_id: str,
        history_trimmed: int = 0,
        history_deduped: int = 0,
        source_deduped: int = 0,
        sentence_deduped: int = 0,
        saved_chars: int = 0,
    ) -> dict:
        now = _now()
        with self._transaction() as connection:
            if not connection.execute(
                "SELECT 1 FROM sessions WHERE id = ?", (session_id,)
            ).fetchone():
                raise ValueError("研究会话不存在")
            cursor = connection.execute(
                "INSERT INTO context_loss_events(session_id, history_trimmed, "
                "history_deduped, source_deduped, sentence_deduped, saved_chars, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    session_id,
                    int(history_trimmed),
                    int(history_deduped),
                    int(source_deduped),
                    int(sentence_deduped),
                    int(saved_chars),
                    now,
                ),
            )
            event_id = cursor.lastrowid
        return {
            "id": event_id,
            "session_id": session_id,
            "history_trimmed": int(history_trimmed),
            "history_deduped": int(history_deduped),
            "source_deduped": int(source_deduped),
            "sentence_deduped": int(sentence_deduped),
            "saved_chars": int(saved_chars),
            "created_at": now,
        }

    def context_loss_stats(self, session_id: str) -> dict:
        with self._transaction() as connection:
            if not connection.execute(
                "SELECT 1 FROM sessions WHERE id = ?", (session_id,)
            ).fetchone():
                raise ValueError("研究会话不存在")
            row = connection.execute(
                "SELECT COUNT(*) AS events, "
                "COALESCE(SUM(history_trimmed), 0) AS history_trimmed, "
                "COALESCE(SUM(history_deduped), 0) AS history_deduped, "
                "COALESCE(SUM(source_deduped), 0) AS source_deduped, "
                "COALESCE(SUM(sentence_deduped), 0) AS sentence_deduped, "
                "COALESCE(SUM(saved_chars), 0) AS saved_chars "
                "FROM context_loss_events WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        return {
            "session_id": session_id,
            "events": int(row["events"]),
            "history_trimmed": int(row["history_trimmed"]),
            "history_deduped": int(row["history_deduped"]),
            "source_deduped": int(row["source_deduped"]),
            "sentence_deduped": int(row["sentence_deduped"]),
            "saved_chars": int(row["saved_chars"]),
        }


def render_audit_report(session: dict, attached_sources: Optional[list] = None) -> str:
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

    document_html = "".join(
        '<section class="source"><b>{}</b><p>{}</p></section>'.format(
            esc(
                f'{item.get("document") or "资料库文档"}'
                + (f' · 第 {item["page"]} 页' if item.get("page") else "")
            ),
            esc(str(item.get("text", ""))),
        )
        for item in (attached_sources or [])
    )
    if document_html:
        document_html = (
            '<h2>资料库文档</h2><div class="muted">按页保存，可跨会话复用。</div>'
            + document_html
        )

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
{document_html}
{body}
<footer>本报告记录模型输出与自动核查结果，不代表人工事实认证。有来源仅表示与所附资料相符，仍需研究者复核原始文献。</footer>
</body></html>"""
