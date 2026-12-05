"""零依赖 HTTP 服务：提供 JSON API 与静态页面。"""

from __future__ import annotations

import argparse
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlparse

from .base import TOTAL_BITS, describe_registry
from .calibration import run_calibration
from .causal import CausalHoleAnalyzer, RELATIONS
from .constants import (
    ANOMALY_THRESHOLD,
    BREMERMANN_BIT_S_G,
    BREMERMANN_BIT_S_KG,
    HPF_LAWS,
    LANDAUER_J,
    PARADIGM_THRESHOLDS,
    REFERENCE,
    VARIABLE_WEIGHTS,
)
from .dataset import dataset_summary, load_dataset
from .dynamic_variables import demo_dynamic_field
from .engine import ROUND_SCRIPT, ConsciousnessEngine
from .hpf import HPFSystem
from .layers import BoundaryJudge, VariableExtractor
from .llm import LLMError, generate_verified_answer, status as llm_status
from .report import BUSINESS_DIR, RESEARCH_DIR, SERVICE_DIR, write_report
from .workbench import WorkbenchStore, render_audit_report

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/chat": ("chat.html", "text/html; charset=utf-8"),
    "/chat.html": ("chat.html", "text/html; charset=utf-8"),
    "/chat.css": ("chat.css", "text/css; charset=utf-8"),
    "/chat.js": ("chat.js", "application/javascript; charset=utf-8"),
}


def _meta() -> dict:
    return {
        "title": "从算力即信息流到意识切片",
        "subtitle": "认知动力学与强人工智能边界的信息物理学理论框架",
        "total_bits": TOTAL_BITS,
        "bit_table": describe_registry(),
        "constants": {
            "landauer_j": LANDAUER_J,
            "bremermann_bit_s_kg": BREMERMANN_BIT_S_KG,
            "bremermann_bit_s_g": BREMERMANN_BIT_S_G,
            "paradigm_thresholds": PARADIGM_THRESHOLDS,
            "variable_weights": VARIABLE_WEIGHTS,
            "threshold_rule": "θ(P) = clamp(0.50 − 0.20·P, 0.30, 0.55)",
        },
        "reference": REFERENCE,
        "hpf_laws": [{"code": c, "name": n, "detail": d} for c, n, d in HPF_LAWS],
        "causal_relations": list(RELATIONS),
        "scenarios": [{"id": r["id"], "name": r["name"]} for r in ROUND_SCRIPT],
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "ConsciousnessSlice/1.0"

    def log_message(self, fmt: str, *args) -> None:  # 精简日志
        print(f"[http] {self.address_string()} {fmt % args}")

    # --- 基础响应 ---------------------------------------------------------
    def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, status: int, message: str) -> None:
        self._send_json({"error": message}, status)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"JSON 解析失败：{exc}") from exc
        if not isinstance(data, dict):
            raise ValueError("请求体必须是 JSON 对象")
        return data

    def _send_static(self, filename: str, content_type: str) -> None:
        path = WEB_DIR / filename
        if not path.exists():
            self._send_error_json(HTTPStatus.NOT_FOUND, f"缺少静态文件：{filename}")
            return
        body = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    # --- GET --------------------------------------------------------------
    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in STATIC_FILES:
            filename, content_type = STATIC_FILES[path]
            self._send_static(filename, content_type)
            return
        if path == "/api/meta":
            self._send_json(_meta())
            return
        if path == "/api/hpf":
            system = HPFSystem()
            self._send_json({"conformance": system.conformance(), "status": system.status()})
            return
        if path == "/api/dataset":
            data = load_dataset()
            self._send_json({"meta": {"title": data["title"], "note": data["note"], "version": data["version"]}, "summary": dataset_summary(data["cases"])})
            return
        if path == "/api/dynamic":
            self._send_json(demo_dynamic_field())
            return
        if path == "/blind-report":
            report_path = RESEARCH_DIR / "blind_test_report.html"
            if not report_path.exists():
                self._send_error_json(
                    HTTPStatus.NOT_FOUND,
                    "尚未生成独立测试报告，请先运行 python experiments/run_blind_test.py",
                )
                return
            body = report_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/report":
            report_path = RESEARCH_DIR / "calibration_report.html"
            if not report_path.exists():
                data = load_dataset()
                result = run_calibration(data["cases"])
                write_report(data["cases"], result)
            body = report_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/label-audit":
            report_path = SERVICE_DIR / "label_audit_proposal.html"
            if not report_path.exists():
                self._send_error_json(HTTPStatus.NOT_FOUND, "尚未生成质检服务提案")
                return
            body = report_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/business-model":
            report_path = BUSINESS_DIR / "business_model.html"
            if not report_path.exists():
                self._send_error_json(HTTPStatus.NOT_FOUND, "尚未生成商业测算页")
                return
            body = report_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/api/workbench":
            self._send_json(WorkbenchStore().list_workbench())
            return
        if path == "/api/workbench/session":
            session_id = parse_qs(urlparse(self.path).query).get("id", [""])[0]
            self._send_json(WorkbenchStore().get_session(session_id))
            return
        if path == "/workbench/export":
            session_id = parse_qs(urlparse(self.path).query).get("id", [""])[0]
            session = WorkbenchStore().get_session(session_id)
            body = render_audit_report(session).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header(
                "Content-Disposition", f'inline; filename="research-audit-{session_id}.html"'
            )
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/api/llm-status":
            self._send_json(llm_status())
            return
        if path == "/api/health":
            self._send_json({"ok": True})
            return
        self._send_error_json(HTTPStatus.NOT_FOUND, f"未知路径：{path}")

    # --- POST -------------------------------------------------------------
    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            payload = self._read_json()
            if path == "/api/simulate":
                self._handle_simulate()
            elif path == "/api/calibration":
                self._handle_calibration()
            elif path == "/api/score":
                self._handle_score(payload)
            elif path == "/api/causal":
                self._handle_causal(payload)
            elif path == "/api/boundary":
                self._handle_boundary(payload)
            elif path == "/api/chat":
                self._handle_chat(payload)
            elif path == "/api/workbench/demo":
                self._send_json(WorkbenchStore().ensure_demo())
            elif path == "/api/workbench/project":
                name = str(payload.get("name", ""))
                self._send_json(WorkbenchStore().create_project(name))
            elif path == "/api/workbench/session":
                self._send_json(
                    WorkbenchStore().create_session(
                        str(payload.get("project_id", "")),
                        str(payload.get("title", "")),
                        str(payload.get("sources", "")),
                    )
                )
            elif path == "/api/workbench/session/update":
                self._send_json(
                    WorkbenchStore().update_session(
                        str(payload.get("session_id", "")),
                        title=payload.get("title"),
                        sources=payload.get("sources"),
                    )
                )
            else:
                self._send_error_json(HTTPStatus.NOT_FOUND, f"未知路径：{path}")
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
        except LLMError as exc:
            self._send_error_json(HTTPStatus.BAD_GATEWAY, str(exc))
        except Exception as exc:  # 避免服务因单次请求崩溃
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, f"内部错误：{exc}")

    def _handle_simulate(self) -> None:
        engine = ConsciousnessEngine()
        self._send_json(engine.run())

    def _handle_calibration(self) -> None:
        data = load_dataset()
        result = run_calibration(data["cases"])
        paths = write_report(data["cases"], result)
        self._send_json(
            {
                "meta": {"title": data["title"], "note": data["note"]},
                "summary": dataset_summary(data["cases"]),
                "result": result,
                "report": {"path": paths["html"], "url": "/report"},
            }
        )

    def _handle_score(self, payload: dict) -> None:
        def number(key: str) -> float:
            value = payload.get(key, 0.0)
            try:
                return float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"字段 {key} 必须是数字") from exc

        R = number("R")
        O = number("O")
        M = number("M")
        C = number("C")
        N = number("N")
        pressure = number("pressure")
        background = number("background") if "background" in payload else 0.0
        contradiction = number("contradiction") if "contradiction" in payload else 0.0
        predicted = number("predicted") if "predicted" in payload else None
        observed = number("observed") if "observed" in payload else None
        scale = number("scale") if "scale" in payload else None
        result = VariableExtractor.assess(
            R, O, M, C, N, background, contradiction, pressure,
            predicted=predicted,
            observed=observed,
            scale=scale,
        )
        self._send_json(
            {
                **result,
                "threshold": result["quality_threshold"],
                "anomaly_threshold": ANOMALY_THRESHOLD,
                "weights": VARIABLE_WEIGHTS,
            }
        )

    def _handle_causal(self, payload: dict) -> None:
        relation = str(payload.get("relation", "充要条件"))
        try:
            n_start = int(payload.get("n_start", 1))
            n_end = int(payload.get("n_end", 1))
        except (TypeError, ValueError) as exc:
            raise ValueError("起点与终点状态数必须是整数") from exc
        result = CausalHoleAnalyzer.analyze(
            relation, n_start, n_end, str(payload.get("label", ""))
        )
        result["asymmetry"] = CausalHoleAnalyzer.asymmetry_demo()
        self._send_json(result)

    def _handle_chat(self, payload: dict) -> None:
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages 不能为空")
        cleaned = []
        for message in messages[-20:]:
            if not isinstance(message, dict):
                continue
            role = message.get("role")
            content = message.get("content")
            if role not in ("user", "assistant") or not isinstance(content, str):
                continue
            if content.strip():
                cleaned.append({"role": role, "content": content[:6000]})
        if not cleaned:
            raise ValueError("messages 中没有有效的 user / assistant 内容")
        sources = payload.get("sources", "")
        if not isinstance(sources, str):
            sources = ""
        session_id = str(payload.get("session_id", "")).strip()
        store = WorkbenchStore() if session_id else None
        if store:
            session = store.get_session(session_id)
            if "sources" in payload:
                store.update_session(session_id, sources=sources)
            else:
                sources = session["sources"]
        result = generate_verified_answer(cleaned, sources[:12000])
        if store:
            store.append_message(session_id, "user", cleaned[-1]["content"])
            store.append_message(session_id, "assistant", result["answer"], result)
            result["session_id"] = session_id
        self._send_json(result)

    def _handle_boundary(self, payload: dict) -> None:
        extractable = payload.get("extractable")
        polynomial = payload.get("polynomial")
        # 手动复算，避免依赖 CognitiveState
        if extractable is None or polynomial is None:
            world = "未定"
            index = 3
            action = "信息不足，保持未定"
        elif not extractable:
            world, index = "ΩA 主观层", 0
            action = "不可计算、不可强制：主观不可强制切片停止"
        elif polynomial:
            world, index = "ΩC 认知层", 1
            action = "工程可行，P ≈ NP：正常推演"
        else:
            world, index = "ΩB 本体层", 2
            action = "必须遍历指数级搜索空间：启动计算熵增监控"
        self._send_json(
            {
                "state": world,
                "index": index,
                "action": action,
                "p_vs_np": BoundaryJudge.p_vs_np(world),
                "traversal": BoundaryJudge.traversal_bound(101) if world.startswith("ΩB") else None,
            }
        )


def serve(port: int = 8000, host: str = "127.0.0.1") -> None:
    try:
        WorkbenchStore().ensure_demo()
    except Exception as exc:  # 示例项目失败不应阻止服务启动
        print(f"[workbench] 示例项目初始化失败：{exc}")
    server = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{port}/"
    print("=" * 64)
    print("  意识切片认知引擎已启动")
    print(f"  界面: {url}")
    print(f"  API : {url}api/meta")
    print("  按 Ctrl+C 停止")
    print("=" * 64)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在关闭服务……")
    finally:
        server.server_close()


def main(argv: Optional[list] = None) -> None:
    parser = argparse.ArgumentParser(description="意识切片认知引擎 Web 服务")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args(argv)
    serve(args.port, args.host)


if __name__ == "__main__":
    main()
