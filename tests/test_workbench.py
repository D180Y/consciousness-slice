import tempfile
import unittest
from pathlib import Path

from cs.workbench import WorkbenchStore, render_audit_report


class WorkbenchStoreTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.store = WorkbenchStore(Path(self.tempdir.name) / "test.db")

    def tearDown(self):
        self.tempdir.cleanup()

    def test_default_workspace(self):
        data = self.store.list_workbench()
        self.assertEqual(len(data["projects"]), 1)
        self.assertEqual(len(data["projects"][0]["sessions"]), 1)
        self.assertTrue(data["current_session_id"])

    def test_demo_project_is_idempotent(self):
        first = self.store.ensure_demo()
        second = self.store.ensure_demo()
        self.assertEqual(first["id"], second["id"])
        self.assertEqual(len(first["messages"]), 2)
        self.assertIn("作者结论", first["sources"])
        self.assertEqual(first["messages"][1]["result"]["claims"][0]["support"], "source")

    def test_create_and_update_session(self):
        project = self.store.create_project("临床研究")
        session = self.store.create_session(project["id"], "文献 A", "第一段资料")
        self.assertEqual(session["project_name"], "临床研究")
        updated = self.store.update_session(session["id"], sources="第一段\n\n第二段")
        self.assertEqual(updated["sources"], "第一段\n\n第二段")

    def test_messages_roundtrip(self):
        project = self.store.create_project("项目")
        session = self.store.create_session(project["id"], "会话")
        self.store.append_message(session["id"], "user", "研究问题")
        result = {
            "answer": "可核查回答",
            "claims": [
                {
                    "text": "断言一",
                    "support": "source",
                    "source_ids": ["S1"],
                    "confidence": 0.9,
                    "audit": "supported",
                }
            ],
            "open_questions": ["还需什么证据？"],
            "meta": {"mock": True},
        }
        self.store.append_message(session["id"], "assistant", "可核查回答", result)
        loaded = self.store.get_session(session["id"])
        self.assertEqual([message["role"] for message in loaded["messages"]], ["user", "assistant"])
        self.assertEqual(loaded["messages"][1]["result"]["claims"][0]["text"], "断言一")

    def test_export_report(self):
        project = self.store.create_project("项目 <测试>")
        session = self.store.create_session(project["id"], "审计会话", "资料内容")
        self.store.append_message(session["id"], "user", "问题 <一>")
        self.store.append_message(
            session["id"],
            "assistant",
            "回答",
            {
                "answer": "回答 <script>",
                "claims": [
                    {
                        "text": "断言",
                        "support": "unverified",
                        "source_ids": [],
                        "confidence": 0.4,
                        "audit": "unsupported",
                    }
                ],
                "open_questions": [],
            },
        )
        report = render_audit_report(self.store.get_session(session["id"]))
        self.assertIn("研究审计报告", report)
        self.assertIn("未验证", report)
        self.assertIn("&lt;script&gt;", report)
        self.assertNotIn("回答 <script>", report)


if __name__ == "__main__":
    unittest.main()
