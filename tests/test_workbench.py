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

    def test_documents_and_mounting(self):
        project = self.store.create_project("论文库")
        session = self.store.create_session(project["id"], "第一章")
        document = self.store.create_document(
            project["id"],
            "paper.pdf",
            "pdf",
            [
                {"page": 1, "text": "第一页的实验结果。"},
                {"page": 2, "text": "第二页的讨论内容。"},
            ],
        )
        self.assertEqual(document["pages"], 2)
        self.assertEqual(document["chars"], 18)
        self.assertEqual(document["chunk_count"], 2)

        listed = self.store.list_documents(project["id"])
        self.assertEqual([item["name"] for item in listed], ["paper.pdf"])

        mounted = self.store.mount_document(session["id"], document["id"])
        self.assertEqual(mounted["id"], document["id"])
        loaded = self.store.get_session(session["id"])
        self.assertEqual([item["id"] for item in loaded["documents"]], [document["id"]])

        attached = self.store.session_attached_sources(session["id"])
        self.assertEqual([item["page"] for item in attached], [1, 2])
        self.assertEqual(attached[0]["document"], "paper.pdf")

        self.store.unmount_document(session["id"], document["id"])
        self.assertEqual(self.store.session_attached_sources(session["id"]), [])

    def test_document_cannot_mount_across_projects(self):
        project = self.store.create_project("项目甲")
        other = self.store.create_project("项目乙")
        document = self.store.create_document(
            project["id"], "a.pdf", "pdf", [{"page": 1, "text": "内容"}]
        )
        other_session = self.store.create_session(other["id"], "别的会话")
        with self.assertRaises(ValueError):
            self.store.mount_document(other_session["id"], document["id"])

    def test_self_loss_events_and_stats(self):
        project = self.store.create_project("自流失")
        session = self.store.create_session(project["id"], "会话")
        self.store.append_message(session["id"], "user", "这项研究的主要结果是什么？")
        self.store.append_message(
            session["id"],
            "assistant",
            "结果如下",
            {"answer": "结果如下", "claims": [], "open_questions": [], "meta": {}},
        )
        turns = self.store.recent_turns(session["id"])
        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0]["question"], "这项研究的主要结果是什么？")
        self.assertEqual(turns[0]["answer"], "结果如下")

        self.store.record_self_loss_event(
            session["id"],
            "hit",
            "这项研究的主要结果是什么？",
            saved_model_calls=1,
            saved_chars=120,
        )
        self.store.record_self_loss_event(
            session["id"], "appeal", "这项研究的主要结果是什么？"
        )
        stats = self.store.self_loss_stats(session["id"])
        self.assertEqual(stats["hits"], 1)
        self.assertEqual(stats["appeals"], 1)
        self.assertEqual(stats["saved_model_calls"], 1)
        self.assertEqual(stats["saved_chars"], 120)
        self.assertEqual(stats["false_kill_rate"], 1.0)

    def test_context_loss_events_and_stats(self):
        project = self.store.create_project("上下文流失")
        session = self.store.create_session(project["id"], "会话")
        self.store.record_context_loss_event(
            session["id"],
            history_trimmed=1,
            history_deduped=2,
            source_deduped=3,
            sentence_deduped=4,
            saved_chars=456,
        )
        stats = self.store.context_loss_stats(session["id"])
        self.assertEqual(stats["events"], 1)
        self.assertEqual(stats["history_trimmed"], 1)
        self.assertEqual(stats["history_deduped"], 2)
        self.assertEqual(stats["source_deduped"], 3)
        self.assertEqual(stats["sentence_deduped"], 4)
        self.assertEqual(stats["saved_chars"], 456)

    def test_project_chunk_texts(self):
        project = self.store.create_project("文档库")
        self.store.create_document(
            project["id"],
            "a.pdf",
            "pdf",
            [{"page": 1, "text": "第一段。"}, {"page": 2, "text": "第二段。"}],
        )
        self.assertEqual(
            self.store.project_chunk_texts(project["id"]), ["第一段。", "第二段。"]
        )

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
