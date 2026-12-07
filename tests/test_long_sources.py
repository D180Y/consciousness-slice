"""长文本资料与文件导入的回归测试。"""

import io
import unittest
import zipfile

from cs.llm import (
    MAX_CONTEXT_CHARS,
    SOURCE_CHUNK_CHARS,
    select_sources,
    split_sources,
)
from cs.server import extract_document_text


class LongSourceTests(unittest.TestCase):
    def test_single_long_paragraph_is_chunked_without_loss(self):
        text = "黑体辐射" * 3000  # 12000 字，无空行
        sources = split_sources(text)
        self.assertGreaterEqual(len(sources), 2)
        self.assertTrue(all(len(source["text"]) <= SOURCE_CHUNK_CHARS for source in sources))
        self.assertEqual("".join(source["text"] for source in sources), text)

    def test_short_paragraphs_keep_original_behavior(self):
        sources = split_sources("第一段\n\n第二段\n\n第三段")
        self.assertEqual([source["id"] for source in sources], ["S1", "S2", "S3"])

    def test_selection_respects_budget_and_keeps_relevant_chunk(self):
        sources = [
            {"id": f"S{index + 1}", "text": ("无关内容" * 1500) + f"标记{index}"}
            for index in range(10)
        ]
        sources[7]["text"] = "水星近日点异常 " + sources[7]["text"]
        selected, dropped = select_sources(sources, "水星近日点为什么会异常？")
        self.assertGreater(dropped, 0)
        self.assertLessEqual(sum(len(source["text"]) for source in selected), MAX_CONTEXT_CHARS)
        self.assertIn("S8", [source["id"] for source in selected])


class DocumentImportTests(unittest.TestCase):
    def test_txt_utf8(self):
        self.assertEqual(extract_document_text("a.txt", "中文资料".encode("utf-8")), "中文资料")

    def test_txt_gb18030(self):
        self.assertEqual(extract_document_text("a.txt", "中文资料".encode("gb18030")), "中文资料")

    def test_docx(self):
        buffer = io.BytesIO()
        xml = (
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>第一段</w:t></w:r></w:p>"
            "<w:p><w:r><w:t>第二段</w:t></w:r></w:p></w:body></w:document>"
        )
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("word/document.xml", xml)
        text = extract_document_text("paper.docx", buffer.getvalue())
        self.assertEqual(text, "第一段\n\n第二段")

    def test_pdf_rejected_with_clear_message(self):
        with self.assertRaises(ValueError):
            extract_document_text("a.pdf", b"%PDF-1.4")


if __name__ == "__main__":
    unittest.main()
