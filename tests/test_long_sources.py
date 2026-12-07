"""长文本资料与文件导入的回归测试。"""

import io
import unittest
import zipfile

from cs.llm import (
    MAX_CONTEXT_CHARS,
    SOURCE_CHUNK_CHARS,
    merge_attached_sources,
    select_sources,
    split_sources,
)
from cs.server import extract_document_pages, extract_document_text


def make_pdf(page_texts):
    """用 PyMuPDF 生成多页 PDF；未安装时返回 None。"""
    try:
        try:
            import pymupdf as pdf_lib
        except ImportError:
            import fitz as pdf_lib
    except ImportError:
        return None
    document = pdf_lib.open()
    for text in page_texts:
        page = document.new_page()
        page.insert_text((72, 72), text, fontsize=12)
    data = document.tobytes()
    document.close()
    return data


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

    def test_merge_attached_sources_dedupes_and_numbers(self):
        base = split_sources("手填资料一\n\n手填资料二")
        attached = [
            {"text": "手填资料二", "page": 1, "document": "a.pdf"},
            {"text": "资料库独有内容", "page": 7, "document": "a.pdf"},
        ]
        merged = merge_attached_sources(base, attached)
        self.assertEqual([source["id"] for source in merged], ["S1", "S2", "S3"])
        self.assertEqual(merged[2]["page"], 7)
        self.assertEqual(merged[2]["document"], "a.pdf")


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

    def test_pdf_pages_keep_page_numbers(self):
        raw = make_pdf(["First page result 2.1 kg", "Second page result 0.3 kg"])
        if raw is None:
            self.skipTest("未安装 PyMuPDF")
        pages = extract_document_pages("paper.pdf", raw)
        self.assertEqual([page["page"] for page in pages], [1, 2])
        self.assertIn("First page", pages[0]["text"])
        self.assertIn("Second page", pages[1]["text"])
        joined = extract_document_text("paper.pdf", raw)
        self.assertIn("First page", joined)
        self.assertIn("Second page", joined)

    def test_broken_pdf_raises_clear_error(self):
        raw = make_pdf(["placeholder"])
        if raw is None:
            self.skipTest("未安装 PyMuPDF")
        with self.assertRaises(ValueError):
            extract_document_pages("broken.pdf", raw[:40] + b"broken")


if __name__ == "__main__":
    unittest.main()
