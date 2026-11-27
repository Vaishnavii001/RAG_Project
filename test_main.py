from contextlib import redirect_stdout
from io import StringIO
import unittest
from unittest.mock import Mock, patch

from langchain_core.documents import Document

from main import PDF_PATH, build_vectorstore, query_rag


class RagPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vectorstore = build_vectorstore()

    def test_bundled_pdf_is_loaded_and_relevant_content_is_retrievable(self):
        self.assertTrue(PDF_PATH.is_file())
        results = self.vectorstore.as_retriever(search_kwargs={"k": 3}).invoke(
            "What is Java and what are its main features?"
        )

        self.assertTrue(results)
        retrieved_text = "\n".join(document.page_content for document in results).lower()
        self.assertIn("java", retrieved_text)
        self.assertIn("object-oriented", retrieved_text)
        self.assertTrue(all(document.metadata.get("page") is not None for document in results))

    def test_missing_pdf_reports_its_path(self):
        missing_pdf = PDF_PATH.parent / "missing-test-document.pdf"

        with self.assertRaises(FileNotFoundError) as error:
            build_vectorstore(missing_pdf)
        self.assertIn(str(missing_pdf), str(error.exception))

    def test_pdf_without_extractable_text_fails_clearly(self):
        with patch("main.PyPDFLoader") as pdf_loader:
            pdf_loader.return_value.load.return_value = [
                Document(page_content="  ", metadata={"page": 0})
            ]

            with self.assertRaisesRegex(ValueError, "No extractable text"):
                build_vectorstore(PDF_PATH)

    def test_query_passes_retrieved_pdf_context_to_the_rag_chain(self):
        expected_document = Document(
            page_content="Java is a class-based, object-oriented programming language.",
            metadata={"page": 2},
        )
        retriever = Mock()
        retriever.invoke.return_value = [expected_document]
        rag_chain = Mock()
        rag_chain.invoke.return_value = "Java is object-oriented."

        output = StringIO()
        with redirect_stdout(output):
            answer = query_rag("What is Java?", retriever, rag_chain)

        self.assertEqual(answer, "Java is object-oriented.")
        self.assertIn("(Page 3)", output.getvalue())
        rag_chain.invoke.assert_called_once_with(
            {
                "context": expected_document.page_content,
                "question": "What is Java?",
            }
        )


if __name__ == "__main__":
    unittest.main()
