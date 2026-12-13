
from pathlib import Path
from tempfile import NamedTemporaryFile

from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    CSVLoader,
)

from openpyxl import load_workbook
from pptx import Presentation
from io import BytesIO


SUPPORTED_EXTENSIONS = {
    ".pdf", ".docx", ".txt",
    ".csv", ".xlsx", ".pptx",
}


class DocumentLoaderService:

    def _load_with_temp_file(
        self,
        filename: str,
        file_bytes: bytes,
        loader_class,
    ) -> list[Document]:
        suffix = Path(filename).suffix.lower()

        with NamedTemporaryFile(
            suffix=suffix,
            delete=True,
        ) as temp_file:
            temp_file.write(file_bytes)
            temp_file.flush()

            loader = loader_class(temp_file.name)
            return loader.load()

    def _load_excel(
        self,
        file_bytes: bytes,
        filename: str,
    ) -> list[Document]:
        workbook = load_workbook(
            BytesIO(file_bytes),
            read_only=True,
            data_only=True,
        )

        documents = []

        try:
            for worksheet in workbook.worksheets:
                rows = worksheet.iter_rows(
                    values_only=True
                )

                headers = None

                for row_number, row in enumerate(
                    rows,
                    start=1,
                ):
                    values = [
                        "" if value is None else str(value)
                        for value in row
                    ]

                    if not any(v.strip() for v in values):
                        continue

                    if headers is None:
                        headers = [
                            value if value else f"column_{i + 1}"
                            for i, value in enumerate(values)
                        ]
                        continue

                    content = "\n".join(
                        f"{headers[i] if i < len(headers) else f'column_{i + 1}'}: {value}"
                        for i, value in enumerate(values)
                        if value.strip()
                    )

                    if content.strip():
                        documents.append(
                            Document(
                                page_content=content,
                                metadata={
                                    "source": filename,
                                    "sheet": worksheet.title,
                                    "row": row_number,
                                },
                            )
                        )
        finally:
            workbook.close()

        return documents

    def _load_powerpoint(
        self,
        file_bytes: bytes,
        filename: str,
    ) -> list[Document]:
        presentation = Presentation(BytesIO(file_bytes))
        documents = []

        for slide_number, slide in enumerate(
            presentation.slides,
            start=1,
        ):
            slide_text = []

            for shape in slide.shapes:
                if shape.has_text_frame:
                    if shape.text.strip():
                        slide_text.append(shape.text.strip())

                if shape.has_table:
                    for row in shape.table.rows:
                        slide_text.append(
                            " | ".join(
                                cell.text.strip()
                                for cell in row.cells
                            )
                        )

            content = "\n".join(slide_text)

            if content.strip():
                documents.append(
                    Document(
                        page_content=content,
                        metadata={
                            "source": filename,
                            "slide": slide_number,
                        },
                    )
                )

        return documents

    def load(
        self,
        filename: str,
        file_bytes: bytes,
    ) -> list[Document]:
        extension = Path(filename).suffix.lower()

        if extension not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported document type: {extension}"
            )

        if not file_bytes:
            raise ValueError("Uploaded file is empty.")

        if extension == ".pdf":
            documents = self._load_with_temp_file(
                filename, file_bytes, PyPDFLoader
            )

        elif extension == ".docx":
            documents = self._load_with_temp_file(
                filename, file_bytes, Docx2txtLoader
            )

        elif extension == ".txt":
            documents = self._load_with_temp_file(
                filename, file_bytes, TextLoader
            )

        elif extension == ".csv":
            documents = self._load_with_temp_file(
                filename, file_bytes, CSVLoader
            )

        elif extension == ".xlsx":
            documents = self._load_excel(
                file_bytes, filename
            )

        else:
            documents = self._load_powerpoint(
                file_bytes, filename
            )

        # Normalize metadata for every file format.
        for document in documents:
            document.metadata["source_name"] = filename
            document.metadata["file_type"] = extension.lstrip(".")

        documents = [
            document
            for document in documents
            if document.page_content.strip()
        ]

        if not documents:
            raise ValueError(
                "No extractable text found in this document."
            )

        return documents
