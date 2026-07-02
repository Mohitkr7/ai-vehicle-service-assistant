import importlib
import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


def _load_pdf_reader():
    for module_name in ("pypdf", "PyPDF2"):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        if hasattr(module, "PdfReader"):
            return module.PdfReader
    return None


PdfReader = _load_pdf_reader()


def _get_logger(name: str):
    try:
        structlog = importlib.import_module("structlog")
    except ImportError:
        return logging.getLogger(name)
    return structlog.get_logger(name)


logger = _get_logger(__name__)


@dataclass
class Document:
    """
    Represents a single piece of text extracted from a file.
    
    content  — the actual text
    metadata — extra info like source file, page number, sheet name
    """
    content: str
    metadata: dict


class PDFLoader:
    """Loads and extracts text from PDF files page by page."""

    def load(self, file_path: Path) -> list[Document]:
        """
        Read a PDF and return one Document per page.
        
        Why per page? So we can tell the user exactly which
        page the answer came from.
        """
        documents = []
        
        try:
            reader = PdfReader(str(file_path))
            
            for page_num, page in enumerate(reader.pages, start=1):
                # Extract text from this page
                text = page.extract_text()
                
                # Skip empty pages
                if not text or not text.strip():
                    continue
                
                documents.append(Document(
                    content=text.strip(),
                    metadata={
                        "source": file_path.name,
                        "file_path": str(file_path),
                        "page": page_num,
                        "total_pages": len(reader.pages),
                        "file_type": "pdf",
                    }
                ))
            
            logger.info(
                "pdf.loaded",
                file=file_path.name,
                pages=len(documents),
            )
            
        except Exception as e:
            logger.error("pdf.load_failed", file=file_path.name, error=str(e))
            raise
        
        return documents


class ExcelLoader:
    """Loads and extracts text from Excel files sheet by sheet."""

    def load(self, file_path: Path) -> list[Document]:
        """
        Read an Excel file and return one Document per sheet.
        
        Each row is converted to text so the AI can read it
        like a normal document.
        """
        documents = []
        
        try:
            # Read all sheets at once
            excel_file = pd.ExcelFile(str(file_path))
            
            for sheet_name in excel_file.sheet_names:
                # Read this specific sheet
                df = pd.read_excel(
                    str(file_path),
                    sheet_name=sheet_name,
                    dtype=str,  # Read everything as text
                )
                
                # Drop completely empty rows
                df = df.dropna(how="all")
                
                if df.empty:
                    continue
                
                # Convert dataframe to readable text
                # Format: "Column1: Value1 | Column2: Value2"
                rows_as_text = []
                for _, row in df.iterrows():
                    row_text = " | ".join(
                        f"{col}: {val}"
                        for col, val in row.items()
                        if pd.notna(val) and str(val).strip()
                    )
                    if row_text:
                        rows_as_text.append(row_text)
                
                if not rows_as_text:
                    continue
                
                # Join all rows into one document
                content = f"Sheet: {sheet_name}\n\n"
                content += "\n".join(rows_as_text)
                
                documents.append(Document(
                    content=content,
                    metadata={
                        "source": file_path.name,
                        "file_path": str(file_path),
                        "sheet": sheet_name,
                        "rows": len(rows_as_text),
                        "file_type": "excel",
                    }
                ))
            
            logger.info(
                "excel.loaded",
                file=file_path.name,
                sheets=len(documents),
            )
            
        except Exception as e:
            logger.error("excel.load_failed", file=file_path.name, error=str(e))
            raise
        
        return documents


class DocumentLoader:
    """
    Master loader — automatically picks the right loader
    based on file extension.
    """

    def __init__(self):
        self.pdf_loader = PDFLoader()
        self.excel_loader = ExcelLoader()
        
        # Map file extensions to loaders
        self.loaders = {
            ".pdf": self.pdf_loader.load,
            ".xlsx": self.excel_loader.load,
            ".xls": self.excel_loader.load,
        }

    def load_file(self, file_path: Path) -> list[Document]:
        """Load a single file using the appropriate loader."""
        extension = file_path.suffix.lower()
        
        if extension not in self.loaders:
            logger.warning("loader.unsupported", file=file_path.name)
            return []
        
        return self.loaders[extension](file_path)

    def load_directory(self, directory: Path) -> list[Document]:
        """
        Load ALL supported files from a directory.
        
        This is the main entry point — point it at your
        data/documents folder and it loads everything.
        """
        all_documents = []
        supported = {".pdf", ".xlsx", ".xls"}
        
        # Find all supported files
        files = [
            f for f in directory.iterdir()
            if f.is_file() and f.suffix.lower() in supported
        ]
        
        logger.info("loader.starting", total_files=len(files))
        
        for file_path in files:
            docs = self.load_file(file_path)
            all_documents.extend(docs)
        
        logger.info(
            "loader.complete",
            total_documents=len(all_documents),
        )
        
        return all_documents