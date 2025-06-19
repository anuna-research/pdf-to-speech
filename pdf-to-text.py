import yaml
from pathlib import Path
import argparse
import os
import tempfile
import sys
import fitz  # PyMuPDF
from google.cloud import documentai_v1beta3 as documentai
from google.oauth2 import service_account


class Config:
    def __init__(self):
        self.config = self._load_config()
        self._validate_config()

    def _load_config(self):
        config_path = Path("config.yaml")
        if not config_path.exists():
            return self._get_default_config()

        with open(config_path, "r") as f:
            return yaml.safe_load(f)

    def _get_default_config(self):
        return {
            "api": {
                "google": {
                    "project_id": "477817864800",
                    "location": "us",
                    "processor_id": "f4d47b4644d8d1ab",
                    "credentials_path": os.getenv("GOOGLE_APPLICATION_CREDENTIALS"),
                }
            },
            "processing": {"max_single_doc_pages": 15},
        }

    def _validate_config(self):
        required_keys = [
            "api.google.credentials_path",
        ]

        for key in required_keys:
            value = self.get_nested(self.config, key)
            if not value:
                raise ValueError(f"Missing required configuration: {key}")

    def get_nested(self, dict_obj, key_path):
        keys = key_path.split(".")
        value = dict_obj
        for key in keys:
            if isinstance(value, dict):
                value = value.get(key)
            else:
                return None
        return value


class PDFToTextConverter:
    def __init__(self, config):
        self.config = config
        self.google_credentials_path = config.get_nested(
            config.config, "api.google.credentials_path"
        )
        self.doc_ai_client = self._initialize_doc_ai_client()

    def _initialize_doc_ai_client(self):
        credentials = service_account.Credentials.from_service_account_file(
            self.google_credentials_path
        )
        return documentai.DocumentProcessorServiceClient(credentials=credentials)

    def convert_pdf_to_text(self, pdf_path):
        """Convert PDF to text using Google Document AI"""
        with fitz.open(pdf_path) as doc:
            max_pages = self.config.get_nested(
                self.config.config, "processing.max_single_doc_pages"
            )
            if len(doc) <= max_pages:
                return self._process_single_document(pdf_path)
            else:
                return self._process_large_document(pdf_path)

    def _process_single_document(self, pdf_path):
        project_id = self.config.get_nested(self.config.config, "api.google.project_id")
        location = self.config.get_nested(self.config.config, "api.google.location")
        processor_id = self.config.get_nested(
            self.config.config, "api.google.processor_id"
        )
        name = f"projects/{project_id}/locations/{location}/processors/{processor_id}"

        with open(pdf_path, "rb") as pdf_file:
            document = {"content": pdf_file.read(), "mime_type": "application/pdf"}
            request = {"name": name, "raw_document": document}
            result = self.doc_ai_client.process_document(request=request)
            return result.document.text

    def _process_large_document(self, pdf_path):
        """
        Handle PDFs that exceed the single-document page limit by
        splitting them into per-page PDFs and processing each page.
        """
        # Ensure we have a Path object, regardless of what was supplied
        pdf_path = Path(pdf_path)

        texts = []
        with tempfile.TemporaryDirectory() as temp_dir:
            page_files = self._split_pdf_to_pages(str(pdf_path), temp_dir)
            for i, page in enumerate(page_files):
                print(f"  • Processing page {i + 1}/{len(page_files)} of {pdf_path.name}")
                texts.append(self._process_single_document(page))
        return "".join(texts)

    def _split_pdf_to_pages(self, pdf_path, output_folder):
        doc = fitz.open(pdf_path)
        page_files = []
        for page_number in range(doc.page_count):
            output_filename = os.path.join(output_folder, f"page_{page_number + 1}.pdf")
            page_files.append(output_filename)
            page_doc = fitz.open()
            page_doc.insert_pdf(doc, from_page=page_number, to_page=page_number)
            page_doc.save(output_filename)
            page_doc.close()
        doc.close()
        return page_files


def process_single_file(
    converter: PDFToTextConverter,
    input_path: Path,
    output_path: Path,
    ):
    """
    Convert one PDF and write its text to `output_path`.

    If the output file already exists the function returns immediately,
    allowing the caller to re-index a folder without re-processing files
    that were converted earlier.
    """
    # ------------------------------------------------------------------
    # Skip if we already have the text file
    # ------------------------------------------------------------------
    if output_path.exists():
        print(f"⚠️  Output already exists – skipping: {output_path}")
        return

    print(f"Converting PDF to text: {input_path}")
    text = converter.convert_pdf_to_text(str(input_path))

    # Ensure the destination directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Writing text to file: {output_path}")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"Text extraction complete. Output saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Convert PDF(s) to Text")

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "-i", "--input", help="Path to a single PDF file to be converted"
    )
    group.add_argument(
        "-d",
        "--directory",
        help="Path to a directory. All PDFs inside (recursively) will be converted.",
    )

    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help=(
            "Output path.\n"
            "• When using -i, this must be a filename for the resulting .txt file.\n"
            "• When using -d, this must be a directory where extracted .txt files "
            "will be written, preserving the relative folder structure."
        ),
    )

    args = parser.parse_args()

    try:
        config = Config()
        converter = PDFToTextConverter(config)

        if args.input:  # ---------- Single-file mode ----------
            input_path = Path(args.input).expanduser().resolve()
            if not input_path.is_file():
                raise FileNotFoundError(f"Input file not found: {input_path}")

            output_path = Path(args.output).expanduser().resolve()
            # If user passed a directory instead of a file, assume same basename with .txt
            if output_path.exists() and output_path.is_dir():
                output_path = output_path / (input_path.stem + ".txt")

            process_single_file(converter, input_path, output_path)

        else:  # ---------- Directory (batch) mode ----------
            input_dir = Path(args.directory).expanduser().resolve()
            if not input_dir.is_dir():
                raise NotADirectoryError(f"Input directory not found: {input_dir}")

            output_dir = Path(args.output).expanduser().resolve()
            output_dir.mkdir(parents=True, exist_ok=True)

            pdf_files = list(input_dir.rglob("*.pdf"))
            if not pdf_files:
                print("No PDF files found.")
                return

            print(f"Discovered {len(pdf_files)} PDF file(s) under {input_dir}\n")

            for idx, pdf_path in enumerate(pdf_files, 1):
                print(f"[{idx}/{len(pdf_files)}] {pdf_path}")
                rel_path = pdf_path.relative_to(input_dir).with_suffix(".txt")
                out_path = output_dir / rel_path
                try:
                    process_single_file(converter, pdf_path, out_path)
                except Exception as e:
                    # Log error but continue processing other files
                    print(f"  !! Error processing {pdf_path}: {e}\n")

    except Exception as e:
        print(f"Error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
