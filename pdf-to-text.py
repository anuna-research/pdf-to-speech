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
        
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)

    def _get_default_config(self):
        return {
            "api": {
                "google": {
                    "project_id": "477817864800",
                    "location": "us",
                    "processor_id": "f4d47b4644d8d1ab",
                    "credentials_path": os.getenv('GOOGLE_APPLICATION_CREDENTIALS')
                }
            },
            "processing": {
                "max_single_doc_pages": 15
            }
        }

    def _validate_config(self):
        required_keys = [
            'api.google.credentials_path',
        ]
        
        for key in required_keys:
            value = self.get_nested(self.config, key)
            if not value:
                raise ValueError(f"Missing required configuration: {key}")

    def get_nested(self, dict_obj, key_path):
        keys = key_path.split('.')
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
        self.google_credentials_path = config.get_nested(config.config, 'api.google.credentials_path')
        self.doc_ai_client = self._initialize_doc_ai_client()

    def _initialize_doc_ai_client(self):
        credentials = service_account.Credentials.from_service_account_file(
            self.google_credentials_path
        )
        return documentai.DocumentProcessorServiceClient(credentials=credentials)

    def convert_pdf_to_text(self, pdf_path):
        """Convert PDF to text using Google Document AI"""
        with fitz.open(pdf_path) as doc:
            max_pages = self.config.get_nested(self.config.config, 'processing.max_single_doc_pages')
            if len(doc) <= max_pages:
                return self._process_single_document(pdf_path)
            else:
                return self._process_large_document(pdf_path)

    def _process_single_document(self, pdf_path):
        project_id = self.config.get_nested(self.config.config, 'api.google.project_id')
        location = self.config.get_nested(self.config.config, 'api.google.location')
        processor_id = self.config.get_nested(self.config.config, 'api.google.processor_id')
        name = f"projects/{project_id}/locations/{location}/processors/{processor_id}"

        with open(pdf_path, "rb") as pdf_file:
            document = {"content": pdf_file.read(), "mime_type": "application/pdf"}
            request = {"name": name, "raw_document": document}
            result = self.doc_ai_client.process_document(request=request)
            return result.document.text

    def _process_large_document(self, pdf_path):
        texts = []
        with tempfile.TemporaryDirectory() as temp_dir:
            page_files = self._split_pdf_to_pages(pdf_path, temp_dir)
            for i, page in enumerate(page_files):
                print(f"Processing page {i+1}/{len(page_files)}")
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
        return page_files

def main():
    parser = argparse.ArgumentParser(description="Convert PDF to Text")
    parser.add_argument('-i', '--input', required=True, help="Input PDF file path")
    parser.add_argument('-o', '--output', required=True, help="Output text file path")
    args = parser.parse_args()

    try:
        config = Config()
        converter = PDFToTextConverter(config)
        
        print(f"Converting PDF to text: {args.input}")
        text = converter.convert_pdf_to_text(args.input)

        print(f"Writing text to file: {args.output}")
        with open(args.output, 'w', encoding='utf-8') as f:
            f.write(text)
            
        print(f"Text extraction complete. Output saved to: {args.output}")
            
    except Exception as e:
        print(f"Error: {str(e)}")
        sys.exit(1)
        
if __name__ == "__main__":
    main()
