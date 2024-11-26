import yaml
from pathlib import Path
import argparse
import os
import tempfile
import requests
import fitz
from google.cloud import documentai_v1beta3 as documentai
from google.oauth2 import service_account
from pydub import AudioSegment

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
                },
                "openai": {
                    "api_key": os.getenv('OPENAI_API_KEY')
                }
            },
            "voice": {
                "default_model": "nova",
                "available_models": ["alloy", "echo", "fable", "nova", "onyx", "shimmer"]
            },
            "processing": {
                "max_chunk_size": 3000,
                "max_single_doc_pages": 15
            }
        }

    def _validate_config(self):
        required_keys = [
            'api.google.credentials_path',
            'api.openai.api_key'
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

class PDFToSpeechConverter:
    def __init__(self, config):
        self.config = config
        self.google_credentials_path = config.get_nested(config.config, 'api.google.credentials_path')
        self.openai_api_key = config.get_nested(config.config, 'api.openai.api_key')
        self.doc_ai_client = self._initialize_doc_ai_client()

    def _initialize_doc_ai_client(self):
        credentials = service_account.Credentials.from_service_account_file(
            self.google_credentials_path
        )
        return documentai.DocumentProcessorServiceClient(credentials=credentials)

    def convert_pdf_to_text(self, pdf_path):
        """Convert PDF to text using Google Document AI"""
        with fitz.open(pdf_path) as doc:
            if len(doc) <= 15:
                return self._process_single_document(pdf_path)
            else:
                return self._process_large_document(pdf_path)

    def _process_single_document(self, pdf_path):
        project_id = '477817864800'
        location = 'us'
        processor_id = "f4d47b4644d8d1ab"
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
            for page in page_files:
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

    def convert_text_to_speech(self, text, voice_model="nova"):
        """Convert text to speech using OpenAI API"""
        chunks = self._split_text_to_chunks(text, max_chunk_size=3000)
        audio_segments = []

        for chunk in chunks:
            audio_data = self._make_tts_request(chunk, voice_model)
            if audio_data:
                with tempfile.NamedTemporaryFile(suffix='.mp3', delete=False) as tmp_file:
                    tmp_file.write(audio_data)
                    audio_segment = AudioSegment.from_mp3(tmp_file.name)
                    audio_segments.append(audio_segment)
                os.unlink(tmp_file.name)

        return sum(audio_segments) if audio_segments else None

    def _make_tts_request(self, text, voice_model):
        headers = {
            'Authorization': f'Bearer {self.openai_api_key}',
            'Content-Type': 'application/json',
        }
        payload = {
            'input': text,
            'model': 'tts-1',
            'voice': voice_model,
            'response_format': 'mp3'
        }
        response = requests.post(
            'https://api.openai.com/v1/audio/speech',
            headers=headers,
            json=payload
        )
        return response.content if response.status_code == 200 else None

    @staticmethod
    def _split_text_to_chunks(text, max_chunk_size):
        chunks = []
        while len(text) > max_chunk_size:
            split_index = text.rfind(' ', 0, max_chunk_size)
            if split_index == -1:
                split_index = max_chunk_size
            chunks.append(text[:split_index])
            text = text[split_index+1:]
        chunks.append(text)
        return chunks

def main():
    parser = argparse.ArgumentParser(description="Convert PDF to Speech")
    parser.add_argument('-i', '--input', required=True, help="Input PDF file path")
    parser.add_argument('-o', '--output', required=True, help="Output audio file path")
    parser.add_argument('-v', '--voice', default='nova', help="Voice model to use")
    args = parser.parse_args()

    try:
        config = Config()
        converter = PDFToSpeechConverter(config)
        
        print("Converting PDF to text...")
        text = converter.convert_pdf_to_text(args.input)

        print("Converting text to speech...")
        audio = converter.convert_text_to_speech(text, args.voice)

        if audio:
            audio.export(args.output, format='mp3')
            print(f"Audio file saved to: {args.output}")
        else:
            print("Failed to generate audio")
            
    except Exception as e:
        print(f"Error: {str(e)}")
        sys.exit(1)
        
if __name__ == "__main__":
    main()
