import os
import time
import json
import logging
import subprocess
from pathlib import Path
from azure.storage.blob import BlobServiceClient
from azure.storage.queue import QueueClient, BinaryBase64DecodePolicy
from azure.identity import DefaultAzureCredential
import uuid
import tempfile

# --- Logging Configuration ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
STORAGE_ACCOUNT_URL = os.getenv("AZURE_STORAGE_ACCOUNT_URL")
UPLOAD_CONTAINER_NAME = "uploads"
OUTPUT_CONTAINER_NAME = "extracted-output"
QUEUE_NAME = "extraction-queue"

# LLM model configuration
MISTRAL_API_URL = os.getenv("MISTRAL_API_URL")
MISTRAL_MODEL = os.getenv("MISTRAL_MODEL")

# Initialize Azure clients with Managed Identity
try:
    credential = DefaultAzureCredential()
    blob_service_client = BlobServiceClient(account_url=STORAGE_ACCOUNT_URL, credential=credential)
    queue_client = QueueClient(account_url=STORAGE_ACCOUNT_URL, queue_name=QUEUE_NAME, credential=credential, message_decode_policy=BinaryBase64DecodePolicy())
except Exception as e:
    logger.error(f"Failed to initialize Azure clients with Managed Identity: {e}")
    exit(1)

def convert_docx_to_pdf(docx_path: Path, output_dir: Path) -> Path:
    """Converts a .docx file to a .pdf file using unoconv and LibreOffice."""
    output_pdf_path = output_dir / f"{docx_path.stem}.pdf"
    command = [
        "unoconv",
        "--doctype=document",
        "--output=" + str(output_pdf_path),
        str(docx_path)
    ]
    logger.info(f"Converting DOCX to PDF with command: {' '.join(command)}")
    try:
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=120)
        return output_pdf_path
    except subprocess.CalledProcessError as e:
        logger.error(f"DOCX to PDF conversion failed: {e.stderr}")
        raise RuntimeError("Failed to convert Word document to PDF.")
    except FileNotFoundError:
        logger.error("unoconv command not found. Is LibreOffice installed?")
        raise RuntimeError("Server misconfiguration: unoconv not found.")


def process_message(message):
    """Processes a single message from the queue."""
    message_content = json.loads(message.content)
    filename = message_content["filename"]
    container_name = message_content["container"]
    model_name = message_content["model"]
    job_id = message_content["job_id"]
    
    logger.info(f"Processing message for file: {filename} with Job ID: {job_id}")
    
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_dir_path = Path(temp_dir)
        local_input_path = temp_dir_path / filename
        
        # Output file name is now based on job_id
        local_output_path = temp_dir_path / f"{job_id}.md"
        
        # Download file from Blob Storage
        blob_client = blob_service_client.get_blob_client(container=container_name, blob=filename)
        with open(local_input_path, "wb") as download_file:
            download_file.write(blob_client.download_blob().readall())
        
        # Determine file type
        file_ext = os.path.splitext(filename)[1].lower()
        processed_file_path = local_input_path
        extraction_file_type = "pdf"
        
        if file_ext in ['.jpg', '.jpeg', '.png', '.gif']:
            extraction_file_type = "image"
        elif file_ext in ['.docx']:
            processed_file_path = convert_docx_to_pdf(local_input_path, temp_dir_path)
            extraction_file_type = "pdf"
            
        # Call the core extraction script
        command = [
            "python3.10",
            "run_extraction.py",
            "--file", str(processed_file_path),
            "--file-type", extraction_file_type,
            "--model", model_name,
            "--output", str(local_output_path)
        ]
        
        env_vars = os.environ.copy()
        env_vars["MISTRAL_API_URL"] = MISTRAL_API_URL
        env_vars["MISTRAL_MODEL"] = MISTRAL_MODEL

        try:
            subprocess.run(command, check=True, capture_output=True, text=True, env=env_vars)
        except subprocess.CalledProcessError as e:
            logger.error(f"Extraction script failed: {e.stderr}")
            # You could add logic here to put the message back on the queue with a delay
            return
            
        # Upload the output back to Blob Storage
        output_blob_client = blob_service_client.get_blob_client(container=OUTPUT_CONTAINER_NAME, blob=os.path.basename(local_output_path))
        with open(local_output_path, "rb") as data:
            output_blob_client.upload_blob(data, overwrite=True)
        
        logger.info(f"Finished processing {filename} with Job ID: {job_id}. Output uploaded to '{output_container_name}'.")
        
        # Clean up the original file from the upload container
        original_blob_client = blob_service_client.get_blob_client(container=container_name, blob=filename)
        original_blob_client.delete_blob()


def main_loop():
    """Main loop to poll the queue for new messages."""
    logger.info("Starting worker to poll Azure Queue...")
    while True:
        try:
            # Poll the queue with a timeout
            messages = queue_client.receive_messages(messages_per_page=1, visibility_timeout=120)
            for message in messages:
                process_message(message)
                queue_client.delete_message(message)
        except Exception as e:
            logger.error(f"An error occurred in the main loop: {e}", exc_info=True)
        
        # Sleep to avoid excessive polling if no messages
        time.sleep(5)


if __name__ == "__main__":
    main_loop()
