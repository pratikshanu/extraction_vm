import os
import logging
from fastapi import FastAPI, UploadFile, File, HTTPException
from azure.storage.blob import BlobServiceClient
from azure.storage.queue import QueueClient
from azure.identity import DefaultAzureCredential
import mimetypes
import json
import uuid

# --- Logging Configuration ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Multimodal Data Extraction API",
    description="API to trigger a document extraction pipeline using a multimodal LLM.",
    version="1.0.0"
)

# Configuration
STORAGE_ACCOUNT_URL = os.getenv("AZURE_STORAGE_ACCOUNT_URL")
UPLOAD_CONTAINER_NAME = "uploads"
OUTPUT_CONTAINER_NAME = "extracted-output"
QUEUE_NAME = "extraction-queue"

# LLM model configuration
MISTRAL_MODEL = os.getenv(
    "MISTRAL_MODEL",
    "mistralai/Mistral-Small-3.2-24B-Instruct-2506"
)

# Initialize Azure clients with Managed Identity
try:
    credential = DefaultAzureCredential()
    blob_service_client = BlobServiceClient(account_url=STORAGE_ACCOUNT_URL, credential=credential)
    queue_client = QueueClient(account_url=STORAGE_ACCOUNT_URL, queue_name=QUEUE_NAME, credential=credential)
except Exception as e:
    logger.error(f"Failed to initialize Azure clients with Managed Identity: {e}")
    blob_service_client = None
    queue_client = None

# Helper function to upload and queue
def _upload_to_blob_and_queue(filename: str, file_contents: bytes):
    if not blob_service_client or not queue_client:
        raise HTTPException(status_code=500, detail="Server is not configured with Azure Storage connection.")
    
    # Generate a unique blob name to avoid conflicts
    unique_filename = f"{uuid.uuid4()}-{filename}"

    # Get a blob client for the upload container
    blob_client = blob_service_client.get_blob_client(container=UPLOAD_CONTAINER_NAME, blob=unique_filename)
    
    logger.info(f"Uploading file to blob: {unique_filename}")
    try:
        blob_client.upload_blob(file_contents, overwrite=True)
    except Exception as e:
        logger.error(f"Blob upload failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to upload file to storage.")

    # Create a message with file info
    message = {
        "filename": unique_filename,
        "container": UPLOAD_CONTAINER_NAME,
        "model": MISTRAL_MODEL,
        "job_id": str(uuid.uuid4()) # Added for status tracking
    }
    
    logger.info(f"Sending message to queue for blob: {unique_filename}")
    try:
        queue_client.send_message(json.dumps(message))
    except Exception as e:
        logger.error(f"Queue message failed: {e}")
        # Clean up the blob if the queue message fails
        blob_client.delete_blob()
        raise HTTPException(status_code=500, detail="Failed to send message to queue.")

    return {"status": "accepted", "job_id": message['job_id'], "message": f"File '{filename}' uploaded and queued for processing."}

# --- Endpoint for file uploads ---
@app.post("/extract", tags=["Extraction"])
async def extract_document(file: UploadFile = File(...)):
    """
    Accepts a PDF, image, or Word document, uploads it to Azure Blob Storage,
    and queues it for asynchronous extraction.
    """
    file_type = mimetypes.guess_type(file.filename)[0]
    
    if not file_type:
        raise HTTPException(
            status_code=415,
            detail="Could not determine file type. Please upload a PDF, image, or Word document."
        )

    supported_types = {
        'application/pdf': 'pdf',
        'image/jpeg': 'image',
        'image/png': 'image',
        'image/gif': 'image',
        'application/vnd.openxmlformats-officedocument.wordprocessingml.document': 'docx'
    }
    
    if file_type not in supported_types:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type: {file.content_type}. Supported types are: {', '.join(supported_types.keys())}"
        )
    
    # Read file contents
    file_contents = await file.read()
    
    # Upload to blob and queue
    return _upload_to_blob_and_queue(file.filename, file_contents)

# --- New Endpoint for status checks ---
@app.get("/status/{job_id}", tags=["Status"])
async def get_job_status(job_id: str):
    """
    Checks the status of an extraction job by its unique ID.
    
    The status is checked in the output blob storage container.
    """
    if not blob_service_client:
        raise HTTPException(status_code=500, detail="Server is not configured with Azure Storage connection.")

    try:
        # We'll use a naming convention: output file is named <job_id>.md
        output_blob_name = f"{job_id}.md"
        output_blob_client = blob_service_client.get_blob_client(container=OUTPUT_CONTAINER_NAME, blob=output_blob_name)
        
        if output_blob_client.exists():
            return {
                "job_id": job_id,
                "status": "completed",
                "output_url": output_blob_client.url
            }
        else:
            # Note: A more robust solution would track "pending" or "in_progress"
            # in a dedicated database or Redis cache.
            # For this simple setup, we assume it's pending if the output doesn't exist.
            return {
                "job_id": job_id,
                "status": "pending",
                "message": "Job is still in progress or has not started."
            }
    except Exception as e:
        logger.error(f"Failed to check job status for {job_id}: {e}")
        raise HTTPException(status_code=500, detail="Failed to check job status.")
