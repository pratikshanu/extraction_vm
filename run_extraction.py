# run_extraction.py
import os
import fitz  # PyMuPDF
import pytesseract
from PIL import Image
import io
import base64
import requests
import json
import time
import argparse
import logging
import subprocess

# --- Basic Logging Configuration ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# This can be configured via environment variables in a real deployment
MISTRAL_API_URL = os.environ.get("MISTRAL_API_URL", "http://localhost:8000/v1/chat/completions")
MISTRAL_MODEL = os.environ.get("MISTRAL_MODEL", "mistralai/Mistral-Small-3.2-24B-Instruct-2506")

# --- Prompt Configuration (from prompts.py) ---
EXTRACTION_PROMPT = """
You are a world-class document transcription expert. Your single most important job is to create a perfect, 1-to-1 transcription of the provided document image into a single block of Markdown text.

**CRITICAL INSTRUCTIONS:**
1.  **COMPLETE TRANSCRIPTION IS MANDATORY:** You must transcribe ALL text from the image, including every paragraph, heading, list, and footnote. DO NOT OMIT ANY TEXT.
2.  **UNIFY TABLES:** If the document contains tables with complex, multi-line headers, you MUST render them as a SINGLE, UNIFIED Markdown table with merged headers.
3.  **DIRECT OUTPUT ONLY:** Your entire response must be ONLY the transcribed content. Do not include any introductory phrases or explanations.

**ROUGH EXTRACTED TEXT (for context and error-checking):**
---
{raw_text}
---
"""

# --- Helper Functions ---
def image_to_base64(image: Image.Image) -> str:
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode('utf-8')

def call_llm_api(model: str, messages: list) -> dict:
    """
    Calls the vLLM API server with an OpenAI-compatible request.
    """
    headers = {'Content-Type': 'application/json'}
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "temperature": 0.0
    }
    
    try:
        response = requests.post(MISTRAL_API_URL, headers=headers, data=json.dumps(payload), timeout=1800)
        response.raise_for_status()
        result = response.json()
        
        # Extract the content from the response
        if 'choices' in result and len(result['choices']) > 0 and 'message' in result['choices'][0] and 'content' in result['choices'][0]['message']:
            content = result['choices'][0]['message']['content'].strip()
            # Clean up potential markdown/json code blocks
            if content.startswith("```"):
                content = '\n'.join(content.split('\n')[1:])
            if content.endswith("```"):
                content = content[:-3]
            return {"message": {"content": content.strip()}}
        else:
            logging.error(f"Unexpected API response structure: {result}")
            return {"error": "Unexpected API response structure"}

    except requests.exceptions.RequestException as e:
        logging.error(f"HTTP Request failed to Mistral API: {e}")
        return {"error": f"HTTP Request failed: {e}"}

# --- Core Extraction Logic ---
def _get_raw_text_from_pdf_page(page: fitz.Page) -> str:
    """Performs a basic text extraction, with OCR fallback."""
    text = page.get_text().strip()
    if not text:
        try:
            pix = page.get_pixmap(dpi=300)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            return pytesseract.image_to_string(img, lang='eng')
        except Exception:
            return ""
    return text

def _get_raw_text_from_image(page_image: Image.Image) -> str:
    """Performs OCR on an image to get raw text."""
    try:
        return pytesseract.image_to_string(page_image, lang='eng')
    except Exception:
        return ""

def _correct_text_with_vision(model: str, raw_text: str, page_image: Image.Image) -> dict:
    """Uses a multimodal LLM to correct the text using the detailed prompt."""
    base64_image = image_to_base64(page_image)
    
    # Format the prompt with the raw_text
    prompt = EXTRACTION_PROMPT.format(raw_text=raw_text)

    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_image}"}}]}]
    return call_llm_api(model, messages)

def extract_and_correct_document(file_path: str, file_type: str, model_for_extraction: str) -> tuple[str | None, int, float]:
    if not os.path.exists(file_path):
        logging.error(f"File not found: {file_path}")
        return None, 0, 0.0

    start_time = time.time()
    full_corrected_context = ""
    
    try:
        if file_type == "pdf":
            doc = fitz.open(file_path)
            for i, page in enumerate(doc):
                logging.info(f"Processing page {i+1}/{len(doc)}")
                pix = page.get_pixmap(dpi=300)
                page_image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                raw_text = _get_raw_text_from_pdf_page(page)
                
                correction_result = _correct_text_with_vision(model_for_extraction, raw_text, page_image)
                
                if "error" in correction_result:
                    full_corrected_context += f"\n\n--- Page {i+1} ---\n\n[ERROR PROCESSING PAGE: {correction_result['error']}]"
                else:
                    content = correction_result['message']['content']
                    full_corrected_context += f"\n\n--- Page {i+1} ---\n\n{content}"
            doc.close()
        
        elif file_type == "image":
            logging.info("Processing single image file.")
            page_image = Image.open(file_path)
            raw_text = _get_raw_text_from_image(page_image)
            correction_result = _correct_text_with_vision(model_for_extraction, raw_text, page_image)
            if "error" in correction_result:
                full_corrected_context = f"\n\n[ERROR PROCESSING IMAGE: {correction_result['error']}]"
            else:
                full_corrected_context = correction_result['message']['content']

    except Exception as e:
        logging.error(f"An unexpected error occurred during extraction: {e}", exc_info=True)
        return None, 0, 0.0

    total_elapsed = time.time() - start_time
    # vLLM API doesn't return token counts, so we return 0
    return full_corrected_context.strip(), 0, total_elapsed

# --- Main execution block ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Standalone Data Extraction Pipeline")
    parser.add_argument("--file", type=str, required=True, help="Path to the file to process.")
    parser.add_argument("--file-type", type=str, required=True, choices=["pdf", "image"], help="Type of the file.")
    parser.add_argument("--model", type=str, default=MISTRAL_MODEL, help="The model to use for extraction.")
    parser.add_argument("--output", type=str, required=True, help="Path to save the extracted text.")
    
    args = parser.parse_args()

    logging.info(f"Starting extraction for file: {args.file} of type {args.file_type} using model: {args.model}")
    
    extracted_content, tokens, elapsed_time = extract_and_correct_document(args.file, args.file_type, args.model)
    
    if extracted_content:
        try:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(extracted_content)
            logging.info(f"Extraction successful. Output saved to: {args.output}")
            print(f"Extraction complete in {elapsed_time:.2f}s. Tokens used: {tokens}")
        except IOError as e:
            logging.error(f"Failed to write output file: {e}")
    else:
        logging.error("Extraction failed. No content was generated.")
