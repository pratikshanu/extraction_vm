# Use a single, comprehensive base image to simplify the build process.
FROM ubuntu:22.04

# Set up environment for non-interactive apt-get
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies for Python, PyMuPDF, Tesseract, LibreOffice, and Azure CLI
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        python3.10 \
        python3.10-distutils \
        python3.10-dev \
        python3-pip \
        tesseract-ocr \
        tesseract-ocr-eng \
        poppler-utils \
        libglib2.0-0 \
        libsm6 \
        libxrender1 \
        libxext6 \
        procps \
        unoconv \
        libreoffice-writer && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Set the working directory for the application
WORKDIR /app

# Copy requirements.txt and install Python packages
COPY requirements.txt .
RUN python3.10 -m pip install --no-cache-dir -r requirements.txt

# Copy the application code into the container
COPY . .

# Expose the port the API will run on
EXPOSE 5000

# The CMD is now dynamic, depending on whether it's the API or the worker
CMD ["gunicorn", "-w", "3", "--bind", "0.0.0.0:5000", "-k", "uvicorn.workers.UvicornWorker", "main:app"]
