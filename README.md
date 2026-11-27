# PDF RAG tutor

This project indexes `document_loader/Unit_3_Java_Questions_and_Answers.pdf`
with FastEmbed and an in-memory Qdrant collection, retrieves relevant passages,
and uses NVIDIA's API to answer questions from those passages.

## Setup

From the project directory, install the dependencies and provide an NVIDIA API
key in a `.env` file:

```text
NVIDIA_API_KEY=your_api_key
```

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirement.txt
```

The first run downloads the FastEmbed model. The local tests do not need an
NVIDIA API key; running `main.py` requires one to generate an answer.

## Ask a question

```powershell
.\.venv\Scripts\python.exe main.py --question "What is Java and what are its main features?"
```

## Test PDF ingestion and retrieval

```powershell
.\.venv\Scripts\python.exe -m unittest -v
```

The tests load the bundled PDF and exercise local vector retrieval without
calling the NVIDIA API.