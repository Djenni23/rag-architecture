# Your own documents

Drop any `.pdf`, `.txt`, `.md`, `.docx` or `.pptx` file in this folder and
re-run the ingest step - the loader picks up every supported file recursively:

```bash
python scripts/ingest.py
```

Scanned PDFs with no text layer are skipped with a warning; they would need OCR.
