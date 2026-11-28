# Vision-Language & Document OCR Open-Weight Models

Document understanding and optical character recognition (OCR) have shifted from traditional heuristic bounding-box pipelines (like Tesseract) to **Document Vision-Language Models (VLMs)** and **hybrid neural parsers**. These modern architectures transcribe complex multi-column reading flows, extract nested tables into standard HTML/Markdown, and convert mathematical equations directly into LaTeX syntax.

---

## 1. Master OCR & Document VLM Comparison Matrix

| Model Identifier | Developer | Architecture Type | Parameters | Ideal Compute | Primary Strengths | Best Use Case | License |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`olmOCR / olmOCR 2`** | Allen Institute for AI (Ai2) | End-to-End VLM (Qwen2-VL Base + RLVR) | ~7B (or quantized) | GPU / Apple Silicon (Metal) | Natural reading order, header/footer suppression, clean Markdown serialization | Converting massive volumes of PDFs into clean Markdown for RAG & LLMs | Apache 2.0 |
| **`MinerU (PDF-Extract-Kit)`** | OpenDataLab | Modular Neural Pipeline | Multi-Model (~1.2B total) | GPU / Apple Silicon | LaTeX formulas, complex merged tables, multi-column scientific layouts | Academic research papers, technical textbooks, corporate financial reports | Apache 2.0 |
| **`GOT-OCR 2.0`** | StepFun / Megvii | Unified End-to-End VLM | **~580M** | CPU or lightweight GPU | Extreme speed, unified single-pass tokenization, scene text + charts + sheet music | Fast general OCR, single-image table extraction, lightweight servers | Apache 2.0 |
| **`Surya & Marker`** | Vik Paruchuri (Datalab) | Modular Vision Models | **~650M total** | CPU / MPS / GPU | 90+ languages, line-level detection, table structure, layout analysis | Local workstation PDF-to-Markdown conversion without heavy GPU clusters | GPL-3.0 |
| **`PaddleOCR (PP-OCRv4)`** | Baidu | Modular CNN + CRNN / ViT | **~15M to 120M** | Mobile, CPU, GPU | Sub-50ms latency, 80+ languages, ultra-low resource consumption | Invoices, receipts, ID cards, license plates, edge hardware | Apache 2.0 |
| **`PaddleOCR-VL (v1.6)`** | Baidu | Layout-Aware VLM | ~1.2B | GPU / MPS | Top OmniDocBench score (~96.3), complex CJK and Latin structural parsing | High-accuracy enterprise document processing | Apache 2.0 |
| **`Qwen2.5-VL (3B / 7B)`** | Alibaba Cloud | Frontier Vision-Language Model | 3B & 7B | GPU / Apple Silicon (Metal) | Native dynamic resolution, QwenVL HTML table format, visual grounding | General visual reasoning + full-page high-resolution transcription | Apache 2.0 |

---

## 2. In-Depth Architectural Profiles

### 1. olmOCR & olmOCR 2 (Allen Institute for AI)
* **The "PDF to LLM" Problem:** Standard OCR often scrambles multi-column layouts, interleaves running headers/footers into middle sentences, and mangles tables into disconnected text. olmOCR is trained explicitly to output clean, linearized GitHub Markdown.
* **Architecture:**
  * Uses a fine-tuned **Qwen2-VL 7B** base.
  * **Document Anchoring:** Pulls extractable text metadata (when present in digital PDFs) and feeds it alongside the rendered high-resolution image into the prompt to anchor recognition fidelity.
  * **Reinforcement Learning with Verifiable Rewards (RLVR):** In olmOCR 2, model responses are scored against programmatically verifiable syntax trees (valid Markdown tables, valid LaTeX math equations) to eliminate format collapse.

### 2. MinerU / PDF-Extract-Kit (OpenDataLab)
* **Pipeline Decomposition:** Rather than forcing a single neural network to handle every task, MinerU coordinates specialized state-of-the-art models:
  1. **Layout Detection (YOLOv8 / LayoutLMv3):** Labels bounding boxes as paragraphs, tables, images, formulas, or headers.
  2. **Formula Extraction (UniMERNet):** Translates math equations into LaTeX (`$...$` or `$$...$$`).
  3. **Table Structure Parser (StructEqTable):** Reconstructs cell rows, columns, and spans into HTML `<table>` or Markdown format.
  4. **Text Recognition (PaddleOCR / PP-OCR):** High-speed verbatim character extraction.
* **Best For:** Heavy scientific literature (ArXiv papers, biomedical journals, patents).

### 3. GOT-OCR 2.0 (General OCR Theory)
* **End-to-End Philosophy:** Replaces the traditional "text detector $\to$ text recognizer $\to$ post-processor" pipeline with a single unified sequence-to-sequence model.
* **Architecture:**
  * **High-Resolution Vision Encoder (ViT):** Compresses visual text tokens into 1024-d hidden representations.
  * **Decoder (580M Parameters):** Employs an autoregressive decoder that directly emits plain text, LaTeX equations, formatted tables, or bounding-box coordinates based on user task tokens.
* **Performance:** Executes single-page OCR in **<800ms** on an Apple M4 Pro or modern GPU.

### 4. Surya & Marker (Vik Paruchuri)
* **Surya:** A modular deep-learning suite covering:
  * Text line detection (replaces legacy CRAFT).
  * Text recognition across 90+ languages.
  * Reading order determination.
  * Table layout detection.
* **Marker:** An open-source CLI and Python library that utilizes Surya to convert full-length PDF books and documents into formatted Markdown at high speed on local CPUs and Apple Silicon GPUs.

### 5. Qwen2.5-VL (Alibaba)
* **Native Dynamic Resolution:** Unlike older models that squished images into rigid $224\times224$ or $448\times448$ grids, Qwen2.5-VL ingests images at their native aspect ratios and resolutions, dynamically mapping image patches into variable numbers of vision tokens.
* **QwenVL HTML Structure:** Serializes tables into valid semantic HTML (`<table>`, `<tr>`, `<td>`, `colspan`, `rowspan`), preventing columns from collapsing during complex financial spreadsheet extraction.

---

## 3. How to Run Open-Weight OCR Models

### Recipe A: GOT-OCR 2.0 in Python (Instant Single-Image OCR)

```python
import torch
from transformers import AutoModel, AutoTokenizer

model_name = "stepfun-ai/GOT-OCR2_0"
device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModel.from_pretrained(
    model_name,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    device_map=device
)
model.eval()

# 1. Plain Text OCR
res = model.chat(tokenizer, image_path="invoice.png", ocr_type="ocr")
print("Extracted Text:\n", res)

# 2. Formatted Table / Document OCR to Markdown
res_format = model.chat(tokenizer, image_path="table.png", ocr_type="format")
print("Markdown Output:\n", res_format)
```

---

### Recipe B: Batch PDF-to-Markdown with `Marker` (Local CLI)

Marker is ideal for batch converting entire PDF folders directly into clean Markdown files:

```bash
# Install marker-pdf in your Python virtualenv
pip install marker-pdf

# Convert a single PDF to clean Markdown with extracted images and tables
marker_single /path/to/research_paper.pdf /path/to/output_dir

# Convert an entire directory of PDFs in parallel
marker /path/to/pdf_folder /path/to/output_folder --workers 4
```

---

### Recipe C: High-Accuracy Table & Document Parsing with `Qwen2.5-VL`

```python
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

model_name = "Qwen/Qwen2.5-VL-7B-Instruct"
device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map=device
)
processor = AutoProcessor.from_pretrained(model_name)

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": "complex_table.png"},
            {"type": "text", "text": "Extract all tables from this document into clean HTML format and transcribe all text in correct reading order."}
        ]
    }
]

text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
image_inputs, video_inputs = process_vision_info(messages)
inputs = processor(
    text=[text],
    images=image_inputs,
    videos=video_inputs,
    padding=True,
    return_tensors="pt"
).to(device)

generated_ids = model.generate(**inputs, max_new_tokens=1024)
output_text = processor.batch_decode(
    generated_ids,
    skip_special_tokens=True,
    clean_up_tokenization_spaces=False
)
print(output_text[0])
```

---

### Recipe D: High-Speed Edge OCR with `PaddleOCR`

For receipts, vehicle plates, or single-line text where latency is under 50ms:

```python
from paddleocr import PaddleOCR

# Initializes detection and recognition models (downloads PP-OCRv4 automatically)
ocr = PaddleOCR(use_angle_cls=True, lang="en") 

result = ocr.ocr("receipt.jpg", cls=True)
for line in result[0]:
    bbox, (text, confidence) = line[0], line[1]
    print(f"[{confidence*100:.1f}%] {text}")
```
