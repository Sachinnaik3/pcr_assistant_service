import base64
import hashlib
import io
import re
from pathlib import Path

import httpx
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from google import genai
from google.genai.errors import APIError
from PIL import Image

from app.config import settings
from app.schemas import ParsedDocument, SourceType

DIAGRAM_PROMPT = """
Analyze this image from a project document.
- If it is an architecture, workflow, state machine, ER, or dependency diagram: summarize the components and data flow, and provide a valid Mermaid v10 diagram (using ONLY `graph TD`, `flowchart LR`, `sequenceDiagram`, `stateDiagram-v2`, or `erDiagram` — never PlantUML keywords like `actor` or `rectangle`).
- If it is a timeline, Gantt chart, table, config snippet, or SQL screenshot: extract all text, dates, milestones, or code accurately in Markdown.
- If it is just a decorative logo or icon: reply ONLY with "DECORATIVE".
""".strip()


class PDFParser:
    def __init__(self) -> None:
        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = True
        pipeline_options.do_table_structure = True
        pipeline_options.generate_picture_images = True

        self.converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            }
        )
        self.genai_client = genai.Client(api_key=settings.google_api_key)

    def _describe_with_openrouter(self, image: Image.Image, idx: int) -> str | None:
        """Fallback VLM call via OpenRouter when Gemini hits quota/rate limits."""
        if not settings.openrouter_api_key:
            print(f"  [Error] Picture {idx}: OPENROUTER_API_KEY not configured for fallback")
            return None

        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64_img = base64.b64encode(buf.getvalue()).decode("utf-8")

        try:
            resp = httpx.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {settings.openrouter_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": settings.openrouter_vlm_model,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": DIAGRAM_PROMPT},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/png;base64,{b64_img}"},
                                },
                            ],
                        }
                    ],
                },
                timeout=60.0,
            )
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"].strip()
            if not text or text.upper() == "DECORATIVE":
                print(f"  [Skip] Picture {idx}: OpenRouter VLM marked as DECORATIVE")
                return None
            print(f"  [Fallback OK] Picture {idx}: extracted via OpenRouter ({settings.openrouter_vlm_model})")
            return text
        except Exception as e:
            print(f"  [Error] Picture {idx}: OpenRouter fallback failed: {e}")
            return None

    def _describe_diagram(self, image: Image.Image, idx: int) -> str | None:
        if image.width < 180 or image.height < 40:
            print(f"  [Skip] Picture {idx}: too small ({image.width}x{image.height}px)")
            return None

        # 1. Primary: Google Gemini SDK
        for model_name in [settings.vlm_model, "gemini-3.5-flash-lite"]:
            try:
                response = self.genai_client.models.generate_content(
                    model=model_name,
                    contents=[DIAGRAM_PROMPT, image],
                )
                text = (response.text or "").strip()
                if not text or text.upper() == "DECORATIVE":
                    print(f"  [Skip] Picture {idx}: VLM marked as DECORATIVE")
                    return None
                return text
            except APIError as e:
                print(f"  [Warn] Picture {idx} failed on {model_name}: {e.code} {e.message}")
                continue

        # 2. Fallback: OpenRouter API
        return self._describe_with_openrouter(image, idx)

    def parse(self, file_path: Path, project_id: str) -> ParsedDocument:
        """Converts a PDF into canonical Markdown and saves both .md and diagram PNGs locally."""
        file_bytes = file_path.read_bytes()
        doc_id = f"pdf_{hashlib.sha256(file_bytes).hexdigest()[:12]}"

        result = self.converter.convert(str(file_path))
        doc = result.document

        markdown_text = doc.export_to_markdown()
        print(f"Total pictures detected by Docling: {len(doc.pictures)}")
        doc_images_dir = settings.images_dir / doc_id

        for idx, picture in enumerate(doc.pictures, start=1):
            marker_pos = markdown_text.find("<!-- image -->")
            if marker_pos == -1:
                print(f"  [Stop] No <!-- image --> markers left at Picture {idx}")
                break

            pil_img = picture.get_image(doc)
            if pil_img is None:
                print(f"  [Skip] Picture {idx}: get_image() returned None")
                markdown_text = markdown_text.replace("<!-- image -->", "", 1)
                continue

            description = self._describe_diagram(pil_img, idx)

            if description:
                doc_images_dir.mkdir(parents=True, exist_ok=True)
                img_filename = f"diagram_{idx}.png"
                img_path = doc_images_dir / img_filename
                pil_img.save(img_path, format="PNG")
                print(f"  [Saved] {img_path}")

                image_uri = f"/static/images/{doc_id}/{img_filename}"
                text_before = markdown_text[:marker_pos]
                headings = re.findall(r"^#{1,2}\s+(.+)$", text_before, flags=re.MULTILINE)
                parent_heading = headings[-1].strip() if headings else "Document Overview"

                replacement = (
                    f"\n\n> **Diagram {idx} (Context: {parent_heading}):**\n"
                    f"![Diagram {idx} - {parent_heading}]({image_uri})\n\n"
                    f"{description}\n\n"
                )
            else:
                replacement = ""

            markdown_text = markdown_text.replace("<!-- image -->", replacement, 1)

        markdown_text = re.sub(r"\n{3,}", "\n\n", markdown_text).strip()

        debug_md_path = settings.parsed_dir / f"{doc_id}_{file_path.stem}.md"
        debug_md_path.write_text(markdown_text, encoding="utf-8")

        return ParsedDocument(
            doc_id=doc_id,
            project_id=project_id,
            title=file_path.stem,
            source_type=SourceType.PDF,
            source_uri=file_path.name,
            markdown_content=markdown_text,
        )
