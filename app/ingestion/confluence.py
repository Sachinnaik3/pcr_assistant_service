"""Fetch Confluence page HTML + attachments."""
from pathlib import Path


def fetch_page(page_url_or_id: str) -> str:
    """Return the page body (storage-format HTML)."""
    raise NotImplementedError


def download_attachments(page_id: str, dest_dir: Path) -> list[Path]:
    """Download page attachments (PDF/PPTX/images) into dest_dir."""
    raise NotImplementedError


def page_to_markdown(html: str) -> str:
    """Convert Confluence HTML to canonical Markdown."""
    raise NotImplementedError
