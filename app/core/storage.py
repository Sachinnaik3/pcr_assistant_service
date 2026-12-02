import io
from PIL import Image
from google.cloud import storage

from app.config import settings


class DiagramAssetStorage:
    """Saves extracted diagram PNGs to Google Cloud Storage in prod or local disk in dev."""

    def __init__(self) -> None:
        self._gcs_client = storage.Client() if settings.gcs_bucket_name else None

    def save_diagram(self, doc_id: str, filename: str, image: Image.Image) -> str:
        """Persists a PIL Image as PNG and returns a browser-renderable URI."""
        if self._gcs_client and settings.gcs_bucket_name:
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            buf.seek(0)

            blob_path = f"images/{doc_id}/{filename}"
            bucket = self._gcs_client.bucket(settings.gcs_bucket_name)
            blob = bucket.blob(blob_path)
            blob.upload_from_file(buf, content_type="image/png")
            return f"https://storage.googleapis.com/{settings.gcs_bucket_name}/{blob_path}"

        # Local development fallback
        doc_images_dir = settings.images_dir / doc_id
        doc_images_dir.mkdir(parents=True, exist_ok=True)
        img_path = doc_images_dir / filename
        image.save(img_path, format="PNG")
        return f"/static/images/{doc_id}/{filename}"
