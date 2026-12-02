import os

# Must run before importing app.config.settings in CI where .env does not exist
os.environ.setdefault("GOOGLE_API_KEY", "test-ci-dummy-google-api-key")
os.environ.setdefault("LANGFUSE_PUBLIC_KEY", "")
os.environ.setdefault("LANGFUSE_SECRET_KEY", "")
