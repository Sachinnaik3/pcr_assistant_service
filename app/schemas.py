from datetime import datetime, timezone
from enum import Enum
from pydantic import BaseModel, Field

class SourceType(str, Enum):
    PDF = "pdf"
    PPTX = "pptx"
    CONFLUENCE = "confluence"
    MARKDOWN = "markdown"


# Alias so both SourceType and DocumentSourceType imports work everywhere
DocumentSourceType = SourceType


class ProjectSectionCategory(str, Enum):
    PROBLEM_STATEMENT = "PROBLEM_STATEMENT"
    SCOPE = "SCOPE"
    MILESTONES = "MILESTONES"
    DEPENDENCIES = "DEPENDENCIES"
    ARCHITECTURE = "ARCHITECTURE"
    ACCEPTANCE_CRITERIA = "ACCEPTANCE_CRITERIA"
    GENERAL = "GENERAL"


class ParsedDocument(BaseModel):
    doc_id: str
    project_id: str
    title: str
    source_type: SourceType
    source_uri: str
    markdown_content: str


class DocumentChunk(BaseModel):
    chunk_id: str
    doc_id: str
    parent_id: str  # e.g., "pdf_9a8b7c6d5e4f_s007"
    project_id: str
    title: str
    source_type: SourceType
    source_uri: str
    section_heading: str
    section_category: ProjectSectionCategory
    chunk_text: str
    parent_section_content: str
    has_table: bool = False
    has_diagram: bool = False
    image_uris: list[str] = Field(default_factory=list)


class SearchQuery(BaseModel):
    project_id: str
    query: str
    section_categories: list[ProjectSectionCategory] | None = None
    top_k: int = 5


class SearchResult(BaseModel):
    chunk_id: str
    score: float
    section_heading: str
    section_category: ProjectSectionCategory
    source_type: SourceType
    source_uri: str
    content: str
    parent_section_content: str