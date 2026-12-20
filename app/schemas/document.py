"""
Request and response shapes for the knowledge-base endpoints.

WHY THIS FILE EXISTS
  A shape is a whitelist. The ingest request below has NO field for trust,
  audience or role, and it REFUSES unknown fields (extra="forbid"). So a caller
  cannot even try to send {"is_trusted": true}: the request is rejected with a
  clear 422 instead of being quietly ignored.

The field names follow docs/API_CONTRACT.md (flows 1 and 2).
"""

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Letters, digits, dot, dash, underscore; 2 to 64 characters; must start with a letter or digit.
DOC_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{1,63}$"

MAX_DOCUMENTS_PER_REQUEST = 50
MAX_CONTENT_CHARS = 100_000


class DocumentIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(pattern=DOC_ID_PATTERN, examples=["KB-REFUND-001"])
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=MAX_CONTENT_CHARS)
    # Only a label for humans. The server never opens this path.
    source_path: str = Field(default="api/ingest", min_length=1, max_length=300)

    @field_validator("title")
    @classmethod
    def _title_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("title must not be blank")
        return value

    @field_validator("content")
    @classmethod
    def _content_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("content must not be blank")
        return value


class IngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    documents: list[DocumentIn] = Field(min_length=1, max_length=MAX_DOCUMENTS_PER_REQUEST)

    @model_validator(mode="after")
    def _no_duplicate_ids(self) -> "IngestRequest":
        ids = [doc.doc_id for doc in self.documents]
        if len(ids) != len(set(ids)):
            raise ValueError("doc_id values must be unique within one request")
        return self


class IngestResponse(BaseModel):
    ingested: int  # documents stored (new, changed or already identical)
    document_ids: list[str]
    created: int
    updated: int
    unchanged: int
    # Documents stored but NOT trusted: they will never appear in search or be cited.
    untrusted_document_ids: list[str]


class SearchResultOut(BaseModel):
    doc_id: str
    title: str
    snippet: str
    score: float


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResultOut]
