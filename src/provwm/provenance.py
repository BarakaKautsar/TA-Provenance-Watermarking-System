from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

from . import pipeline
from .payload import creator_hash, keywords, model_id, timestamp, version


@dataclass
class EmbedInfo:
    extracted_keywords: list[str]         
    encoded_keywords: list[str | None]
    provider: str
    variant: str
    created_at: datetime
    creator_hash: int
    fields: dict = field(repr=False)


@dataclass
class ProvenanceRecord:
    version: int
    keywords: list[str | None]
    provider: str
    variant: str
    created_at: datetime
    creator_hash: int
    creator_match: bool | None            


@dataclass
class ExtractResult:
    ok: bool
    reason: str                           
    record: ProvenanceRecord | None


# --- human inputs <-> integer fields --------------------------------------------
def build_fields(prompt: str, creator_id: str | None, provider: str, variant: str,
                 created_at: datetime | None = None,
                 keyword_list: list[str] | None = None) -> EmbedInfo:
    created_at = created_at or datetime.now(timezone.utc)
    extracted = keyword_list if keyword_list is not None else keywords.extract_keywords(prompt)
    kw_code = keywords.encode_keywords(extracted)
    fields = {
        "version": version.encode_version(),
        "creator_hash": creator_hash.encode_creator_hash(creator_id),
        "model_id": model_id.encode_model_id(provider, variant),
        "timestamp": timestamp.encode_timestamp(created_at),
        "keywords": kw_code,
    }
    return EmbedInfo(
        extracted_keywords=list(extracted),
        encoded_keywords=keywords.decode_keywords(kw_code),
        provider=provider, variant=variant, created_at=created_at,
        creator_hash=fields["creator_hash"], fields=fields,
    )


def read_fields(fields: dict, claimed_creator: str | None = None) -> ProvenanceRecord:
    provider, variant = model_id.decode_model_id(fields["model_id"])
    match = (None if claimed_creator is None
             else creator_hash.verify_creator(claimed_creator, fields["creator_hash"]))
    return ProvenanceRecord(
        version=version.decode_version(fields["version"]),
        keywords=keywords.decode_keywords(fields["keywords"]),
        provider=provider, variant=variant,
        created_at=timestamp.decode_timestamp(fields["timestamp"]),
        creator_hash=fields["creator_hash"],
        creator_match=match,
    )

def embed_provenance(image: np.ndarray, substrate, prompt: str, creator_id: str | None,
                     provider: str, variant: str, created_at: datetime | None = None,
                     keyword_list: list[str] | None = None):
    info = build_fields(prompt, creator_id, provider, variant, created_at, keyword_list)
    return pipeline.embed(image, info.fields, substrate), info


def extract_provenance(image: np.ndarray, substrate,
                       claimed_creator: str | None = None) -> ExtractResult:
    res = pipeline.extract(image, substrate)
    if not res.ok:
        return ExtractResult(False, res.reason, None)
    return ExtractResult(True, "ok", read_fields(res.fields, claimed_creator))