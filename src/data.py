r"""Data loading.

Both paradigms are converted to ONE common representation, `RelationDocument`:

    Paradigm 1 file : one entry per abstract, with many candidate concept pairs.
    Paradigm 2 file : one entry per candidate pair, the two concepts are marked in
                      the text with [E1]...[\E1] and [E2]...[\E2].

After loading, the rest of the code does not need to know which paradigm it is
dealing with: P1 yields documents with many pairs, P2 yields documents with one pair.
"""
import json
import random
import re
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class Mention:
    offset: int   # character offset in the (unmarked) passage
    length: int   # number of characters


@dataclass(frozen=True)
class ConceptPair:
    entity1: str  # concept id (key in RelationDocument.concepts)
    entity2: str
    relation: int  # 1 = relation exists, 0 = no relation


@dataclass(frozen=True)
class RelationDocument:
    source_id: str                       # id of the original abstract (used to aggregate timings)
    passage: str                         # clean text, without entity markers
    concepts: Dict[str, List[Mention]]   # concept id -> all of its mentions
    pairs: List[ConceptPair]             # candidate pairs to classify


# ---------------------------------------------------------------------------
# Paradigm 2: parse the [E1]/[E2] markers
# ---------------------------------------------------------------------------
_MARKER_PATTERN = re.compile(r"\[E([12])\](.*?)\[\\E\1\]", re.DOTALL)


def parse_marked_text(marked_text: str) -> Tuple[str, Dict[str, List[Mention]]]:
    """Remove [E1]/[E2] markers and return (clean_text, mentions per concept).

    The returned character offsets refer to the CLEAN text, so they can be matched
    directly to the tokenizer's offset mapping.
    """
    mentions: Dict[str, List[Mention]] = {"E1": [], "E2": []}
    clean_parts: List[str] = []
    clean_length = 0
    cursor = 0

    for match in _MARKER_PATTERN.finditer(marked_text):
        prefix = marked_text[cursor:match.start()]
        clean_parts.append(prefix)
        clean_length += len(prefix)

        mention_text = match.group(2)
        concept_id = f"E{match.group(1)}"
        if not mention_text:
            raise ValueError(f"Found an empty {concept_id} mention.")

        mentions[concept_id].append(Mention(clean_length, len(mention_text)))
        clean_parts.append(mention_text)
        clean_length += len(mention_text)
        cursor = match.end()

    clean_parts.append(marked_text[cursor:])

    for concept_id, found in mentions.items():
        if not found:
            raise ValueError(f"The sample text contains no {concept_id} mention.")
    return "".join(clean_parts), mentions


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------
def _load_paradigm1(raw: dict) -> List[RelationDocument]:
    documents = []
    for doc_id, doc in raw.items():
        concepts = {
            concept_id: [Mention(m["offset"], m["length"]) for m in concept["entities"]]
            for concept_id, concept in doc["concepts"].items()
        }
        pairs = [
            ConceptPair(p["entity1"], p["entity2"], int(p["relation"]))
            for p in doc["concept_pairs"]
        ]
        documents.append(RelationDocument(str(doc_id), doc["passage"], concepts, pairs))
    return documents


def _load_paradigm2(raw: dict) -> List[RelationDocument]:
    documents = []
    for sample_id, sample in raw.items():
        if "text" not in sample or "relation" not in sample:
            raise ValueError(f"Sample {sample_id} must contain 'text' and 'relation'.")
        relation = int(sample["relation"])
        if relation not in (0, 1):
            raise ValueError(f"Invalid relation label in sample {sample_id}.")

        passage, mentions = parse_marked_text(sample["text"])
        documents.append(RelationDocument(
            # Several samples can come from the same abstract; keep that link for timing.
            source_id=str(sample.get("doc_id", sample_id)),
            passage=passage,
            concepts=mentions,
            pairs=[ConceptPair("E1", "E2", relation)],
        ))
    return documents


def load_documents(path: str, paradigm: int) -> List[RelationDocument]:
    with open(path, encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{path} must contain a non-empty dictionary.")
    return _load_paradigm1(raw) if paradigm == 1 else _load_paradigm2(raw)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def undersample_negatives(
    doc: RelationDocument, drop_prob: float, rng=random
) -> Optional[RelationDocument]:
    """Randomly drop negative pairs of a document (training only).

    Returns None when no pair is left, so the caller can skip the document
    (and avoid running the encoder for nothing).
    """
    kept = [p for p in doc.pairs if p.relation == 1 or rng.random() >= drop_prob]
    return replace(doc, pairs=kept) if kept else None


def print_dataset_statistics(name: str, documents: List[RelationDocument]) -> None:
    labels = [p.relation for d in documents for p in d.pairs]
    total, positives = len(labels), sum(labels)
    print(f"\n========== {name} ==========")
    print(f"Documents:  {len(documents)}")
    print(f"Pairs:      {total}")
    print(f"Positives:  {positives} ({positives / total:.2%})")
    print(f"Negatives:  {total - positives} ({(total - positives) / total:.2%})")
