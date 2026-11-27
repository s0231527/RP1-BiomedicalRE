"""Preprocess the original BioRED BioC JSON files for relation extraction.

Expected input files (in --input-dir):
    Train.BioC.JSON
    Dev.BioC.JSON
    Test.BioC.JSON

Modes:
    plain    One record per document; no entity markers.
    document One record per document; every concept gets a document-local E-number.
    pair     One record per candidate concept pair; pair concepts use E1 and E2.

The `document` and `pair` marker formats are compatible with the project's
current data loader: [E1]mention[\\E1] and [E2]mention[\\E2].
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "biored" / "original"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "biored" / "processed"
SPLITS = {
    "train": "Train.BioC.JSON",
    "dev": "Dev.BioC.JSON",
    "test": "Test.BioC.JSON",
}


def load_bioc_documents(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if "documents" not in data or not isinstance(data["documents"], list):
        raise ValueError(f"{path} must contain a BioC 'documents' list.")
    return data["documents"]


def collect_document(doc: dict[str, Any]) -> tuple[str, dict, list[dict]]:
    """Join passages and collect concepts, correcting offsets for the joined text.

    BioC offsets are relative to the original document. Since passages are joined
    with one space, each annotation offset is translated into the joined passage.
    """
    passage_parts: list[str] = []
    concepts: dict[str, dict[str, Any]] = {}
    cursor = 0
    first_bioc_offset = None

    for passage_index, passage in enumerate(doc.get("passages", [])):
        text = passage.get("text", "")
        if passage_index:
            passage_parts.append(" ")
            cursor += 1
        passage_parts.append(text)

        passage_offset = int(passage.get("offset", 0))
        if first_bioc_offset is None:
            first_bioc_offset = passage_offset

        for annotation in passage.get("annotations", []):
            infons = annotation.get("infons", {})
            concept_id = infons.get("identifier")
            if concept_id is None:
                continue
            concept_id = str(concept_id)
            concept_type = infons.get("type")
            concept = concepts.setdefault(
                concept_id, {"type": concept_type, "entities": []}
            )

            for location in annotation.get("locations", []):
                original_offset = int(location["offset"])
                length = int(location["length"])
                local_offset = cursor + (original_offset - passage_offset)
                mention_text = annotation.get("text", "")
                if len(mention_text) != length:
                    # BioC annotations can have multiple locations. For a single
                    # location, the annotation text should normally match length.
                    mention_text = text[original_offset - passage_offset:
                                        original_offset - passage_offset + length]
                actual = "".join(passage_parts)[local_offset:local_offset + length]
                if actual != mention_text:
                    raise ValueError(
                        f"Annotation mismatch in document {doc.get('id')}: "
                        f"expected {mention_text!r}, found {actual!r} "
                        f"at joined offset {local_offset}. Check BioC passage offsets."
                    )
                concept["entities"].append({
                    "text": mention_text,
                    "offset": local_offset,
                    "length": length,
                })
        cursor += len(text)

    passage_text = "".join(passage_parts)
    relation_pairs: dict[tuple[str, str], str] = {}
    for relation in doc.get("relations", []):
        infons = relation.get("infons", {})
        entity1, entity2 = infons.get("entity1"), infons.get("entity2")
        if entity1 is None or entity2 is None:
            continue
        key = tuple(sorted((str(entity1), str(entity2))))
        relation_pairs[key] = infons.get("type", "RELATION")

    return passage_text, concepts, [
        {"entity1": a, "entity2": b,
         "relation": int(tuple(sorted((a, b))) in relation_pairs),
         "type": relation_pairs.get(tuple(sorted((a, b))), "NONE")}
        for i, a in enumerate(concepts)
        for b in list(concepts)[i + 1:]
    ]


def insert_markers(
        passage: str,
        concepts: dict,
        concept_markers: dict[str, str],
) -> tuple[str, dict]:
    """Mark all mentions and return marked passage plus updated concept offsets."""
    mentions = []
    for concept_id, concept in concepts.items():
        marker = concept_markers[concept_id]
        for entity in concept["entities"]:
            mentions.append((entity["offset"], entity["length"], marker,
                             entity["text"], concept_id))
    mentions.sort(key=lambda item: (item[0], item[1]))

    output: list[str] = []
    updated = {
        concept_id: {"type": concept["type"], "entities": []}
        for concept_id, concept in concepts.items()
    }
    old_cursor = 0
    new_cursor = 0

    for offset, length, marker, text, concept_id in mentions:
        end = offset + length
        if offset < old_cursor:
            raise ValueError(
                f"Overlapping mentions detected at offset {offset}; "
                "the marker-based formats cannot represent overlapping spans."
            )
        if passage[offset:end] != text:
            raise ValueError(
                f"Mention {text!r} does not match passage slice "
                f"{passage[offset:end]!r} at offset {offset}."
            )

        prefix = passage[old_cursor:offset]
        output.append(prefix)
        new_cursor += len(prefix)
        output.append(f"[{marker}]")
        new_cursor += len(marker) + 2
        new_offset = new_cursor
        output.append(text)
        new_cursor += len(text)
        output.append(f"[\\{marker}]")
        new_cursor += len(marker) + 3

        updated[concept_id]["entities"].append({
            "text": text, "offset": new_offset, "length": len(text)
        })
        old_cursor = end

    output.append(passage[old_cursor:])
    return "".join(output), updated


def preprocess_document(doc: dict, mode: str) -> dict:
    doc_id = str(doc["id"])
    passage, concepts, pairs = collect_document(doc)

    if mode == "plain":
        return {doc_id: {
            "passage": passage,
            "concepts": concepts,
            "concept_pairs": pairs,
        }}

    if mode == "document":
        concept_markers = {
            concept_id: f"E{index}"
            for index, concept_id in enumerate(concepts, start=1)
        }
        marked_passage, updated_concepts = insert_markers(
            passage, concepts, concept_markers
        )
        return {doc_id: {
            "passage": marked_passage,
            "concepts": updated_concepts,
            "concept_pairs": pairs,
        }}

    if mode == "pair":
        output = {}
        for pair_index, pair in enumerate(pairs):
            c1, c2 = pair["entity1"], pair["entity2"]
            pair_concepts = {c1: concepts[c1], c2: concepts[c2]}
            marked_passage, _ = insert_markers(
                passage, pair_concepts, {c1: "E1", c2: "E2"}
            )
            output[pair_index] = {
                "doc_id": doc_id,
                "text": marked_passage,
                "relation": pair["relation"],
                "type": pair["type"],
            }
        return output

    raise ValueError(f"Unknown preprocessing mode: {mode}")


def output_filename(split: str, mode: str) -> str:
    suffix = {"plain": "", "document": "_marked",
              "pair": "_per_concept_pair"}[mode]
    return f"{split}{suffix}.JSON"


def preprocess_dataset(mode: str, input_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    for split, filename in SPLITS.items():
        input_path = input_dir / filename

        if not input_path.is_file():
            raise FileNotFoundError(
                f"BioRED input file not found: {input_path}"
            )

        print(f"Preprocessing {split}: {input_path}")

        output_data = {}
        sample_id = 0

        for document in load_bioc_documents(input_path):

            if mode == "pair":
                document_data = preprocess_document_pairs(document)

                for record in document_data.values():
                    output_data[sample_id] = record
                    sample_id += 1

            else:
                output_data.update(
                    preprocess_document(document, mode)
                )

        destination = output_dir / output_filename(split, mode)

        with destination.open("w", encoding="utf-8") as handle:
            json.dump(
                output_data,
                handle,
                indent=2,
                ensure_ascii=False
            )

        print(f"  Saved {len(output_data):,} records to {destination}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Preprocess original BioRED BioC files for the RE project."
    )
    parser.add_argument(
        "--mode", choices=("plain", "document", "pair"), default="pair",
        help="plain = no markers; document = mark all concepts per abstract; "
             "pair = one E1/E2-marked sample per concept pair (default: pair).",
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR,
                        help="Directory containing Train/Dev/Test.BioC.JSON.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="Directory in which processed JSON files are written.")
    return parser


def preprocess_document_pairs(doc: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Generate concept-pair samples using the original preprocessing logic."""

    doc_id = str(doc["id"])

    # Original passage and concept collection logic
    unified_passage = ""
    concepts = {}

    for passage in doc["passages"]:
        unified_passage += passage["text"] + " "

        for annotation in passage["annotations"]:
            concept_id = annotation["infons"]["identifier"]

            entity = {
                "text": annotation["text"],
                "offset": annotation["locations"][0]["offset"],
                "length": annotation["locations"][0]["length"],
            }

            if concept_id not in concepts:
                concepts[concept_id] = {
                    "entities": [entity],
                    "type": annotation["infons"]["type"],
                }
            else:
                concepts[concept_id]["entities"].append(entity)

    concept_list = list(concepts.keys())
    output = {}

    # Generate every unordered concept pair
    pair_index = 0

    for i in range(len(concept_list)):
        for j in range(i + 1, len(concept_list)):
            concept1_id = concept_list[i]
            concept2_id = concept_list[j]

            concept1 = concepts[concept1_id]
            concept2 = concepts[concept2_id]

            # Copy entities so entity_nr does not leak into other pairs
            concept1_entities = [
                {**entity, "entity_nr": 1}
                for entity in concept1["entities"]
            ]
            concept2_entities = [
                {**entity, "entity_nr": 2}
                for entity in concept2["entities"]
            ]

            sorted_entities = sorted(
                concept1_entities + concept2_entities,
                key=lambda x: x["offset"],
            )

            # Original relation matching logic
            is_relation = 0
            relation_type = None

            for relation in doc.get("relations", []):
                infons = relation["infons"]

                if (
                        (
                                infons["entity1"] == concept1_id
                                and infons["entity2"] == concept2_id
                        )
                        or
                        (
                                infons["entity2"] == concept1_id
                                and infons["entity1"] == concept2_id
                        )
                ):
                    is_relation = 1
                    relation_type = infons["type"]

            # Original marker insertion logic
            relation_specific_passage = unified_passage
            offset_incr = 0

            for entity in sorted_entities:
                entity_nr = entity["entity_nr"]

                concept_type = (
                    concept1["type"]
                    if entity_nr == 1
                    else concept2["type"]
                )

                extra_char_count = 11 + len(concept_type)

                begin = entity["offset"] + offset_incr
                end = begin + entity["length"]

                if entity_nr == 1:
                    begin_marker = f"[E1][{concept_type}]"
                    end_marker = r"[\E1]"
                else:
                    begin_marker = f"[E2][{concept_type}]"
                    end_marker = r"[\E2]"

                marked_entity = (
                        begin_marker + entity["text"] + end_marker
                )

                relation_specific_passage = (
                        relation_specific_passage[:begin]
                        + marked_entity
                        + relation_specific_passage[end:]
                )

                offset_incr += extra_char_count

            output[pair_index] = {
                "doc_id": doc_id,
                "text": relation_specific_passage,
                "relation": is_relation,
                "type": relation_type,
            }

            pair_index += 1

    return output


def main() -> None:
    args = build_parser().parse_args()
    preprocess_dataset(args.mode, args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
