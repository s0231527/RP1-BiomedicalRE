"""
Calculate BioRED concept-pair distances in Stanza dependency graphs.

For each unique annotated concept pair, calculate the shortest path between
any token belonging to any mention of concept 1 and any token belonging to
any mention of concept 2.

Statistics are calculated for:
1. Dependency edges only.
2. Dependency edges plus edges between roots of consecutive sentences.

Unreachable pairs are counted separately and excluded from distance statistics.

The script stops if essential BioC, entity-mapping, token-mapping, or
dependency-tree validation fails.

The cross-sentence graph assumes that consecutive sentence roots are linked.
Check that this matches the graph used by your GCN implementation.
"""

import argparse
import json
import math
import statistics
from collections import defaultdict, deque
from pathlib import Path

import stanza


class ValidationError(RuntimeError):
    """Raised when the input or dependency graph fails validation."""


def reconstruct_text(document):
    """Reconstruct document text using BioC passage offsets."""
    passages = sorted(
        document.get("passages", []),
        key=lambda passage: int(passage["offset"]),
    )

    if not passages:
        raise ValidationError(
            f"Document {document.get('id')}: no passages found."
        )

    end_position = 0

    for passage in passages:
        start = int(passage["offset"])
        passage_text = passage.get("text", "")

        if start < 0:
            raise ValidationError(
                f"Document {document.get('id')}: negative passage offset."
            )

        if start < end_position:
            raise ValidationError(
                f"Document {document.get('id')}: passage offsets overlap."
            )

        end_position = start + len(passage_text)

    characters = [" "] * end_position

    for passage in passages:
        start = int(passage["offset"])
        passage_text = passage.get("text", "")
        characters[start:start + len(passage_text)] = passage_text

    return "".join(characters)


def normalize_text(text):
    """Normalize whitespace for text comparisons."""
    return " ".join(text.split())


def split_concept_ids(raw_identifier):
    """
    Split a BioRED identifier field into individual concept IDs.

    A single annotation can contain multiple concept IDs separated by commas.
    All those concepts refer to the same textual mention.
    """
    if raw_identifier is None:
        return []

    return [
        concept_id.strip()
        for concept_id in str(raw_identifier).split(",")
        if concept_id.strip()
    ]


def collect_concepts_and_relations(document, text):
    """
    Collect concepts, mentions, and annotated relation pairs.

    Relation endpoints can refer to concept IDs or annotation IDs.
    Multiple concept IDs in one annotation are handled separately.
    """
    document_id = document.get("id", "<unknown>")

    concepts = defaultdict(lambda: {"mentions": [], "names": set()})

    # One annotation ID can refer to multiple concept IDs.
    annotation_to_concepts = {}

    seen_annotation_ids = set()

    for passage in document.get("passages", []):
        for annotation in passage.get("annotations", []):

            infons = annotation.get("infons", {})
            annotation_id = annotation.get("id")

            if annotation_id is not None:
                annotation_id = str(annotation_id)

                if annotation_id in seen_annotation_ids:
                    raise ValidationError(
                        f"Document {document_id}: duplicate annotation ID "
                        f"{annotation_id!r}."
                    )

                seen_annotation_ids.add(annotation_id)

            concept_ids = split_concept_ids(
                infons.get("identifier")
            )

            # Ignore annotations without a concept identifier.
            if not concept_ids:
                continue

            mention_text = annotation.get("text", "")

            if not mention_text:
                raise ValidationError(
                    f"Document {document_id}, annotation {annotation_id}: "
                    "missing mention text."
                )

            if annotation_id is not None:
                annotation_to_concepts[annotation_id] = concept_ids

            # Validate every location and add the mention to every concept.
            locations = annotation.get("locations", [])

            if not locations:
                raise ValidationError(
                    f"Document {document_id}, annotation {annotation_id}: "
                    "no mention locations found."
                )

            for location in locations:
                start = int(location["offset"])
                end = start + int(location["length"])

                if start < 0 or end <= start or end > len(text):
                    raise ValidationError(
                        f"Document {document_id}, annotation {annotation_id}: "
                        f"invalid span [{start}, {end})."
                    )

                observed_text = text[start:end]

                if normalize_text(observed_text) != normalize_text(mention_text):
                    raise ValidationError(
                        f"Document {document_id}, annotation {annotation_id}: "
                        f"mention text mismatch at [{start}, {end}). "
                        f"BioC={mention_text!r}; "
                        f"document={observed_text!r}."
                    )

                for concept_id in concept_ids:
                    concepts[concept_id]["names"].add(mention_text)
                    concepts[concept_id]["mentions"].append(
                        (start, end, mention_text)
                    )


    if not concepts:
        raise ValidationError(
            f"Document {document_id}: no concepts with identifiers."
        )

    def resolve_endpoint(endpoint):
        """Resolve a relation endpoint to exactly one concept ID."""
        endpoint = str(endpoint)

        # Prefer an exact concept ID match.
        if endpoint in concepts:
            return endpoint

        # Otherwise, check whether it refers to an annotation ID.
        annotation_concepts = annotation_to_concepts.get(endpoint)

        if annotation_concepts is not None:
            if len(annotation_concepts) == 1:
                return annotation_concepts[0]

            raise ValidationError(
                f"Document {document_id}: relation endpoint {endpoint!r} "
                f"refers to an annotation containing multiple concept IDs: "
                f"{annotation_concepts}. The relation endpoint is ambiguous."
            )

        raise ValidationError(
            f"Document {document_id}: relation endpoint {endpoint!r} "
            "does not match an annotation ID or concept ID."
        )

    relation_pairs = set()
    relation_annotation_count = 0

    for relation in document.get("relations", []):
        infons = relation.get("infons", {})

        if infons.get("entity1") is None or infons.get("entity2") is None:
            raise ValidationError(
                f"Document {document_id}, relation {relation.get('id')}: "
                "missing entity1 or entity2."
            )

        concept1 = resolve_endpoint(infons["entity1"])
        concept2 = resolve_endpoint(infons["entity2"])


        if concept1 == concept2:
            print(
                f"WARNING: Document {document_id}, relation "
                f"{relation.get('id')}: self-relation "
                f"({concept1}), type={infons.get('type')}. "
                "Relation excluded from distance analysis."
            )
            continue

        relation_pairs.add(tuple(sorted((concept1, concept2))))
        relation_annotation_count += 1

    return concepts, relation_pairs, relation_annotation_count


def word_offsets(word):
    """Get character offsets for a Stanza word."""
    start = getattr(word, "start_char", None)
    end = getattr(word, "end_char", None)

    if start is None or end is None:
        parent = getattr(word, "parent", None)

        if parent is not None:
            start = getattr(parent, "start_char", None)
            end = getattr(parent, "end_char", None)

    if start is None or end is None:
        return None, None

    return int(start), int(end)


def is_connected(adjacency, node_ids):
    """Check whether all nodes in a sentence are connected."""
    if not node_ids:
        return False

    visited = {node_ids[0]}
    queue = deque([node_ids[0]])

    while queue:
        current = queue.popleft()

        for neighbour in adjacency[current]:
            if neighbour not in visited:
                visited.add(neighbour)
                queue.append(neighbour)

    return len(visited) == len(node_ids)


def build_graph(text, nlp):
    """
    Build and validate sentence dependency trees.

    Return both the original dependency graph and the graph with
    consecutive sentence-root edges.
    """
    parsed = nlp(text)

    nodes = []
    dependency_graph = []
    roots = []

    for sentence_index, sentence in enumerate(parsed.sentences):
        words = list(sentence.words)

        if not words:
            raise ValidationError(
                f"Stanza sentence {sentence_index} contains no words."
            )

        word_to_node = {}
        sentence_nodes = []

        # Create one graph node for every Stanza word.
        for word in words:
            if word.id in word_to_node:
                raise ValidationError(
                    f"Stanza sentence {sentence_index}: "
                    f"duplicate word ID {word.id}."
                )

            start, end = word_offsets(word)

            if (
                start is None
                or end is None
                or start < 0
                or end <= start
                or end > len(text)
            ):
                raise ValidationError(
                    f"Stanza word {word.text!r} in sentence "
                    f"{sentence_index} has invalid character offsets."
                )

            if text[start:end] != word.text:
                raise ValidationError(
                    f"Stanza offset mismatch for {word.text!r}: "
                    f"document text at [{start}, {end}) is "
                    f"{text[start:end]!r}."
                )

            node_id = len(nodes)

            word_to_node[word.id] = node_id
            sentence_nodes.append(node_id)

            nodes.append({
                "start": start,
                "end": end,
                "sentence": sentence_index,
            })

            dependency_graph.append(set())

        sentence_roots = []
        edge_count = 0

        # Add undirected dependency edges.
        for word in words:
            if word.head == 0:
                sentence_roots.append(word_to_node[word.id])
                continue

            if word.head not in word_to_node:
                raise ValidationError(
                    f"Stanza word {word.text!r}: head ID {word.head} "
                    f"does not exist in sentence {sentence_index}."
                )

            child = word_to_node[word.id]
            head = word_to_node[word.head]

            if child == head:
                raise ValidationError(
                    f"Stanza sentence {sentence_index}: "
                    "self-referential dependency."
                )

            dependency_graph[child].add(head)
            dependency_graph[head].add(child)
            edge_count += 1

        # A dependency tree must have exactly one root and n-1 edges.
        if len(sentence_roots) != 1:
            raise ValidationError(
                f"Stanza sentence {sentence_index} has "
                f"{len(sentence_roots)} roots; expected 1."
            )

        if edge_count != len(words) - 1:
            raise ValidationError(
                f"Stanza sentence {sentence_index} has {edge_count} "
                f"dependency edges for {len(words)} words; "
                f"expected {len(words) - 1}."
            )

        # A connected graph with n-1 edges is a tree.
        if not is_connected(dependency_graph, sentence_nodes):
            raise ValidationError(
                f"Stanza dependency graph for sentence "
                f"{sentence_index} is disconnected."
            )

        roots.append(sentence_roots[0])

    # Add undirected edges between consecutive sentence roots.
    cross_graph = [
        set(neighbours) for neighbours in dependency_graph
    ]

    for root1, root2 in zip(roots, roots[1:]):
        cross_graph[root1].add(root2)
        cross_graph[root2].add(root1)

    return nodes, dependency_graph, cross_graph, len(parsed.sentences)


def map_mentions_to_tokens(document_id, text, nodes, concepts):
    """
    Map every BioRED mention to Stanza word nodes.

    Every non-whitespace character in a mention must be covered by
    at least one mapped token.
    """
    mention_nodes = {}
    mention_count = 0

    for concept_id, concept in concepts.items():
        mapped_mentions = []

        for start, end, mention_text in concept["mentions"]:
            mention_count += 1

            token_ids = [
                index
                for index, node in enumerate(nodes)
                if node["start"] < end and start < node["end"]
            ]

            if not token_ids:
                raise ValidationError(
                    f"Document {document_id}, concept {concept_id}, "
                    f"mention {mention_text!r}: "
                    "no Stanza token overlaps the mention."
                )

            covered_characters = set()

            for token_id in token_ids:
                node = nodes[token_id]

                covered_characters.update(
                    range(
                        max(start, node["start"]),
                        min(end, node["end"]),
                    )
                )

            missing_characters = [
                position
                for position in range(start, end)
                if not text[position].isspace()
                and position not in covered_characters
            ]

            if missing_characters:
                raise ValidationError(
                    f"Document {document_id}, concept {concept_id}, "
                    f"mention {mention_text!r}: Stanza tokens do not "
                    f"cover all mention characters. "
                    f"Example positions: {missing_characters[:10]}."
                )

            mapped_mentions.append(token_ids)

        if not mapped_mentions:
            raise ValidationError(
                f"Document {document_id}, concept {concept_id}: "
                "no mapped mentions."
            )

        mention_nodes[concept_id] = mapped_mentions

    return mention_nodes, mention_count


def shortest_distance(adjacency, sources, targets):
    """Find the shortest path between two sets of token nodes."""
    targets = set(targets)
    distances = {}
    queue = deque()

    for source in sources:
        if source not in distances:
            distances[source] = 0
            queue.append(source)

    while queue:
        current = queue.popleft()

        if current in targets:
            return distances[current]

        for neighbour in adjacency[current]:
            if neighbour not in distances:
                distances[neighbour] = distances[current] + 1
                queue.append(neighbour)

    return None


def analyse_document(document, nlp):
    """Validate a document and calculate its annotated relation distances."""
    document_id = str(document.get("id", "<unknown>"))

    text = reconstruct_text(document)

    concepts, relations, relation_annotation_count = (
        collect_concepts_and_relations(document, text)
    )

    nodes, dependency_graph, cross_graph, sentence_count = (
        build_graph(text, nlp)
    )

    mention_nodes, mention_count = map_mentions_to_tokens(
        document_id,
        text,
        nodes,
        concepts,
    )

    # Combine all mention tokens belonging to each concept.
    concept_nodes = {
        concept_id: sorted({
            node
            for mention in mentions
            for node in mention
        })
        for concept_id, mentions in mention_nodes.items()
    }

    distances = []

    for concept1, concept2 in sorted(relations):
        distances.append({
            "dependency_only": shortest_distance(
                dependency_graph,
                concept_nodes[concept1],
                concept_nodes[concept2],
            ),
            "with_cross_sentence_edges": shortest_distance(
                cross_graph,
                concept_nodes[concept1],
                concept_nodes[concept2],
            ),
        })

    validation = {
        "document_id": document_id,
        "sentence_count": sentence_count,
        "token_count": len(nodes),
        "concept_count": len(concepts),
        "mention_count": mention_count,
        "mapped_mention_count": mention_count,
        "relation_annotation_count": relation_annotation_count,
        "unique_relation_pair_count": len(relations),
    }

    return distances, validation


def summarize(values):
    """Summarize reachable distances and count unreachable pairs."""
    reachable = sorted(
        value for value in values if value is not None
    )

    total = len(values)

    return {
        "relation_pair_count": total,
        "reachable_relation_pair_count": len(reachable),
        "unreachable_relation_pair_count": total - len(reachable),
        "mean_distance": (
            statistics.mean(reachable) if reachable else None
        ),
        "median_distance": (
            statistics.median(reachable) if reachable else None
        ),
        "minimum_distance": (
            min(reachable) if reachable else None
        ),
        "maximum_distance": (
            max(reachable) if reachable else None
        ),
        "90th_percentile_distance": (
            reachable[math.ceil(0.90 * len(reachable)) - 1]
            if reachable
            else None
        ),
    }


def load_documents(path):
    """Load and validate the BioC JSON file."""
    with open(path, encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict) or not isinstance(
        data.get("documents"), list
    ):
        raise ValidationError(
            "Input must be BioC JSON containing a 'documents' list."
        )

    return data["documents"]


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Calculate validated BioRED dependency-graph "
            "distance statistics."
        )
    )

    parser.add_argument(
        "--input",
        required=True,
        help="BioC JSON input file.",
    )

    parser.add_argument(
        "--output",
        default="dependency_distance_summary.json",
        help="Output JSON file.",
    )

    parser.add_argument(
        "--stanza-package",
        default="craft",
        help="Stanza model package.",
    )

    parser.add_argument(
        "--lang",
        default="en",
        help="Stanza language.",
    )

    parser.add_argument(
        "--download-model",
        action="store_true",
        help="Download the Stanza model if it is not installed.",
    )

    args = parser.parse_args()

    if args.download_model:
        stanza.download(
            args.lang,
            package=args.stanza_package,
            processors="tokenize,pos,lemma,depparse",
        )

    nlp = stanza.Pipeline(
        lang=args.lang,
        package=args.stanza_package,
        processors="tokenize,pos,lemma,depparse",
        use_gpu=False,
        verbose=False,
    )

    documents = load_documents(args.input)

    all_distances = []
    document_checks = []

    for index, document in enumerate(documents, start=1):
        try:
            distances, checks = analyse_document(document, nlp)

        except ValidationError as error:
            raise ValidationError(
                f"Validation failed. No new summary was written.\n{error}"
            ) from error

        all_distances.extend(distances)
        document_checks.append(checks)

        if index % 25 == 0 or index == len(documents):
            print(f"Validated {index}/{len(documents)} documents.")

    dependency_values = [
        row["dependency_only"]
        for row in all_distances
    ]

    cross_values = [
        row["with_cross_sentence_edges"]
        for row in all_distances
    ]

    # All relation pairs should be connected after adding
    # edges between consecutive sentence roots.
    if any(value is None for value in cross_values):
        unreachable_count = sum(
            value is None for value in cross_values
        )

        raise ValidationError(
            f"{unreachable_count} relation pairs remain unreachable "
            "after adding consecutive sentence-root edges. "
            "No new summary was written."
        )

    total_mentions = sum(
        item["mention_count"] for item in document_checks
    )

    total_relations = len(all_distances)

    summary = {
        "input_file": str(Path(args.input)),
        "stanza_language": args.lang,
        "stanza_package": args.stanza_package,
        "documents_processed": len(documents),

        "unique_annotated_concept_pair_count": total_relations,

        "distance_definition": (
            "Shortest token-level path between any mention of one "
            "concept and any mention of the other concept. "
            "Each unique annotated concept pair contributes one distance."
        ),

        "statistics_note": (
            "Mean, median, minimum, maximum, and 90th percentile "
            "are calculated over reachable relation pairs only. "
            "Unreachable pairs are counted separately and excluded "
            "from these distance statistics."
        ),

        "without_cross_sentence_edges": summarize(
            dependency_values
        ),

        "with_cross_sentence_edges": summarize(
            cross_values
        ),

        "validation": {
            "status": "passed",
            "documents_validated": len(documents),
            "entity_mentions": total_mentions,
            "mapped_entity_mentions": total_mentions,
            "entity_mention_mapping_coverage": (
                1.0 if total_mentions else None
            ),

            "checks": [
                "BioC passage offsets do not overlap.",
                "BioC mention offsets are within the reconstructed document text.",
                "BioC mention text matches the document text after whitespace normalization.",
                "Multiple concept IDs in one annotation are split and handled separately.",
                "Relation endpoints resolve to existing concept IDs or unambiguous annotation IDs.",
                "Every entity mention maps to one or more Stanza words.",
                "Mapped Stanza words cover every non-whitespace character in each mention.",
                "Every Stanza word has valid character offsets matching the document text.",
                "Every sentence has exactly one dependency root.",
                "Every dependency head refers to a word in the same sentence.",
                "Every sentence has exactly n-1 dependency edges.",
                "Every sentence dependency graph is connected and therefore forms a tree.",
                "All relation pairs are reachable after consecutive sentence roots are connected."
            ],
        },

        "cross_sentence_edge_definition": (
            "Undirected edges connect the dependency roots "
            "of consecutive Stanza sentences."
        ),
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nAll validation checks passed.")
    print(f"Documents: {len(documents)}")
    print(f"Unique annotated concept pairs: {total_relations}")
    print(
        f"Entity mentions mapped: "
        f"{total_mentions}/{total_mentions}"
    )
    print(f"Summary written to: {output_path.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (ValidationError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"\nERROR: {error}")
