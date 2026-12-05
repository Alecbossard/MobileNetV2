"""Build, freeze and evaluate an independent, low-prevalence ABO review queue."""
import argparse
import csv
import gzip
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from catalog.data import (
    COLOR_WORD, LISTINGS, PALETTE, candidate_pairs, color_distance, describe_image,
    download, english, image_path, merge_duplicate_photos, opaque, read_listing,
    read_metadata, write_json,
)
from catalog.metrics import rank_order, review_budget
from preprod.pilot_review import make_review

SEED = 510596377
SIZE = 60
MUTATIONS = ("photo_swap", "attribute_edit", "photo_swap")
RULE = "exactly one recognized canonical title color and one attribute color; 1 if different, 0 otherwise"
VERDICTS = {"consistent", "inconsistent", "indeterminate"}


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def palette(value):
    return {PALETTE[word] for word in COLOR_WORD.findall(value.casefold())}


def raw_frame(reference, image_paths):
    """Retain modeled colors while permitting untampered title/attribute disagreement."""
    result = {}
    for key in LISTINGS:
        with gzip.open(reference / "raw" / key.rsplit("/", 1)[-1], "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                listing = read_listing(row)
                color = english(row, "color")
                colors = palette(color.get("value", "")) or palette(" ".join(color.get("standardized_values", [])))
                if not (listing.title and listing.language.startswith("en_") and listing.brand
                        and listing.product_type and len(colors) == 1 and listing.image_id in image_paths):
                    continue
                cached = result.get(listing.item_id)
                if cached is None or (listing.language == "en_US") > (cached.language == "en_US"):
                    result[listing.item_id] = replace(listing, color=next(iter(colors)))
    return result


def same_photo(first, second):
    if first.file_sha256 == second.file_sha256:
        return True
    distance = (first.difference_hash ^ second.difference_hash).bit_count()
    return distance <= 6 and color_distance(first, second) <= 0.25


def source_record(listing, signature, image_paths):
    relative = image_path(listing.image_id, image_paths)
    return {
        "item_id": listing.item_id, "image_id": listing.image_id, "title": listing.title,
        "attributes": listing.attributes, "source_object": relative.replace("images/", "images/small/", 1),
        "image_sha256": signature.file_sha256, "image_difference_hash": f"{signature.difference_hash:032x}",
    }


def method_hashes():
    package = Path(__file__).parents[1]
    return {
        name: file_sha(path)
        for name, path in {
            "pilot": Path(__file__), "review": Path(__file__).with_name("pilot_review.py"),
            **{f"catalog_{name}": package / "catalog" / f"{name}.py"
               for name in ("model", "metrics", "data")},
        }.items()
    }


def build(reference, bundle, root, workers):
    if (root / "private" / "protocol.json").is_file():
        raise ValueError("This review packet is already frozen. Use a new --root to prepare another.")
    reference_meta = read_json(reference / "preparation.json")
    original_manifest = reference / "manifest.jsonl"
    original_rows = read_rows(original_manifest)
    manifest_sha = file_sha(original_manifest)
    selection_path = bundle / "selection.json"
    selection = read_json(selection_path)
    if manifest_sha != reference_meta["manifest_sha256"] or manifest_sha != selection["manifest_sha256"]:
        raise ValueError("Reference training provenance differs from the manifest.")
    if selection["selected"] != "concat" or any(
        file_sha(bundle / name) != checksum for name, checksum in selection["artifact_sha256"].items()
    ):
        raise ValueError("Expected the frozen concat bundle.")

    restricted, families, image_paths, source_hashes = read_metadata(reference, workers)
    if reference_meta["source_metadata_sha256"] != source_hashes:
        raise ValueError("The official ABO metadata cache has changed.")
    original_candidates = candidate_pairs(restricted, reference_meta["seed"])
    ranked_types = sorted(original_candidates, key=lambda kind: (-len(original_candidates[kind]), kind))
    max_per_type = max(40, reference_meta["pair_limit"] // 2)
    original_candidates = {kind: original_candidates[kind][:max_per_type] for kind in ranked_types[:12]
                           if len(original_candidates[kind]) >= 3}
    candidate_source = {item.image_id: item for pairs in original_candidates.values()
                        for pair in pairs for item in pair}

    with ThreadPoolExecutor(workers) as pool:
        signatures = dict(zip(candidate_source, pool.map(
            lambda listing: describe_image(reference / image_path(listing.image_id, image_paths)),
            candidate_source.values(),
        )))
    merge_duplicate_photos(original_candidates, signatures, families)
    excluded = {families.find(row["source_item_id"]) for row in original_rows}
    # All photos considered during benchmark cohort construction form the deduplication reference.
    reference_images = list(signatures.values())
    frame = raw_frame(reference, image_paths)
    candidates = [listing for listing in frame.values() if families.find(listing.item_id) not in excluded]
    groups = defaultdict(list)
    for listing in candidates:
        groups[listing.product_type].append(listing)
    pilot_types = sorted(groups, key=lambda kind: (-len(groups[kind]), kind))[:10]

    print(f"Selecting {SIZE} rows from {len(candidates)} held-out eligible sources", flush=True)
    pilot_families = set()
    rows = []
    accepted_photos = []
    private_dir = root / "private"
    public_dir = root / "review"

    def acquire(listing):
        relative = image_path(listing.image_id, image_paths)
        path = download(relative.replace("images/", "images/small/", 1), private_dir / "source" / relative)
        return path, describe_image(path)

    def collision(signature):
        return any(same_photo(signature, other) for other in (*reference_images, *accepted_photos))

    def publish(source, raw_photo, shown_photo, kind="untouched", donor=None, color=None):
        family = families.find(source.item_id)
        code = opaque(SEED, "opaque review ID", source.item_id)[:12]
        dest = public_dir / "photos" / f"{code}.jpg"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(shown_photo[0], dest)
        attributes = source.attributes
        if color is not None:
            attributes["color"] = color
        rows.append({
            "id": code, "title": source.title, "image": f"review/photos/{code}.jpg",
            "attributes": attributes, "family": opaque(SEED, "opaque family", family)[:24],
            "kind": kind, "source": source_record(source, raw_photo[1], image_paths),
            "donor": source_record(donor[0], donor[1][1], image_paths) if donor else None,
            "shown_image_sha256": shown_photo[1].file_sha256,
        })
        pilot_families.add(family)
        accepted_photos.append(raw_photo[1])
        if donor:
            accepted_photos.append(donor[1][1])

    variant_pairs = candidate_pairs(restricted, SEED)
    mutation_pool = [pair for kind in pilot_types for pair in variant_pairs.get(kind, [])
                     if families.find(pair[0].item_id) not in excluded]
    mutation_pool.sort(key=lambda pair: opaque(SEED, "inject", pair[0].item_id, pair[1].item_id))
    mutations = iter(MUTATIONS)
    kind = next(mutations, None)
    for source, donor in mutation_pool:
        if kind is None:
            break
        if families.find(source.item_id) in pilot_families or families.find(source.item_id) != families.find(donor.item_id):
            continue
        raw_photo, donor_photo = acquire(source), acquire(donor)
        if (collision(raw_photo[1]) or collision(donor_photo[1])
                or same_photo(raw_photo[1], donor_photo[1])
                or color_distance(raw_photo[1], donor_photo[1]) < 0.40):
            continue
        shown_photo = donor_photo if kind == "photo_swap" else raw_photo
        color = donor.color if kind == "attribute_edit" else None
        publish(source, raw_photo, shown_photo, kind, (donor, donor_photo), color)
        kind = next(mutations, None)
    if kind is not None:
        raise ValueError("Insufficient independent visible variant pairs for prespecified mutations.")

    queues = []
    for product_type in pilot_types:
        ordered = sorted(groups[product_type], key=lambda item: opaque(SEED, "untouched", item.item_id))
        queues.append(iter(ordered))
    while queues and len(rows) < SIZE:
        remaining = []
        for queue in queues:
            for listing in queue:
                if families.find(listing.item_id) in pilot_families:
                    continue
                photo = acquire(listing)
                if collision(photo[1]):
                    continue
                publish(listing, photo, photo)
                remaining.append(queue)
                break
            if len(rows) == SIZE:
                break
        queues = remaining
    if len(rows) != SIZE:
        raise ValueError("The complete prespecified queue could not be prepared.")
    shown_checksums = {row["shown_image_sha256"] for row in rows}
    if len(shown_checksums) != SIZE or len(pilot_families) != SIZE or pilot_families & excluded:
        raise ValueError("Pilot uniqueness/independence check failed.")

    rows.sort(key=lambda row: row["id"])
    private_dir.mkdir(parents=True, exist_ok=True)
    write_json(private_dir / "rows.json", rows)
    make_review(public_dir, rows)
    protocol = {
        "version": 1, "seed": SEED, "rows": SIZE, "source": "official ABO S3 small JPEGs + all listing shards",
        "review_fraction": 0.05, "queue_budget": review_budget(SIZE), "tie_breaker": "opaque ID ascending",
        "reference_manifest_sha256": manifest_sha, "reference_selection_sha256": file_sha(selection_path),
        "reference_bundle_sha256": selection["artifact_sha256"], "reference_photo_candidates_checked": len(signatures),
        "abo_source_metadata_sha256": source_hashes, "source_product_types": pilot_types,
        "eligible_held_out_sources_before_type_filter": len(candidates),
        "family_join": "Same benchmark joins by ABO IDs, models, normalized titles and candidate main-image fingerprints.",
        "pilot_photo_dedup": "Exact SHA-256 or <=6 128-bit dHash bits with RGB histogram TV <=0.25 against benchmark and pilot.",
        "untouched_sampling": "Round-robin, ten largest type pools; seeded hash selection within product type.",
        "mutation_seeding": "Seeded variant-pair order before untouched sampling; same-family pairs, differing colors, histogram TV >= 0.40.",
        "mutations": dict(Counter(MUTATIONS)), "synthetic_label": "Is the row one of the prespecified edits?",
        "human_ground_truth": "Independent blind verdict. Untouched ABO records have unknown correctness.",
        "annotation_policy": "Include clear visible or explicit contradictions. Use indeterminate when evidence cannot support a verdict.",
        "methods": {"concat": "Validation-selected frozen catalog scorer", "color_rule": RULE},
        "private_rows_sha256": file_sha(private_dir / "rows.json"),
        "review_html_sha256": file_sha(public_dir / "index.html"),
        "method_sha256": method_hashes(),
    }
    write_json(private_dir / "protocol.json", protocol)
    print(f"Frozen {SIZE} independent rows, budget {protocol['queue_budget']}. Blind review: {public_dir / 'index.html'}")


def rule_scores(rows):
    result = []
    for row in rows:
        title_colors = palette(row["title"])
        attr_colors = palette(row["attributes"].get("color", ""))
        result.append(float(len(title_colors) == len(attr_colors) == 1 and title_colors != attr_colors))
    return result


def load_frozen(root, bundle):
    private = root / "private"
    protocol = read_json(private / "protocol.json")
    if (method_hashes() != protocol["method_sha256"]
            or file_sha(private / "rows.json") != protocol["private_rows_sha256"]
            or file_sha(root / "review" / "index.html") != protocol["review_html_sha256"]
            or file_sha(bundle / "selection.json") != protocol["reference_selection_sha256"]
            or any(file_sha(bundle / name) != digest for name, digest in protocol["reference_bundle_sha256"].items())):
        raise ValueError("Pilot rows, review packet, scorer bundle or protocol implementation changed after freeze.")
    rows = read_json(private / "rows.json")
    if any(file_sha(root / row["image"]) != row["shown_image_sha256"] for row in rows):
        raise ValueError("One or more frozen pilot photos changed.")
    return protocol, rows


def review_summary(queue, known, unknown):
    hits = len(queue & known)
    queued_uncertain = len(queue & unknown)
    outside_uncertain = len(unknown - queue)
    total = len(known)
    return {
        "queue_size": len(queue), "known_positives": total, "known_hits": hits,
        "queue_indeterminate_or_unreviewed": queued_uncertain,
        "precision_known_lower": hits / len(queue),
        "precision_possible_upper": (hits + queued_uncertain) / len(queue),
        "recall_known": hits / total if total else None,
        "recall_possible_lower": hits / (total + outside_uncertain) if total + outside_uncertain else None,
        "recall_possible_upper": ((hits + queued_uncertain) / (total + queued_uncertain)
                                  if total + queued_uncertain else None),
    }


def report_annotations(root, csv_path, output, reviewer, annotator):
    private = root / "private"
    protocol = read_json(private / "protocol.json")
    scores_file = private / "scores.json"
    scores = read_json(scores_file)
    rows = read_json(private / "rows.json")
    if scores["protocol_sha256"] != file_sha(private / "protocol.json"):
        raise ValueError("Saved scores differ from the frozen review queue.")
    ids = {row["id"] for row in rows}
    statuses = {}
    notes = {}
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        for record in csv.DictReader(stream):
            item, verdict = record["id"], record["verdict"]
            if item not in ids or item in statuses or verdict not in VERDICTS | {""}:
                raise ValueError(f"Unknown, repeated or invalid review annotation: {item}")
            statuses[item] = verdict
            notes[item] = record.get("note", "")
    unknown = {item for item in ids if statuses.get(item) not in {"consistent", "inconsistent"}}
    known = {item for item in ids if statuses.get(item) == "inconsistent"}
    negatives = ids - known - unknown
    cohort = {
        "untouched": {row["id"] for row in rows if row["kind"] == "untouched"},
        "injected": {row["id"] for row in rows if row["kind"] != "untouched"},
    }
    methods = {}
    catches = {}
    for name, result in scores["methods"].items():
        ordered_queue = result["queue"]
        queue = set(ordered_queue)
        catches[name] = queue & known
        methods[name] = {
            **review_summary(queue, known, unknown),
            "queue": [{"id": item, "verdict": statuses.get(item) or "unreviewed",
                       "note": notes.get(item, "")} for item in ordered_queue],
            "known_false_positives": sorted(queue & negatives),
            "known_inconsistent_caught": sorted(catches[name]),
            "by_cohort": {
                key: {"known_positives": len(known & cohort_ids),
                      "known_hits": len(queue & known & cohort_ids),
                      "known_false_positives": len(queue & negatives & cohort_ids),
                      "queued_unknown": len(queue & unknown & cohort_ids),
                      "total_unknown": len(unknown & cohort_ids),
                      "recall_known": (len(queue & known & cohort_ids) / len(known & cohort_ids)
                                       if known & cohort_ids else None)}
                for key, cohort_ids in cohort.items()
            },
        }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / f"adjudicated_{reviewer}.json", {
        "reviewer": reviewer, "annotator": annotator,
        "protocol_sha256": scores["protocol_sha256"], "annotation_sha256": file_sha(csv_path),
        "scores_sha256": file_sha(scores_file),
        "verdict_counts": dict(Counter(statuses.get(item) or "unreviewed" for item in sorted(ids))),
        "synthetic_edits_by_verdict": dict(Counter(
            statuses.get(row["id"]) or "unreviewed" for row in rows if row["kind"] != "untouched"
        )),
        "reviewed_budget": protocol["queue_budget"],
        "known_inconsistent_ids": sorted(known), "indeterminate_or_unreviewed_ids": sorted(unknown),
        "caught_by_both": sorted(catches["concat"] & catches["color_rule"]),
        "caught_by_concat_only": sorted(catches["concat"] - catches["color_rule"]),
        "caught_by_rule_only": sorted(catches["color_rule"] - catches["concat"]),
        "methods": methods,
    })


def score(root, bundle, output):
    protocol, rows = load_frozen(root, bundle)
    from catalog.model import CatalogScorer

    scorer = CatalogScorer(bundle, cache_dir=root / "private" / "features")
    model_scores = scorer.score(rows, image_root=root, variant="concat")
    ordered_ids = [row["id"] for row in rows]
    edited = {row["id"] for row in rows if row["kind"] != "untouched"}
    methods = {}
    for name, values in {"concat": model_scores, "color_rule": rule_scores(rows)}.items():
        order = rank_order(values, ordered_ids)
        queue = [ordered_ids[index] for index in order[:protocol["queue_budget"]]]
        methods[name] = {
            "queue": queue, "all_scores": {item: float(value) for item, value in zip(ordered_ids, values)},
            "synthetic": review_summary(set(queue), edited, set()),
        }
    protocol_sha = file_sha(root / "private" / "protocol.json")
    write_json(root / "private" / "scores.json", {"protocol_sha256": protocol_sha, "methods": methods})
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "synthetic.json", {
        "protocol_sha256": protocol_sha, "rows": len(rows), "reviewed_budget": protocol["queue_budget"],
        "synthetic_cases": len(edited), "human_ground_truth": "pending separate blind adjudication",
        "shared_review_slots": len(set(methods["concat"]["queue"]) & set(methods["color_rule"]["queue"])),
        "methods": {name: entry["synthetic"] for name, entry in methods.items()},
    })
    print(f"Scored the frozen {len(rows)} rows; machine-only results: {output / 'synthetic.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "score", "adjudicate"))
    parser.add_argument("--reference", type=Path, default=Path("../mobilr/data/catalog"))
    parser.add_argument("--bundle", type=Path, default=Path("../mobilr/models/catalog"))
    parser.add_argument("--root", type=Path, default=Path("data/pilot"))
    parser.add_argument("--output", type=Path, default=Path("results/pilot"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--reviewer", choices=("human", "model_assisted"), default="human")
    parser.add_argument("--annotator", help="Name or description of the blind-review source.")
    args = parser.parse_args()
    if args.action == "prepare":
        build(args.reference, args.bundle, args.root, args.workers)
    elif args.action == "score":
        score(args.root, args.bundle, args.output)
    else:
        if args.annotations is None:
            parser.error("--annotations is required for adjudicate")
        report_annotations(args.root, args.annotations, args.output, args.reviewer, args.annotator)


if __name__ == "__main__":
    main()
