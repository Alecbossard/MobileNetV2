"""Prepare paired catalog counterfactuals from official ABO listing and image objects."""

import argparse
import csv
import gzip
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen


BUCKET = 'https://amazon-berkeley-objects.s3.amazonaws.com/'
LISTINGS = [f'listings/metadata/listings_{i:x}.json.gz' for i in range(16)]
IMAGE_INDEX = 'images/metadata/images.csv.gz'
SPLITS = ('train', 'validation', 'test')
PALETTE = {
    'black': 'black', 'blue': 'blue', 'navy': 'blue', 'cerulean': 'blue',
    'teal': 'teal', 'turquoise': 'teal', 'cyan': 'teal', 'aqua': 'teal',
    'brown': 'brown', 'chocolate': 'brown', 'camel': 'brown',
    'beige': 'beige', 'tan': 'beige', 'khaki': 'beige', 'cream': 'beige',
    'gray': 'gray', 'grey': 'gray', 'charcoal': 'gray',
    'green': 'green', 'olive': 'green', 'lime': 'green', 'mint': 'green',
    'ivory': 'ivory', 'orange': 'orange', 'peach': 'orange',
    'pink': 'pink', 'fuchsia': 'pink', 'magenta': 'pink',
    'purple': 'purple', 'lavender': 'purple', 'violet': 'purple',
    'red': 'red', 'burgundy': 'red', 'maroon': 'red', 'crimson': 'red',
    'white': 'white', 'yellow': 'yellow', 'mustard': 'yellow',
}
COLOR_WORD = re.compile(r'\b(?:' + '|'.join(sorted(PALETTE)) + r')\b')
COLOR_LEVEL = re.compile(r'\b(?:light|dark|bright|deep|soft|pale|medium)\s+(?=<color>)')
TOKEN = re.compile(r'[a-z0-9]+')


@dataclass(frozen=True)
class Listing:
    item_id: str
    title: str
    brand: str
    product_type: str
    color: str
    material: str
    image_id: str
    model: str
    template: str
    language: str

    @property
    def attributes(self):
        attributes = {'product_type': self.product_type, 'brand': self.brand, 'color': self.color}
        if self.material:
            attributes['material'] = self.material
        return attributes


class Families:
    def __init__(self):
        self.parents = {}
        self.owners = {}

    def find(self, item):
        self.parents.setdefault(item, item)
        current = item
        while self.parents[current] != current:
            current = self.parents[current]
        while item != current:
            parent = self.parents[item]
            self.parents[item] = current
            item = parent
        return current

    def join(self, first, second):
        left, right = sorted((self.find(first), self.find(second)))
        self.parents[right] = left

    def link(self, item, key):
        self.join(item, self.owners.setdefault(key, item))


def opaque(*parts):
    return hashlib.sha256('\0'.join(map(str, parts)).encode()).hexdigest()


def download(key, destination):
    if destination.is_file():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + '.tmp')
    for attempt in range(3):
        try:
            with urlopen(BUCKET + quote(key), timeout=30) as response:
                temporary.write_bytes(response.read())
            temporary.replace(destination)
            return destination
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def english(row, name):
    entries = [entry for entry in row.get(name, []) if entry.get('value')]
    candidates = [entry for entry in entries if entry.get('language_tag', '').startswith('en_')]
    if candidates:
        return min(candidates, key=lambda entry: (entry['language_tag'] != 'en_US', entry['language_tag']))
    return next((entry for entry in entries if not entry.get('language_tag')), {})


def read_listing(row):
    title_entry = english(row, 'item_name')
    title = title_entry.get('value', '').strip()
    brand = english(row, 'brand').get('value', '').strip().casefold()
    product_type = english(row, 'product_type').get('value', '').casefold().replace('_', ' ')
    material = english(row, 'material').get('value', '').strip().casefold()
    model = english(row, 'model_number').get('value', '').strip().casefold()
    color_entry = english(row, 'color')
    # Require recognizable color agreement in the original title and metadata. The
    # title stays unmodified, including its original spelling and variant details.
    title_colors = {PALETTE[word] for word in COLOR_WORD.findall(title.casefold())}
    raw_colors = {PALETTE[word] for word in COLOR_WORD.findall(color_entry.get('value', '').casefold())}
    standard = ' '.join(color_entry.get('standardized_values', []))
    standard_colors = {PALETTE[word] for word in COLOR_WORD.findall(standard.casefold())}
    metadata_colors = raw_colors or standard_colors
    color = next(iter(title_colors)) if len(title_colors) == 1 and title_colors == metadata_colors else ''
    template = COLOR_WORD.sub('<color>', title.casefold())
    template = ' '.join(TOKEN.findall(COLOR_LEVEL.sub('', template)))
    return Listing(row['item_id'], title, brand, product_type, color, material,
                   row.get('main_image_id', ''), model, template, title_entry.get('language_tag', ''))


def read_metadata(root, workers):
    keys = [*LISTINGS, IMAGE_INDEX]
    with ThreadPoolExecutor(workers) as pool:
        files = list(pool.map(lambda key: download(key, root / 'raw' / key.split('/')[-1]), keys))
    print('Reading all 16 ABO listing shards and the image index', flush=True)
    image_paths = {}
    with gzip.open(files[-1], 'rt', encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            if min(int(row['width']), int(row['height'])) >= 96:
                image_paths[row['image_id']] = row['path']

    families = Families()
    eligible = {}
    for path in files[:-1]:
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                item_id = row['item_id']
                for image_id in [row.get('main_image_id'), *row.get('other_image_id', [])]:
                    if image_id:
                        families.link(item_id, ('image', image_id))
                for identifier in ('spin_id', '3dmodel_id', 'parent_asin'):
                    if row.get(identifier):
                        families.link(item_id, (identifier, row[identifier]))
                listing = read_listing(row)
                if listing.title and listing.brand and listing.product_type:
                    prefix = (listing.brand, listing.product_type)
                    families.link(item_id, ('title', *prefix, listing.template))
                    if len(listing.model) >= 4 and any(character.isdigit() for character in listing.model):
                        families.link(item_id, ('model', *prefix, listing.model))
                if listing.color and listing.brand and listing.product_type and listing.image_id in image_paths:
                    cached = eligible.get(item_id)
                    if cached is None or (listing.language == 'en_US') > (cached.language == 'en_US'):
                        eligible[item_id] = listing

    source_hashes = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in zip(keys, files)}
    return eligible, families, image_paths, source_hashes


def candidate_pairs(listings, seed):
    groups = defaultdict(list)
    for listing in listings.values():
        groups[listing.brand, listing.product_type, listing.material, listing.template].append(listing)
    pairs_by_type = defaultdict(list)
    for group in groups.values():
        group.sort(key=lambda listing: opaque(seed, 'candidate', listing.item_id))
        while group:
            first = group.pop()
            match = next((index for index, other in enumerate(group)
                          if first.color != other.color and first.image_id != other.image_id), None)
            if match is not None:
                pairs_by_type[first.product_type].append((first, group.pop(match)))
    for pairs in pairs_by_type.values():
        pairs.sort(key=lambda pair: opaque(seed, 'pair', pair[0].item_id, pair[1].item_id))
    return pairs_by_type


def image_path(image_id, image_paths):
    return 'images/' + image_paths[image_id]


@dataclass(frozen=True)
class ImageSignature:
    file_sha256: str
    difference_hash: int
    histogram: object


def describe_image(path):
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert('RGB')
    grayscale = image.convert('L')
    horizontal = np.asarray(grayscale.resize((9, 8), Image.Resampling.LANCZOS))
    vertical = np.asarray(grayscale.resize((8, 9), Image.Resampling.LANCZOS))
    bits = np.concatenate(((horizontal[:, 1:] > horizontal[:, :-1]).ravel(),
                           (vertical[1:, :] > vertical[:-1, :]).ravel()))
    difference_hash = int.from_bytes(np.packbits(bits).tobytes(), 'big')
    pixels = np.asarray(image.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.int16)
    foreground = pixels[np.min(pixels, axis=2) < 225]
    if len(foreground) < 100:
        foreground = pixels.reshape(-1, 3)
    bins = foreground // 64
    index = bins[:, 0] * 16 + bins[:, 1] * 4 + bins[:, 2]
    histogram = np.bincount(index, minlength=64) / len(index)
    return ImageSignature(hashlib.sha256(path.read_bytes()).hexdigest(), difference_hash, histogram)


def color_distance(first, second):
    return float(abs(first.histogram - second.histogram).sum()) / 2


def acquire_images(root, grouped_pairs, image_paths, workers):
    ids = sorted({entry.image_id for pairs in grouped_pairs.values() for pair in pairs for entry in pair})
    relative_paths = sorted({image_path(image_id, image_paths) for image_id in ids})
    print(f'Downloading and checking {len(relative_paths)} candidate photos', flush=True)

    def fetch(relative):
        return describe_image(download(relative.replace('images/', 'images/small/', 1), root / relative))

    with ThreadPoolExecutor(workers) as pool:
        signatures = dict(zip(relative_paths, pool.map(fetch, relative_paths)))
    return {image_id: signatures[image_path(image_id, image_paths)] for image_id in ids}


def merge_duplicate_photos(grouped_pairs, signatures, families):
    owners = defaultdict(list)
    for pairs in grouped_pairs.values():
        for pair in pairs:
            for listing in pair:
                owners[listing.image_id].append(listing.item_id)
    representatives = []
    for image_id, signature in signatures.items():
        item = owners[image_id][0]
        families.link(item, ('file_sha256', signature.file_sha256))
        for other, other_signature in representatives:
            distance = (signature.difference_hash ^ other_signature.difference_hash).bit_count()
            if distance <= 6 and color_distance(signature, other_signature) <= 0.25:
                families.join(item, other)
        representatives.append((item, signature))


def select_pairs(grouped_pairs, signatures, families, limit, seed):
    admitted = {}
    for product_type, pairs in grouped_pairs.items():
        usable = [(first, second) for first, second in pairs
                  if color_distance(signatures[first.image_id], signatures[second.image_id]) >= 0.30]
        if usable:
            admitted[product_type] = usable

    # Prefer broad coverage, while limiting repeated anchors from any linked family.
    family_count = Counter()
    selected = []
    product_types = sorted(admitted, key=lambda kind: opaque(seed, 'type', kind))
    queues = [iter(admitted[kind]) for kind in product_types]
    while queues and len(selected) < limit:
        remaining = []
        for queue in queues:
            for pair in queue:
                family = families.find(pair[0].item_id)
                if family_count[family] < 6:
                    selected.append(pair)
                    family_count[family] += 1
                    remaining.append(queue)
                    break
            if len(selected) == limit:
                break
        queues = remaining
    return selected


def split_families(counts, seed):
    targets = dict(zip(SPLITS, (0.60, 0.20, 0.20)))
    assigned = Counter()
    result = {}
    families = sorted(counts, key=lambda key: (-counts[key], opaque(seed, 'split', key)))
    for family in families:
        split = min(SPLITS, key=lambda name: assigned[name] / targets[name])
        result[family] = split
        assigned[split] += counts[family]
    return result


def examples(pairs, families, image_paths, signatures, seed):
    counts = Counter(families.find(first.item_id) for first, _ in pairs)
    if len(counts) < 3:
        raise ValueError('Three independent product families are required to make the partitions')
    splits = split_families(counts, seed)
    rows = []
    for first, second in pairs:
        anchor_family = families.find(first.item_id)
        family = opaque(seed, 'family', anchor_family)[:24]
        split = splits[anchor_family]
        if families.find(second.item_id) != anchor_family:
            raise ValueError('The selected color pair must belong to one connected product family')
        for anchor, donor in [(first, second), (second, first)]:
            for kind in ('clean', 'photo_swap', 'attribute_edit'):
                image_id = donor.image_id if kind == 'photo_swap' else anchor.image_id
                attributes = anchor.attributes
                if kind == 'attribute_edit':
                    attributes['color'] = donor.color
                rows.append({
                    'id': opaque(seed, 'example', anchor.item_id, kind)[:24],
                    'family': family, 'split': split, 'label': int(kind != 'clean'), 'kind': kind,
                    'image': image_path(image_id, image_paths), 'title': anchor.title,
                    'attributes': attributes, 'source_item_id': anchor.item_id,
                    'donor_item_id': donor.item_id if kind != 'clean' else None,
                    'image_id': image_id, 'image_sha256': signatures[image_id].file_sha256,
                    'image_difference_hash': f'{signatures[image_id].difference_hash:032x}',
                })
    return sorted(rows, key=lambda row: row['id'])


def verify_splits(rows, root=None):
    """Reject overlap and ensure every synthetic donor is a same-family clean anchor."""
    if {row['split'] for row in rows} != set(SPLITS):
        raise ValueError('Expected nonempty train, validation and test partitions')
    owner = defaultdict(set)
    anchor_location = {}
    ids = set()
    for row in rows:
        if row['id'] in ids:
            raise ValueError(f"Duplicate example ID {row['id']}")
        ids.add(row['id'])
        for key in ('family', 'image', 'image_id', 'image_sha256', 'source_item_id'):
            owner[(key, row[key])].add(row['split'])
        if row['kind'] == 'clean':
            anchor_location[row['source_item_id']] = (row['split'], row['family'])
    overlapping = [key for key, splits in owner.items() if len(splits) > 1]
    if overlapping:
        raise ValueError(f'Partition overlap: {overlapping[:5]}')
    for row in rows:
        expected = (row['split'], row['family'])
        if anchor_location.get(row['source_item_id']) != expected:
            raise ValueError(f"Anchor crosses a partition or family for {row['id']}")
        if row['kind'] != 'clean' and anchor_location.get(row['donor_item_id']) != expected:
            raise ValueError(f"Donor crosses a partition or family for {row['id']}")
    if root is not None:
        photos = {}
        for row in rows:
            path = row['image']
            if path not in photos:
                photos[path] = (row['split'], describe_image(root / path))
            signature = photos[path][1]
            if (signature.file_sha256 != row['image_sha256']
                    or f'{signature.difference_hash:032x}' != row['image_difference_hash']):
                raise ValueError(f'Photo fingerprint differs from the manifest for {path}')
        for first, second in combinations(photos, 2):
            first_split, first_signature = photos[first]
            second_split, second_signature = photos[second]
            if first_split == second_split:
                continue
            distance = (first_signature.difference_hash ^ second_signature.difference_hash).bit_count()
            if first_signature.file_sha256 == second_signature.file_sha256 or (
                    distance <= 6 and color_distance(first_signature, second_signature) <= 0.25):
                raise ValueError(f'Equivalent photos cross partitions: {first} and {second}')


def audit_sample(root, rows, seed):
    from textwrap import wrap

    from PIL import Image, ImageDraw, ImageOps

    by_anchor = defaultdict(dict)
    for row in rows:
        if row['split'] == 'validation':
            by_anchor[row['source_item_id']][row['kind']] = row
    anchors = sorted(by_anchor, key=lambda item: opaque(seed, 'audit', item))
    sample = []
    families = set()
    for anchor in anchors:
        variants = by_anchor[anchor]
        family = variants['clean']['family']
        if family not in families:
            sample.append(variants)
            families.add(family)
        if len(sample) == 6:
            break

    width, height = 315, 245
    sheet = Image.new('RGB', (width * 3, height * len(sample)), '#eeeeee')
    draw = ImageDraw.Draw(sheet)
    for index, variants in enumerate(sample):
        for column, kind in enumerate(('clean', 'photo_swap', 'attribute_edit')):
            row = variants[kind]
            x, y = width * column, height * index
            with Image.open(root / row['image']) as source:
                image = ImageOps.contain(source.convert('RGB'), (width - 20, 145))
            sheet.paste(image, (x + (width - image.width) // 2, y + 5))
            title = '\n'.join(wrap(row['title'].encode('ascii', 'replace').decode(), 52)[:3])
            draw.text((x + 8, y + 154), f"{kind}  {row['source_item_id']}  {row['attributes']['color']}", fill='black')
            draw.multiline_text((x + 8, y + 170), title, fill='black')
    sheet.save(root / 'audit.png')
    write_json(root / 'audit.json', [
        {**variants, 'donor_clean': by_anchor[variants['photo_swap']['donor_item_id']]['clean']}
        for variants in sample
    ])


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def prepare(root, pair_limit, seed, workers):
    eligible, families, image_paths, source_hashes = read_metadata(root, workers)
    candidates = candidate_pairs(eligible, seed)
    totals = Counter({kind: len(pairs) for kind, pairs in candidates.items()})
    print(f'{len(eligible)} eligible listings, {totals.total()} candidate pairs across {len(totals)} types', flush=True)

    # Bound network use. Keep the largest type pools and consider the same seeded number of pairs per type.
    candidates = {kind: candidates[kind][:max(40, pair_limit // 2)]
                  for kind, count in sorted(totals.items(), key=lambda entry: (-entry[1], entry[0]))[:12]
                  if count >= 3}
    signatures = acquire_images(root, candidates, image_paths, workers)
    merge_duplicate_photos(candidates, signatures, families)
    pairs = select_pairs(candidates, signatures, families, pair_limit, seed)
    rows = examples(pairs, families, image_paths, signatures, seed)
    verify_splits(rows)
    audit_sample(root, rows, seed)

    manifest = root / 'manifest.jsonl'
    payload = ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in rows)
    manifest_hash = hashlib.sha256(payload.encode()).hexdigest()
    split_stats = {}
    for split in SPLITS:
        selected = [row for row in rows if row['split'] == split]
        split_stats[split] = {'examples': len(selected), 'families': len({row['family'] for row in selected}),
                              'kinds': dict(Counter(row['kind'] for row in selected))}
    write_json(root / 'preparation.json', {
        'dataset': 'Amazon Berkeley Objects', 's3_http_base': BUCKET, 'seed': seed,
        'source_metadata_sha256': source_hashes, 'manifest_sha256': manifest_hash,
        'pair_limit': pair_limit, 'eligible_listings': len(eligible), 'pairs': len(pairs),
        'photo_candidates': len(signatures), 'examples': len(rows), 'splits': split_stats,
        'pair_counts_by_product_type': dict(Counter(pair[0].product_type for pair in pairs)),
        'criteria': [
            'English title and known brand/type; one recognized title color agreeing with metadata; indexed main image at least 96px on both sides.',
            'Pairs match brand, type, material and normalized color-masked title, and differ in color and image ID.',
            'Inspect up to 12 most represented types with 3+ candidate pairs, up to max(40, pair_limit // 2) seeded candidates per type.',
            'Selected pair images differ by at least 0.30 total variation of coarse foreground RGB histograms.',
            'Group shared ABO main/alternate image IDs, spin/3D/parent IDs, same-brand/type normalized color-masked titles and identical numeric model identifiers.',
            'Additionally join selected-candidate main images with equal file SHA256 or 128-bit difference hashes within 6 bits and RGB histogram distance at most 0.25.',
            'Select pairs round-robin by seeded product-type order, capped at six pairs per group, then partition whole groups with 60/20/20 targets.',
            'After partitioning create clean, reciprocal photo-swap and reciprocal color-attribute-edit examples from each pair.',
        ],
    })
    temporary = manifest.with_suffix('.jsonl.tmp')
    temporary.write_bytes(payload.encode())
    temporary.replace(manifest)
    print(f'Wrote {len(rows)} examples from {len(pairs)} color-variant pairs. {split_stats}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/catalog'))
    parser.add_argument('--pairs', type=int, default=360, help='maximum selected color-variant pairs')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    if args.pairs < 3 or args.workers < 1:
        parser.error('--pairs must be at least 3 and --workers must be positive')
    prepare(args.root, args.pairs, args.seed, args.workers)


if __name__ == '__main__':
    main()
