"""Image and metadata transforms, Keras fusion, and catalog inference."""

import hashlib
import io
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

import joblib
import keras
import numpy as np
from keras import layers, ops
from PIL import Image, ImageOps
from sklearn.decomposition import PCA
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from catalog import ATTRIBUTE_KEYS
from image_backbone import IMG_SIZE, build_image_backbone, preprocess_input

MODALITIES = ("image", "title", "attributes")
ENCODER_FILE = "encoder.weights.h5"
TRANSFORM_FILE = "transforms.joblib"
CACHE_VERSION = "mobilenetv2-imagenet128-rgb-hsv16-v1"
EMBEDDING_SIZE = 1280
COLOR_SIZE = 16
RAW_IMAGE_SIZE = EMBEDDING_SIZE + COLOR_SIZE


def sha256_file(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _read_image(source, image_root):
    if isinstance(source, bytes):
        return source
    return (Path(image_root) / source if image_root is not None else Path(source)).read_bytes()


def _image_pixels(raw):
    with Image.open(io.BytesIO(raw)) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
        image = image.resize(IMG_SIZE, Image.Resampling.BILINEAR)
    hsv = np.asarray(image.convert("HSV"), dtype=np.int16)
    hue, saturation, value = hsv.transpose(2, 0, 1)
    bins = np.where((saturation >= 46) & (value >= 32), hue * 12 // 256, 12 + value // 64)
    color = np.bincount(bins.ravel(), minlength=COLOR_SIZE) / bins.size
    return np.asarray(image, dtype=np.float32), color.astype(np.float32)


class ImageEncoder:
    """Encode each distinct image once and optionally cache raw vectors by bytes."""

    def __init__(self, weights_path=None, cache_dir=None, batch_size=24):
        self.weights_path = weights_path
        self.cache = Path(cache_dir) / CACHE_VERSION if cache_dir is not None else None
        self.batch_size = batch_size
        self._encoder = None
        self._lock = Lock()
        if self.cache is not None:
            self.cache.mkdir(parents=True, exist_ok=True)

    def _get_encoder(self):
        with self._lock:
            if self._encoder is None:
                backbone = build_image_backbone("imagenet" if self.weights_path is None else None)
                if self.weights_path is not None:
                    backbone.load_weights(self.weights_path)
                backbone.trainable = False
                embedding = layers.GlobalAveragePooling2D()(backbone.output)
                self._encoder = keras.Model(backbone.input, embedding)
                self._backbone = backbone
            return self._encoder

    def save_weights(self, path):
        self._get_encoder()
        self._backbone.save_weights(path)

    def _cached(self, path):
        try:
            value = np.load(path, allow_pickle=False)
        except (OSError, ValueError):
            return None
        if value.shape == (RAW_IMAGE_SIZE,) and value.dtype == np.float32 and np.isfinite(value).all():
            return value
        return None

    def _write_cache(self, path, value):
        with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            temporary_path = Path(temporary.name)
            np.save(temporary, value, allow_pickle=False)
        try:
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)

    def encode(self, sources, image_root=None):
        vectors = np.zeros((len(sources), RAW_IMAGE_SIZE), dtype=np.float32)
        entries = {}
        source_digests = {}
        pending = {}
        for index, source in enumerate(sources):
            if not source:
                continue
            if not isinstance(source, bytes) and source in source_digests:
                entries[source_digests[source]].append(index)
                continue
            raw = _read_image(source, image_root)
            digest = hashlib.sha256(raw).hexdigest()
            if not isinstance(source, bytes):
                source_digests[source] = digest
            if digest in entries:
                entries[digest].append(index)
                continue
            entries[digest] = [index]
            path = self.cache / f"{digest}.npy" if self.cache is not None else None
            cached = self._cached(path) if path is not None else None
            if cached is None:
                pending[digest] = (path, raw)
            else:
                vectors[index] = cached

        uncached = list(pending)
        for start in range(0, len(uncached), self.batch_size):
            batch = uncached[start:start + self.batch_size]
            pixels, colors = zip(*(_image_pixels(pending[digest][1]) for digest in batch))
            embeddings = self._get_encoder()(preprocess_input(np.stack(pixels)), training=False).numpy()
            encoded = np.concatenate((embeddings, np.stack(colors)), axis=1)
            for digest, vector in zip(batch, encoded):
                vectors[entries[digest][0]] = vector
                path = pending[digest][0]
                if path is not None:
                    self._write_cache(path, vector)
        for indexes in entries.values():
            vectors[indexes[1:]] = vectors[indexes[0]]
        return vectors


def _attributes(value):
    return {key: " ".join(text.casefold().split())
            for key, text in (value or {}).items() if key in ATTRIBUTE_KEYS and text.strip()}


def _values(rows):
    return {
        "image": [row.get("image") for row in rows],
        "title": [(row.get("title") or "").strip() for row in rows],
        "attributes": [_attributes(row.get("attributes")) for row in rows],
    }


class CatalogTransforms:
    """Train-only PCA and standardization, TF-IDF, and categorical features."""

    def fit(self, rows, encoder, image_root):
        values = _values(rows)
        sources = list(dict.fromkeys(source for source in values["image"] if source))
        raw_images = encoder.encode(sources, image_root)
        if len(raw_images) < 2:
            raise ValueError("Training requires at least two catalog images.")
        self.image_pca = PCA(n_components=min(64, len(raw_images) - 1),
                             svd_solver="randomized", random_state=0)
        self.image_pca.fit(np.log1p(raw_images[:, :EMBEDDING_SIZE]))
        self.image_scale = StandardScaler().fit(self._reduce_images(raw_images))
        titles = sorted(set(title for title in values["title"] if title))
        self.title = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=2048,
                                    sublinear_tf=True, dtype=np.float32).fit(titles)
        self.attributes = DictVectorizer(dtype=np.float32).fit(values["attributes"])
        return self

    def _reduce_images(self, raw):
        pooled = self.image_pca.transform(np.log1p(raw[:, :EMBEDDING_SIZE]))
        return np.concatenate((pooled, raw[:, EMBEDDING_SIZE:]), axis=1)

    def transform(self, rows, encoder, image_root=None, modalities=MODALITIES):
        values = _values(rows)
        present = np.asarray([[bool(value) for value in values[name]] for name in MODALITIES],
                             dtype=np.float32).T
        features = {"presence": present}
        if "image" in modalities:
            raw = encoder.encode(values["image"], image_root)
            reduced = self.image_scale.transform(self._reduce_images(raw))
            features["image"] = np.clip(reduced, -8, 8).astype(np.float32) * present[:, :1]
        if "title" in modalities:
            features["title"] = self.title.transform(values["title"]).toarray()
        if "attributes" in modalities:
            features["attributes"] = self.attributes.transform(values["attributes"]).toarray()
        return features


@keras.saving.register_keras_serializable(package="catalog")
class AvailabilityGatedFusion(layers.Layer):
    """Learn softmax weights over present sources while preserving their identities."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def build(self, input_shape):
        projection_shapes, mask_shape = input_shape
        self.reliability = layers.Dense(len(projection_shapes), name="reliability_logits")
        self.reliability.build((None, sum(shape[-1] for shape in projection_shapes) + mask_shape[-1]))
        super().build(input_shape)

    def call(self, inputs):
        projections, mask = inputs
        present = [projection * mask[:, i:i + 1] for i, projection in enumerate(projections)]
        logits = self.reliability(ops.concatenate([*present, mask], axis=-1))
        logits = ops.where(ops.cast(mask, "bool"), logits, ops.cast(-1e9, logits.dtype))
        weights = ops.softmax(logits, axis=-1) * mask
        return ops.concatenate([projection * weights[:, i:i + 1]
                                for i, projection in enumerate(present)], axis=-1)


def build_head(features, modalities, gated):
    inputs = {name: keras.Input((features[name].shape[1],), name=name) for name in modalities}
    inputs["presence"] = keras.Input((len(MODALITIES),), name="presence")
    mask = ops.take(inputs["presence"], [MODALITIES.index(name) for name in modalities], axis=1)
    projections = []
    for name in modalities:
        projection = layers.Dense(40, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-4),
                                  name=f"{name}_projection")(inputs[name])
        projections.append(projection)
    if gated:
        fused = AvailabilityGatedFusion(name="availability_gate")((projections, mask))
    else:
        fused = ops.concatenate([projection * mask[:, i:i + 1]
                                  for i, projection in enumerate(projections)], axis=-1)
    x = ops.concatenate([fused, mask], axis=-1)
    x = layers.Dropout(0.15)(x)
    x = layers.Dense(64, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.15)(x)
    output = layers.Dense(1, activation="sigmoid", name="inconsistency")(x)
    return keras.Model(inputs, output)


def model_inputs(features, modalities, omit=()):
    """Apply missingness to both the explicit mask and the tensors passed to a head."""
    presence = features["presence"].copy()
    for name in omit:
        presence[:, MODALITIES.index(name)] = 0
    inputs = {"presence": presence}
    for name in modalities:
        index = MODALITIES.index(name)
        inputs[name] = features[name] * presence[:, index:index + 1]
    return inputs


class CatalogScorer:
    """Load a frozen model bundle and share preprocessing between batch and API scoring."""

    def __init__(self, artifact_dir, cache_dir=None):
        self.directory = Path(artifact_dir)
        self.protocol = json.loads((self.directory / "selection.json").read_text(encoding="utf-8"))
        self.selected = self.protocol["selected"]
        self.transforms = joblib.load(self.directory / TRANSFORM_FILE)
        self.encoder = ImageEncoder(self.directory / ENCODER_FILE, cache_dir=cache_dir)
        self._heads = {}
        self._lock = Lock()

    def features(self, rows, image_root=None, modalities=MODALITIES):
        return self.transforms.transform(rows, self.encoder, image_root, modalities)

    def predict(self, features, variant=None, omit=()):
        variant = variant or self.selected
        modalities = self.protocol["variants"][variant]
        with self._lock:
            if variant not in self._heads:
                self._heads[variant] = keras.models.load_model(self.directory / f"{variant}.keras", compile=False)
            head = self._heads[variant]
        return head(model_inputs(features, modalities, omit), training=False).numpy().ravel()

    def score(self, rows, image_root=None, variant=None, omit=()):
        variant = variant or self.selected
        modalities = self.protocol["variants"][variant]
        active = tuple(name for name in modalities if name not in omit)
        features = self.features(rows, image_root, active)
        for name in set(modalities) - set(active):
            width = self.protocol["feature_widths"][name]
            features[name] = np.zeros((len(rows), width), dtype=np.float32)
        return self.predict(features, variant, omit)
