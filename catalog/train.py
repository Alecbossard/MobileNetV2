"""Fit and select the catalog heads without scoring or optimizing on test."""

import argparse
import json
import time
from pathlib import Path

import joblib
import keras
import numpy as np
import sklearn
import tensorflow as tf
from sklearn.metrics import average_precision_score

from catalog.metrics import recall_at_budget
from catalog.model import (CACHE_VERSION, ENCODER_FILE, MODALITIES, TRANSFORM_FILE,
                           CatalogTransforms, ImageEncoder, build_head, model_inputs, sha256_file)

VARIANTS = {
    "image": ("image",),
    "title": ("title",),
    "attributes": ("attributes",),
    "concat": MODALITIES,
    "gated": MODALITIES,
    **{f"gated_no_{name}": tuple(modality for modality in MODALITIES if modality != name)
       for name in MODALITIES},
}
MISSING_RATE = 0.30
REVIEW_FRACTION = 0.05


def _masked_copies(features, labels, seed):
    rng = np.random.default_rng(seed)
    count = int(MISSING_RATE * len(labels))
    indexes = rng.choice(len(labels), size=count, replace=False)
    omissions = rng.integers(len(MODALITIES), size=count)
    augmented = {name: np.concatenate([values, values[indexes]]) for name, values in features.items()}
    augmented["presence"][len(labels) + np.arange(count), omissions] = 0
    return augmented, np.concatenate([labels, labels[indexes]])


def _dataset(inputs, labels, batch_size, seed=None):
    dataset = tf.data.Dataset.from_tensor_slices((inputs, labels[:, None]))
    if seed is not None:
        dataset = dataset.shuffle(len(labels), seed=seed, reshuffle_each_iteration=True)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    return dataset.batch(batch_size).with_options(options).prefetch(1)


def train(root, output, seed, epochs, batch_size):
    root = Path(root)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frozen_path = output / "selection.json"
    if frozen_path.exists():
        raise FileExistsError(f"A frozen run exists at {frozen_path}. Choose a new --output directory.")
    manifest = root / "manifest.jsonl"
    manifest_hash = sha256_file(manifest)
    with manifest.open(encoding="utf-8") as source:
        initial = [json.loads(line) for line in source if line.strip()]
    train_rows = [row for row in initial if row["split"] == "train"]
    validation_rows = [row for row in initial if row["split"] == "validation"]
    del initial
    train_labels = np.asarray([row["label"] for row in train_rows], dtype=np.float32)
    validation_labels = np.asarray([row["label"] for row in validation_rows], dtype=np.float32)
    if set(train_labels) != {0, 1} or set(validation_labels) != {0, 1}:
        raise ValueError("Training and validation both require positive and negative examples.")
    ids = [row["id"] for row in validation_rows]

    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    keras.utils.set_random_seed(seed)
    started = time.perf_counter()
    print(f"Fitting transforms on {len(train_rows)} train rows and caching train/validation images.", flush=True)
    encoder = ImageEncoder(cache_dir=root / "cache")
    transforms = CatalogTransforms().fit(train_rows, encoder, root)
    train_features = transforms.transform(train_rows, encoder, root)
    valid_features = transforms.transform(validation_rows, encoder, root)
    encoder.save_weights(output / ENCODER_FILE)
    joblib.dump(transforms, output / TRANSFORM_FILE)
    training_features, training_labels = _masked_copies(train_features, train_labels, seed)
    feature_seconds = time.perf_counter() - started

    validation = {}
    for name, modalities in VARIANTS.items():
        model_started = time.perf_counter()
        keras.utils.set_random_seed(seed)
        model = build_head(train_features, modalities, gated=name.startswith("gated"))
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="binary_crossentropy")
        training_inputs = model_inputs(training_features, modalities)
        validation_inputs = model_inputs(valid_features, modalities)
        history = model.fit(
            _dataset(training_inputs, training_labels, batch_size, seed),
            validation_data=_dataset(validation_inputs, validation_labels, batch_size),
            epochs=epochs, verbose=0,
            callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)],
        )
        scores = model(validation_inputs, training=False).numpy().ravel()
        recall = recall_at_budget(validation_labels, scores, ids, REVIEW_FRACTION)
        ap = float(average_precision_score(validation_labels, scores))
        model.save(output / f"{name}.keras")
        validation[name] = {
            "recall_at_5pct": recall,
            "average_precision": ap,
            "best_epoch": int(np.argmin(history.history["val_loss"])) + 1,
            "epochs_run": len(history.history["val_loss"]),
            "seconds": round(time.perf_counter() - model_started, 3),
        }
        print(f"{name:21} validation recall={recall:.4f} AP={ap:.4f} "
              f"({validation[name]['seconds']:.1f} s)", flush=True)

    selected = max(VARIANTS, key=lambda name: (validation[name]["recall_at_5pct"],
                                               validation[name]["average_precision"], -len(VARIANTS[name])))
    files = [ENCODER_FILE, TRANSFORM_FILE, *(f"{name}.keras" for name in VARIANTS)]
    frozen = {
        "version": 1,
        "manifest_sha256": manifest_hash,
        "artifact_sha256": {name: sha256_file(output / name) for name in files},
        "selected": selected,
        "variants": VARIANTS,
        "validation": validation,
        "feature_widths": {name: train_features[name].shape[1] for name in MODALITIES},
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "training": {
            "seed": seed, "max_epochs": epochs, "batch_size": batch_size,
            "checkpoint": "minimum validation loss, patience 5",
            "mask_copy_fraction": MISSING_RATE,
            "optimizer": "Adam (1e-3)",
            "projection_width": 40, "classifier_width": 64, "dropout": 0.15, "l2": 1e-4,
            "image_cache": CACHE_VERSION,
            "feature_seconds": round(feature_seconds, 3),
            "versions": {"tensorflow": tf.__version__, "keras": keras.__version__, "scikit_learn": sklearn.__version__},
        },
        "evaluation": {
            "review_fraction": REVIEW_FRACTION,
            "ranking": "descending score then ascending opaque listing example ID",
            "selection": "maximum validation recall at budget, then average precision, fewer modalities, declaration order",
        },
    }
    if sha256_file(manifest) != manifest_hash:
        raise RuntimeError("The manifest changed during training. Run again with a stable manifest.")
    temporary = output / "selection.tmp"
    temporary.write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    temporary.replace(frozen_path)
    print(f"Frozen validation choice: {selected} ({frozen_path})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/catalog"))
    parser.add_argument("--output", type=Path, default=Path("models/catalog"))
    parser.add_argument("--seed", type=int, default=371831)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=48)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    train(args.root, args.output, args.seed, args.epochs, args.batch_size)


if __name__ == "__main__":
    main()
