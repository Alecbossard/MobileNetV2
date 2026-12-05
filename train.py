"""Train the MobileNetV2 transfer-learning classifier on CIFAR-100."""

import argparse
import os
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers, mixed_precision, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from data_loader import load_cifar100_arrays
from image_backbone import IMG_SIZE, build_image_backbone, preprocess_input

DATA_DIR = "./data"
NUM_CLASSES = 100
FINE_TUNE_AT = 120
LR = 1e-3


def _resize_cast(image, label):
    image = tf.image.resize(image, IMG_SIZE, method="bilinear")
    return tf.cast(image, tf.float32), tf.cast(label, tf.int32)


def make_ds(images, labels, batch_size, training=False, smoke=False):
    dataset = tf.data.Dataset.from_tensor_slices((images, labels))
    if training:
        dataset = dataset.shuffle(min(20_000, len(images)), reshuffle_each_iteration=True)
    if smoke:
        options = tf.data.Options()
        options.threading.private_threadpool_size = 1
        dataset = dataset.with_options(options)
    parallelism = 1 if smoke else tf.data.AUTOTUNE
    return dataset.map(_resize_cast, num_parallel_calls=parallelism).batch(
        batch_size, drop_remainder=training
    ).prefetch(parallelism)


def make_sparse_cce_with_smoothing(num_classes=NUM_CLASSES, eps=0.1):
    cce = tf.keras.losses.CategoricalCrossentropy(label_smoothing=eps)

    def loss(y_true, y_pred):
        classes = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        return cce(tf.one_hot(classes, num_classes), y_pred)

    return loss


def build_model():
    augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomTranslation(0.1, 0.1),
        layers.RandomZoom(0.1),
    ], name="data_augmentation")
    backbone = build_image_backbone()
    backbone.trainable = False
    inputs = layers.Input(shape=IMG_SIZE + (3,))
    x = augmentation(inputs)
    x = layers.Lambda(preprocess_input, name="mobilenet_preproc")(x)
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", dtype="float32")(x)
    return models.Model(inputs, outputs, name="MobileNetV2_CIFAR100"), backbone


def load_splits(smoke):
    if smoke:
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar100.load_data(label_mode="fine")
        return (x_train[5000:5004], y_train[5000:5004]), (x_train[:4], y_train[:4]), (x_test[:4], y_test[:4])
    x_train, y_train, x_test, y_test = load_cifar100_arrays(DATA_DIR)
    return (x_train[5000:], y_train[5000:]), (x_train[:5000], y_train[:5000]), (x_test[:1000], y_test[:1000])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run both stages and evaluation with one batch per split.")
    args = parser.parse_args()
    if args.smoke:
        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    policy = "mixed_float16" if gpus else "float32"
    mixed_precision.set_global_policy(policy)
    print(f"GPUs detected: {len(gpus)}; precision: {policy}", flush=True)

    epochs_head, epochs_fine_tune = (1, 1) if args.smoke else (15, 10)
    batch_size = 4 if args.smoke else int(os.environ.get("BATCH", 64))
    if batch_size < 1:
        parser.error("BATCH must be positive")
    output = Path("models/cifar-smoke" if args.smoke else "models")
    output.mkdir(parents=True, exist_ok=True)
    print("Loading CIFAR-100 data...", flush=True)
    train, validation, test = load_splits(args.smoke)
    train_ds = make_ds(*train, batch_size, training=True, smoke=args.smoke)
    val_ds = make_ds(*validation, batch_size, smoke=args.smoke)
    test_ds = make_ds(*test, batch_size, smoke=args.smoke)
    steps = len(train[0]) // batch_size
    if not steps:
        parser.error("BATCH exceeds the training set")

    model, backbone = build_model()
    model.summary(expand_nested=False)
    checkpoint = ModelCheckpoint(output / "mobilenetv2_cifar100_best.h5",
                                 monitor="val_accuracy", save_best_only=True, verbose=1)
    stages = (("Train head", epochs_head, LR, 0.10, 0.1),
              ("Fine-tune backbone", epochs_fine_tune, LR / 10, 0.05, 0.2))
    for stage, epochs, rate, smoothing, alpha in stages:
        if stage == "Fine-tune backbone":
            backbone.trainable = True
            for layer in backbone.layers[:FINE_TUNE_AT]:
                layer.trainable = False
        schedule = tf.keras.optimizers.schedules.CosineDecay(rate, steps * epochs, alpha=alpha)
        model.compile(optimizer=tf.keras.optimizers.Adam(schedule),
                      loss=make_sparse_cce_with_smoothing(eps=smoothing), metrics=["accuracy"])
        early_stop = EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True)
        print(f"\n=== {stage} ({epochs} epochs) ===", flush=True)
        model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=[early_stop, checkpoint])

    loss, accuracy = model.evaluate(test_ds, verbose=2)
    if not tf.math.is_finite(loss):
        raise ValueError("CIFAR-100 evaluation produced a non-finite loss")
    print(f"CIFAR-100 test rows: {len(test[0])}; loss: {loss:.4f}; accuracy: {accuracy:.4f}", flush=True)
    model.save(output / "mobilenetv2_cifar100_final.h5")


if __name__ == "__main__":
    main()
