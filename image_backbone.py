"""Shared MobileNetV2 configuration for CIFAR-100 and catalog images."""

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

IMG_SIZE = (128, 128)


def build_image_backbone(weights="imagenet"):
    return MobileNetV2(weights=weights, include_top=False, input_shape=IMG_SIZE + (3,))
