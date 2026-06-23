"""Image classification model definition using MobileNet as backbone."""

import tensorflow as tf
from tensorflow.keras.applications import MobileNet
from tensorflow.keras.layers import Dense, Dropout, GaussianNoise, GlobalAveragePooling2D
from tensorflow.keras.models import Sequential


class ImageClassificationModel:
    """Builds a MobileNet-based image classification model.

    The architecture consists of a frozen/trainable MobileNet backbone followed
    by a global average pooling, gaussian noise regularisation, dropout, and a
    task-appropriate dense head (sigmoid for binary, softmax for multi-class).
    """

    def __init__(self, cfg: dict) -> None:
        """Initialise the model from a configuration dictionary.

        Args:
            cfg: Configuration dict. Expected keys under ``cfg['model']``:
                ``input_shape``, ``dropout``, ``gaussian_noise``, ``num_classes``.
        """
        self.input_shape: tuple = cfg['model']['input_shape']
        self.drop_rate: float = cfg['model']['dropout']
        self.gaussian_noise: float = cfg['model']['gaussian_noise']
        self.num_classes: int = cfg['model']['num_classes']

    def build_model(self) -> Sequential:
        """Build and return the Keras Sequential model.

        Returns:
            A compiled-ready ``Sequential`` model.
        """
        base_conv = MobileNet(
            weights='imagenet',
            include_top=False,
            input_shape=self.input_shape,
        )
        model = Sequential([
            base_conv,
            GlobalAveragePooling2D(),
            GaussianNoise(self.gaussian_noise),
            Dropout(self.drop_rate),
        ])

        if self.num_classes == 2:
            model.add(Dense(1, activation='sigmoid'))
        else:
            model.add(Dense(self.num_classes, activation='softmax'))

        return model
