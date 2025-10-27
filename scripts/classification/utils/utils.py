import matplotlib.pyplot as plt
import numpy as np
from sklearn.utils import class_weight

#show all the images in the training batch
def show_augmentations(batch_size, generator):
    import matplotlib.pyplot as plt
    import numpy as np

    # Take one batch of images
    x_batch, y_batch = next(generator)

    # Number of images to display
    n_images = min(batch_size, len(x_batch))

    # Grid size
    cols = int(np.sqrt(n_images))
    rows = int(np.ceil(n_images / cols))

    plt.figure(figsize=(cols * 3, rows * 3))

    for i in range(n_images):
        img = x_batch[i]

        # Convert float images [0,1] to uint8 [0,255]
        if img.max() <= 1.0:
            img = (img * 255).astype(np.uint8)

        plt.subplot(rows, cols, i + 1)
        plt.imshow(img)

        # Handle both categorical (one-hot) and binary/int labels
        if len(y_batch.shape) > 1 and y_batch.shape[1] > 1:
            label = np.argmax(y_batch[i])
        else:
            label = int(y_batch[i])

        plt.title(f"Classe: {label}")
        plt.axis("off")

    plt.tight_layout()
    plt.show()
    
    
def calculate_auto_class_weights(train_generator):
    if train_generator:
        class_labels = train_generator.classes
        unique_classes = np.unique(class_labels)
        computed_class_weights = class_weight.compute_class_weight(
            'balanced',
            classes=unique_classes,
            y=class_labels
        )
        class_weight_dict = dict(zip(unique_classes, computed_class_weights))
        print(f"[INFO] Class weights calcolati automaticamente: {class_weight_dict}")
        return class_weight_dict
    else:
        print("[INFO] Impossibile calcolare i class weights: train_generator non disponibile.")
        return None