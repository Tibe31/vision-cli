import cv2


def preprocess_image(image_bgr, height, width):
    """Resize and normalize a BGR image as the classifier expects."""
    resized = cv2.resize(image_bgr, (width, height))
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype("float32") / 255.0
