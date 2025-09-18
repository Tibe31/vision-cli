import os
import sys
import cv2
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.metrics import Metric
from sklearn.metrics import f1_score, confusion_matrix
from utils.config_loader import Config
from config_paths import PATHS
from shared_utils import select_model_interactively

# ---------------------------
# Custom F1Score metric
# ---------------------------
class F1Score(tf.keras.metrics.Metric):
    def __init__(self, name='val_f1_score', threshold=0.5, **kwargs):
        super(F1Score, self).__init__(name=name, **kwargs)
        self.threshold = threshold
        self.tp = self.add_weight(name='tp', initializer='zeros')
        self.fp = self.add_weight(name='fp', initializer='zeros')
        self.fn = self.add_weight(name='fn', initializer='zeros')

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_pred = tf.cast(y_pred > self.threshold, tf.float32)
        y_true = tf.cast(y_true, tf.float32)
        self.tp.assign_add(tf.reduce_sum(y_true * y_pred))
        self.fp.assign_add(tf.reduce_sum((1 - y_true) * y_pred))
        self.fn.assign_add(tf.reduce_sum(y_true * (1 - y_pred)))

    def result(self):
        precision = self.tp / (self.tp + self.fp + 1e-7)
        recall = self.tp / (self.tp + self.fn + 1e-7)
        return 2 * ((precision * recall) / (precision + recall + 1e-7))

    def reset_state(self):
        self.tp.assign(0)
        self.fp.assign(0)
        self.fn.assign(0)

    def get_config(self):
        config = super(F1Score, self).get_config()
        config.update({"threshold": self.threshold})
        return config


# ---------------------------
# Threshold optimization
# ---------------------------
def find_best_threshold(labels, scores):
    thresholds = np.linspace(0, 1, num=100)
    best_f1 = 0
    best_threshold = 0
    for threshold in thresholds:
        predicted = (np.array(scores) >= threshold).astype(int)
        f1 = f1_score(labels, predicted, average='macro')
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    return best_threshold, best_f1


# ---------------------------
# Main
# ---------------------------

parser = argparse.ArgumentParser(description="Interactive classification testing script.")
parser.add_argument("commessa", help="Project ID (e.g., 1870)")
parser.add_argument("modello", help="Model name (e.g., st1_seg)")
parser.add_argument('images_path', type=str, help='Path to the directory of test images.')
parser.add_argument('outputs_path', type=str, help='Path to the directory for output masks.')
parser.add_argument('model_dir', type=str, help='Path to the directory containing the trained model checkpoint.')
args = parser.parse_args()

# --- Path Construction ---
commessa = args.commessa
modello = args.modello
model_dir = args.model_dir
config_path = os.path.join(PATHS["data"], commessa, modello, "config.yaml")

print(f"[INFO] Project: {commessa} / {modello}")

# --- Load Config ---
try:
    config = Config(path=config_path)
    print(f"[INFO] Loaded configuration from: {config_path}")
    print()
except FileNotFoundError:
    print(f"[ERROR] Configuration file not found at: {config_path}")
    exit()

# --- Interactive Model Selection ---
model_path = select_model_interactively(model_dir)
if not model_path:
    sys.exit(0)
# --- End of Interactive Model Selection ---

# 🧠 Estrai input_shape dal nome file
filename = os.path.basename(model_path)
try:
    shape_part = filename.split('_')[:4]  # es: 8_512_512_3
    input_shape = tuple(map(int, shape_part[1:]))  # (512, 512, 3)
except Exception as e:
    print(f"[ERRORE] Impossibile estrarre input_shape da: {filename}, uso default (512, 512, 3)")
    input_shape = (512, 512, 3)

# Use settings from config file, with defaults if not present
DATA_PATH = args.images_path
threshold = config['test']['threshold']
mode = config['test']['mode']

if not DATA_PATH:
    print("[ERROR] 'test_path' not found in config file. Please define the test data directory.")
    exit()

# ✅ Carica modello con oggetti custom
print()
print(f"[INFO] Loading model: {model_path}...")
model = load_model(model_path, compile=False)
model.compile(
    optimizer="sgd",  # anche placeholder
    loss="binary_crossentropy",
    metrics=[F1Score(name="val_f1_score")])
print("[INFO] Modello caricato.")
print(model.summary())

count_images = 0
ground_truth_labels = []
predicted_probabilities = []

# Create the base output directory if it doesn't exist
os.makedirs(args.outputs_path, exist_ok=True)
print(f"[INFO] Saving results to: {args.outputs_path}")

if mode == "folder_split":
    # Creo le cartelle "0" e "1" dentro la cartella di output
    output_dirs = {
        0: os.path.join(args.outputs_path, "0"),
        1: os.path.join(args.outputs_path, "1")
    }
    for d in output_dirs.values():
        os.makedirs(d, exist_ok=True)

for directory in os.listdir(DATA_PATH):
    dir_path = os.path.join(DATA_PATH, directory)

    # In modalità standard creo sotto-cartella out/<classe>
    if mode == "standard":
        output_dir = os.path.join(args.outputs_path, directory)
        os.makedirs(output_dir, exist_ok=True)

    print(f"[INFO] Analizzo classe: {directory}")

    for img_name in os.listdir(dir_path):
        image_path = os.path.join(dir_path, img_name)

        # Verifica che sia un'immagine leggibile
        image_bgr = cv2.imread(image_path)
        if image_bgr is None:
            print(f"[WARN] File ignorato (non immagine valida): {image_path}")
            continue

        count_images += 1

        try:
            image_resized = cv2.resize(image_bgr, (input_shape[1], input_shape[0]))
        except Exception as e:
            print(f"[ERRORE] Impossibile ridimensionare immagine: {image_path} - {e}")
            continue
        image_normalized = image_resized.astype("float32") / 255.0
        image_input = np.expand_dims(image_normalized, axis=0)

        # Predizione
        prediction = model.predict(image_input)[0][0]
        predicted_probabilities.append(prediction)
        ground_truth_labels.append(int(directory))

        output_filename = f"{prediction:.4f}_{img_name}"

        if mode == "standard":
            output_path = os.path.join(output_dir, output_filename)
        else:  # folder_split
            label_folder = 1 if prediction >= threshold else 0
            output_path = os.path.join(output_dirs[label_folder], output_filename)

        cv2.imwrite(output_path, image_bgr)

# ---------------------------
# Valutazione finale
# ---------------------------
best_threshold, best_f1 = find_best_threshold(ground_truth_labels, predicted_probabilities)
print(f"\n[INFO] Totale immagini analizzate: {count_images}")
print(f"[INFO] Miglior soglia trovata: {best_threshold:.3f}")
print(f"[INFO] F1-score ottimale: {best_f1:.3f}")

# Calcolo e stampa della matrice di confusione in stile nerd
final_predictions = (np.array(predicted_probabilities) >= best_threshold).astype(int)
cm = confusion_matrix(ground_truth_labels, final_predictions)

tn, fp, fn, tp = cm.ravel()

# Calcolo delle percentuali
total_positives = tp + fn
total_negatives = tn + fp

tn_perc = (tn / total_negatives) * 100 if total_negatives > 0 else 0
fp_perc = (fp / total_negatives) * 100 if total_negatives > 0 else 0
fn_perc = (fn / total_positives) * 100 if total_positives > 0 else 0
tp_perc = (tp / total_positives) * 100 if total_positives > 0 else 0


print("\n\n[INFO] Matrice di Confusione:")
print("-" * 55)
print(f"| {'':^25} | {'Predicted':^25} |")
print("-" * 55)
print(f"| {'':^25} | {'Negative':^12} | {'Positive':^12} |")
print("-" * 55)
print(f"| {'Actual Negative':<25} | {tn:<5} ({tn_perc:.1f}%) | {fp:<5} ({fp_perc:.1f}%) |")
print("-" * 55)
print(f"| {'Actual Positive':<25} | {fn:<5} ({fn_perc:.1f}%) | {tp:<5} ({tp_perc:.1f}%) |")
print("-" * 55)

print("\nLegenda:")
print(f"TP (True Positives): {tp} - Correttamente classificati come Positivi")
print(f"TN (True Negatives): {tn} - Correttamente classificati come Negativi")
print(f"FP (False Positives): {fp} - Negativi erroneamente classificati come Positivi (Errore di Tipo I)")
print(f"FN (False Negatives): {fn} - Positivi erroneamente classificati come Negativi (Errore di Tipo II)")