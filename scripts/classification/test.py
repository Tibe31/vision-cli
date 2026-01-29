import os
import sys
import cv2
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.metrics import f1_score, confusion_matrix
from utils.config_loader import Config 
from config_paths import PATHS
from shared_utils import select_model_interactively
import shutil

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
    """Calcola la soglia ottimale per massimizzare l'F1-score in classificazione binaria."""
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
parser.add_argument('--threshold', type=float, default=None, help='Override classification threshold (0-1).')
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
    print(f"[INFO] Loaded configuration from: {config_path}\n")
except FileNotFoundError:
    print(f"[ERROR] Configuration file not found at: {config_path}")
    exit()

# --- Interactive Model Selection ---
model_path = select_model_interactively(model_dir)
if not model_path:
    sys.exit(0)

# --- Clear output directory ---
if os.path.exists(args.outputs_path):
    shutil.rmtree(args.outputs_path)
os.makedirs(args.outputs_path, exist_ok=True)
print(f"[INFO] Cleared output directory: {args.outputs_path}")

# Estrai input_shape dal nome file
filename = os.path.basename(model_path)
try:
    shape_part = filename.split('_')[:4]  
    input_shape = tuple(map(int, shape_part[1:]))  
except Exception:
    print(f"[ERRORE] Impossibile estrarre input_shape da: {filename}, uso default (512, 512, 3)")
    input_shape = (512, 512, 3)

DATA_PATH = args.images_path
threshold = args.threshold if args.threshold is not None else config['test']['threshold']
mode = config['test']['mode']

if not DATA_PATH:
    print("[ERROR] 'test_path' not found in config file. Please define the test data directory.")
    exit()

# --- Load model ---
print(f"\n[INFO] Loading model: {model_path}...")
custom_objects = {"F1Score": F1Score}
model = load_model(model_path, custom_objects=custom_objects, compile=False)
model.compile(optimizer="sgd", loss="binary_crossentropy", metrics=[F1Score(name="val_f1_score")])
print("[INFO] Modello caricato.")

# --- Determine number of classes ---
num_classes = model.output_shape[-1]
if num_classes == 1: 
    num_classes = 2
print(f"[INFO] Number of classes detected: {num_classes}")

count_images = 0
ground_truth_labels = []
predicted_labels = []
predicted_probabilities = []

# --- Setup output directories for each class ---
class_names = sorted(os.listdir(DATA_PATH))
output_dirs = {cls_name: os.path.join(args.outputs_path, str(cls_name)) for cls_name in class_names}
for d in output_dirs.values():
    os.makedirs(d, exist_ok=True)

# --- Image Processing Loop ---
for true_class_name in class_names:
    dir_path = os.path.join(DATA_PATH, true_class_name)
    if not os.path.isdir(dir_path):
        continue 

    print(f"[INFO] Analyzing class: {true_class_name}")

    for img_name in os.listdir(dir_path):
        image_path = os.path.join(dir_path, img_name)
        image_bgr = cv2.imread(image_path)
        if image_bgr is None:
            print(f"[WARN] Skipping invalid image: {image_path}")
            continue

        count_images += 1
        try:
            image_resized = cv2.resize(image_bgr, (input_shape[1], input_shape[0]))
        except Exception as e:
            print(f"[ERROR] Could not resize image: {image_path} - {e}")
            continue

        image_normalized = image_resized.astype("float32") / 255.0
        image_input = np.expand_dims(image_normalized, axis=0)

        # --- Prediction ---
        predictions = model.predict(image_input, verbose=0)[0]
        if count_images <= 3:
            print(f"[DEBUG] Raw prediction for {img_name}: {predictions}")

        # Inizializza filename_prefix
        filename_prefix = "" 
        
        if num_classes == 2:
            if predictions.shape[-1] == 1:       
                prediction_score = float(predictions[0])
            elif predictions.shape[-1] == 2:     
                prediction_score = float(predictions[1])
            else:
                raise ValueError(f"Unexpected binary output shape: {predictions.shape}")

            predicted_probabilities.append(prediction_score)
            predicted_class_idx = 1 if prediction_score >= threshold else 0
            confidence = prediction_score 
            predicted_class_name = str(predicted_class_idx)
            
            # CASO BINARIO: Prefisso = Score (es. "0.992345")
            filename_prefix = f"{confidence:.6f}"
            
        else:
            # --- Multi-Classe (N > 2) ---
            predicted_class_idx = np.argmax(predictions)
            confidence = predictions[predicted_class_idx]
            predicted_class_name = class_names[predicted_class_idx] 
            prediction_score = confidence 
            
            # CASO MULTI-CLASSE: Prefisso = Classe Predetta (es. "3")
            filename_prefix = predicted_class_name 
            
        ground_truth_labels.append(int(true_class_name)) 
        predicted_labels.append(int(predicted_class_name)) 

        # --- Save Image ---
        output_subdir = os.path.join(args.outputs_path, str(true_class_name))
        os.makedirs(output_subdir, exist_ok=True)

        # Rimuove eventuale prefisso numerico originale
        base_name = "_".join(img_name.split("_")[1:]) if "_" in img_name else img_name
        
        # Usa il prefisso condizionale definito sopra
        output_filename = f"{filename_prefix}_{base_name}" 
        
        output_path = os.path.join(output_subdir, output_filename)

        cv2.imwrite(output_path, image_bgr)
        print(f"[SAVE] {output_path} | score: {prediction_score:.6f}") 

# ---------------------------
# Final Evaluation
# ---------------------------
print(f"\n[INFO] Total images analyzed: {count_images}")

if num_classes == 2:
    best_threshold, best_f1 = find_best_threshold(ground_truth_labels, predicted_probabilities)
    print(f"[INFO] Best threshold found: {best_threshold:.3f}")
    print(f"[INFO] Optimal F1-score: {best_f1:.3f}")
    final_predictions = (np.array(predicted_probabilities) >= best_threshold).astype(int)
else:
    final_predictions = predicted_labels 

# --- Confusion Matrix ---
cm = confusion_matrix(ground_truth_labels, final_predictions)
print("\n[INFO] Confusion Matrix:")

if num_classes == 2:
    cm = confusion_matrix(ground_truth_labels, final_predictions, labels=[0, 1])
    # Stampa dettagliata per la matrice di confusione binaria
    tn, fp, fn, tp = cm.ravel()
    total_positives = tp + fn
    total_negatives = tn + fp
    tn_perc = (tn / total_negatives) * 100 if total_negatives > 0 else 0
    fp_perc = (fp / total_negatives) * 100 if total_negatives > 0 else 0
    fn_perc = (fn / total_positives) * 100 if total_positives > 0 else 0
    tp_perc = (tp / total_positives) * 100 if total_positives > 0 else 0

    print("-" * 55)
    print(f"| {'':^25} | {'Predicted':^25} |")
    print("-" * 55)
    print(f"| {'':^25} | {'Negative (0)':^12} | {'Positive (1)':^12} |")
    print("-" * 55)
    print(f"| {'Actual Negative (0)':<25} | {tn:<5} ({tn_perc:.1f}%) | {fp:<5} ({fp_perc:.1f}%) |")
    print("-" * 55)
    print(f"| {'Actual Positive (1)':<25} | {fn:<5} ({fn_perc:.1f}%) | {tp:<5} ({tp_perc:.1f}%) |")
    print("-" * 55)
    print("\nLegend:")
    print(f"TP (True Positives): {tp}")
    print(f"TN (True Negatives): {tn}")
    print(f"FP (False Positives): {fp} (Type I Error)")
    print(f"FN (False Negatives): {fn} (Type II Error)")
else:
    # Stampa tabellare per la matrice di confusione multi-classe
    class_names_int = sorted([int(c) for c in class_names])
    
    # Correzione del SyntaxError
    header_title = 'Actual \\ Predicted'
    header = f"| {header_title:^20} |" + "".join([f" {i:^7} |" for i in class_names_int])
    
    print("-" * len(header))
    print(header)
    print("-" * len(header))

    for i, row in enumerate(cm):
        row_sum = np.sum(row)
        line = f"| {class_names_int[i]:^20} |"
        for j, val in enumerate(row):
            perc = (val / row_sum) * 100 if row_sum > 0 else 0
            cell = f"{val}|{perc:3.0f}%"
            line += f" {cell:^7} |"
        print(line)
        print("-" * len(header))

    print("\nLegend: (Value|Row %)")
