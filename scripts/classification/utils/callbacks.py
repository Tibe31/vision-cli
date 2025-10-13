import tensorflow as tf
import numpy as np
from datetime import datetime
import os

class ModelCheckpointCallback:
    def __init__(self, checkpoint_filepath, monitor='val_loss', mode='min', save_best_only=True, log_dir="logs"):
        self.checkpoint_filepath = checkpoint_filepath
        self.monitor = monitor
        self.mode = mode
        self.save_best_only = save_best_only
        self.log_dir = log_dir
        
        # Inizializza i valori migliori qui
        self.best_accuracy = -np.Inf
        self.best_loss = np.Inf

        os.makedirs(os.path.dirname(checkpoint_filepath), exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)

    def get_callback(self):
        class CustomModelCheckpoint(tf.keras.callbacks.Callback):
            def __init__(self, outer_instance, filepath, monitor, mode, save_best_only, log_dir):
                super().__init__()
                self.outer = outer_instance  # Riferimento all'istanza esterna
                self.filepath = filepath
                self.monitor = monitor
                self.mode = mode
                self.save_best_only = save_best_only
                self.log_file = os.path.join(log_dir, "performance_monitor.txt")

                # Questi sono i migliori valori *di questa specifica run*, non globali
                self.current_run_best_accuracy = -np.Inf
                self.current_run_best_loss = np.Inf
                self.tolerance = 0.001

            def on_epoch_end(self, epoch, logs=None):
                logs = logs or {}
                accuracy_key = None
                loss_key = 'val_loss'

                # Cerca metrica di accuratezza
                for key in logs.keys():
                    if key in ['val_accuracy', 'val_binary_accuracy', 'val_categorical_accuracy']:
                        accuracy_key = key
                        break

                current_accuracy = logs.get(accuracy_key)
                current_loss = logs.get(loss_key)

                if current_accuracy is None or current_loss is None:
                    print(f"⚠️ Warning: '{accuracy_key}' o 'val_loss' non presenti nei logs.")
                    return

                save = False
                reason = ""

                # LOGICA DUAL METRIC
                if current_accuracy > self.current_run_best_accuracy + self.tolerance:
                    save = True
                    reason = f"Accuracy migliorata: {current_accuracy:.4f} > {self.current_run_best_accuracy:.4f}"
                elif (abs(current_accuracy - self.current_run_best_accuracy) <= self.tolerance and
                      current_loss < self.current_run_best_loss):
                    save = True
                    reason = f"Accuracy stabile ({current_accuracy:.4f}), ma loss migliorata: {current_loss:.4f} < {self.current_run_best_loss:.4f}"
                else:
                    reason = f"Nessun miglioramento: acc={current_accuracy:.4f}, loss={current_loss:.4f}"

                if save:
                    self.current_run_best_accuracy = max(self.current_run_best_accuracy, current_accuracy)
                    self.current_run_best_loss = min(self.current_run_best_loss, current_loss)
                    
                    # Aggiorna i valori nell'istanza esterna
                    self.outer.best_accuracy = self.current_run_best_accuracy
                    self.outer.best_loss = self.current_run_best_loss
                    
                    self._save_model(epoch, reason)
                else:
                    print(f"[Epoch {epoch+1}] ❌ {reason}")

            def _save_model(self, epoch, reason):
                self.model.save(self.filepath)
                log_msg = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - Epoch {epoch+1}: model saved. {reason}"
                with open(self.log_file, "a") as f:
                    f.write(log_msg + "\n")
                print(log_msg)

        return CustomModelCheckpoint(
            outer_instance=self,  # Passa l'istanza di ModelCheckpointCallback
            filepath=self.checkpoint_filepath,
            monitor=self.monitor,
            mode=self.mode,
            save_best_only=self.save_best_only,
            log_dir=self.log_dir
        )
