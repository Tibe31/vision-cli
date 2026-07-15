"""Best-checkpoint helper for classification training (PyTorch).

Ports the previous Keras dual-metric checkpoint logic: a new checkpoint is saved
when validation accuracy improves beyond a tolerance, or when accuracy is stable
(within tolerance) but the validation loss improves. Tracks the best accuracy /
loss so they can later be embedded in the exported ONNX metadata.
"""

from __future__ import annotations

import math
import os
from datetime import datetime
from typing import Callable


class BestCheckpoint:
    """Track the best model by a dual accuracy/loss criterion and save it."""

    def __init__(self, checkpoint_path: str, log_dir: str, tolerance: float = 0.001) -> None:
        self.checkpoint_path = checkpoint_path
        self.log_dir = log_dir
        self.log_file = os.path.join(log_dir, "performance_monitor.txt")
        self.tolerance = tolerance
        self.best_accuracy = -math.inf
        self.best_loss = math.inf
        # Metrics of the epoch whose weights are actually on disk. Kept separate
        # from best_accuracy/best_loss (comparison baselines, tracked
        # independently) so exported metadata always describes the saved model.
        self.saved_accuracy = -math.inf
        self.saved_loss = math.inf
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)

    def update(
        self,
        epoch: int,
        val_accuracy: float,
        val_loss: float,
        save_fn: Callable[[str], None],
    ) -> bool:
        """Evaluate the epoch's metrics and save the model if it improved.

        Args:
            epoch: Zero-based epoch index.
            val_accuracy: Validation accuracy for the epoch.
            val_loss: Validation loss for the epoch.
            save_fn: Callable that persists the model to the given path.

        Returns:
            True if the checkpoint was saved this epoch.
        """
        save = False
        if val_accuracy > self.best_accuracy + self.tolerance:
            save = True
            reason = f"Accuracy migliorata: {val_accuracy:.4f} > {self.best_accuracy:.4f}"
        elif (
            abs(val_accuracy - self.best_accuracy) <= self.tolerance
            and val_loss < self.best_loss
        ):
            save = True
            reason = (
                f"Accuracy stabile ({val_accuracy:.4f}), ma loss migliorata: "
                f"{val_loss:.4f} < {self.best_loss:.4f}"
            )
        else:
            reason = f"Nessun miglioramento: acc={val_accuracy:.4f}, loss={val_loss:.4f}"

        if save:
            self.best_accuracy = max(self.best_accuracy, val_accuracy)
            self.best_loss = min(self.best_loss, val_loss)
            self.saved_accuracy = val_accuracy
            self.saved_loss = val_loss
            save_fn(self.checkpoint_path)
            msg = (
                f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - "
                f"Epoch {epoch + 1}: model saved. {reason}"
            )
            with open(self.log_file, "a") as f:
                f.write(msg + "\n")
            print(msg)
        else:
            print(f"[Epoch {epoch + 1}] {reason}")
        return save
