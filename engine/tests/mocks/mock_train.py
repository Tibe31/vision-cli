# Mock script per il training
import os
import sys
from pathlib import Path

print("--- MOCK TRAIN SCRIPT RUNNING ---")
commessa = sys.argv[1]
modello = sys.argv[2]
print(f"Commessa: {commessa}, Modello: {modello}")

# Determina la root del progetto dalla variabile d'ambiente fornita dal test
project_root_str = os.environ.get("PROJECT_ROOT")
if not project_root_str:
    # Fallback se la variabile non e' impostata (non dovrebbe accadere in test)
    project_root = Path(__file__).parent.parent.parent.parent
else:
    project_root = Path(project_root_str)

# Crea un file 'ricevuta' nella root per confermare l'esecuzione
with open(project_root / "mock_train.success", "w") as f:
    f.write("success")

print("--- MOCK TRAIN SCRIPT FINISHED ---")
sys.exit(0)
