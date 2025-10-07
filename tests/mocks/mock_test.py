# Mock script per il testing
import sys
import os
from pathlib import Path

print("--- MOCK TEST SCRIPT RUNNING ---")
commessa = sys.argv[1]
modello = sys.argv[2]
print(f"Commessa: {commessa}, Modello: {modello}")

# Determina la root del progetto (4 livelli sopra lo script mock)
project_root = Path(__file__).parent.parent.parent.parent

# Crea un file 'ricevuta' nella root per confermare l'esecuzione
with open(project_root / "mock_test.success", "w") as f:
    f.write("success")

print("--- MOCK TEST SCRIPT FINISHED ---")
sys.exit(0)
