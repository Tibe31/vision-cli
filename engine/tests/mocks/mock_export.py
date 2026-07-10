import os
import sys
from pathlib import Path

# Questo mock script simula le due fasi dello script di esportazione reale.

# Determina la root del progetto dalla variabile d'ambiente fornita dal test
project_root_str = os.environ.get("PROJECT_ROOT")
if not project_root_str:
    project_root = Path(__file__).parent.parent.parent.parent
else:
    project_root = Path(project_root_str)

# Fase 1: Lo script viene chiamato per ottenere le informazioni sul modello.
# Il test si aspetta che l'output su stdout sia ESATTAMENTE 'nome_modello tipo_algoritmo'
if '--stage' in sys.argv and 'select_modello' in sys.argv:
    # I valori sono hardcodati per corrispondere a quelli usati nella suite di test
    print("test_model object_detection")
    sys.exit(0)

# Fase 2: Lo script viene chiamato per eseguire l'esportazione vera e propria.
# Il test verifica solo che lo script venga eseguito e crei il file di successo.
if '--stage' in sys.argv and 'select_and_export' in sys.argv:
    with open(project_root / "mock_export.success", "w") as f:
        f.write("success")
    sys.exit(0)

# Se chiamato in qualsiasi altro modo, esce con un errore.
print("ERRORE: Argomenti non validi per mock_export.py", file=sys.stderr)
sys.exit(1)
