# Mock script per il training
import sys
print("--- MOCK TRAIN SCRIPT RUNNING ---")
commessa = sys.argv[1]
modello = sys.argv[2]
print(f"Commessa: {commessa}, Modello: {modello}")
# Crea un file 'ricevuta' per confermare l'esecuzione
with open("mock_train.success", "w") as f:
    f.write("success")
print("--- MOCK TRAIN SCRIPT FINISHED ---")
sys.exit(0)
