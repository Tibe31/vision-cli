# Mock script per il testing
import sys
print("--- MOCK TEST SCRIPT RUNNING ---")
commessa = sys.argv[1]
modello = sys.argv[2]
print(f"Commessa: {commessa}, Modello: {modello}")
# Crea un file 'ricevuta' per confermare l'esecuzione
with open("mock_test.success", "w") as f:
    f.write("success")
print("--- MOCK TEST SCRIPT FINISHED ---")
sys.exit(0)
