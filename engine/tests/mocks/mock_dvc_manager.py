# Mock script per dvc_manager.py
import sys

print("--- MOCK DVC MANAGER SCRIPT RUNNING ---")
with open("mock_dvc_manager.success", "w") as f:
    f.write("success")
print("--- MOCK DVC MANAGER SCRIPT FINISHED ---")
sys.exit(0)
