# Mock script per labelimg
import sys

print("--- MOCK LABELIMG SCRIPT RUNNING ---")
with open("mock_labelimg.success", "w") as f:
    f.write("success")
print("--- MOCK LABELIMG SCRIPT FINISHED ---")
sys.exit(0)
