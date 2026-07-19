import os
import sys

# Add Enterprise_AI_Platform to sys.path so we can import modules
base_path = r"c:\Users\Udaya bhanu\Ai-project\Enterprise_AI_Platform"
sys.path.insert(0, base_path)

print("Starting Comprehensive Verification...")

files_to_check = [
    "config.py",
    "app.py",
    "utils/loader.py",
    "utils/helper.py",
    
    # Module A
    "customer_analytics/neural_network.py",
    "customer_analytics/utils.py",
    "dashboard/analytics.py",
    
    # Module B
    "natural_language/preprocessing.py",
    "natural_language/sentiment.py",
    "natural_language/embeddings.py",
    "natural_language/ner.py",
    "dashboard/nlp.py",
    
    # Module C
    "risk_detection/lstm_model.py",
    "risk_detection/gru_model.py",
    "risk_detection/anomaly_detection.py",
    "dashboard/risk.py",
    
    # Skeletons / Other Pages
    "dashboard/home.py",
    "dashboard/segmentation.py",
    "dashboard/feature.py",
    "dashboard/forecasting.py"
]

all_passed = True

# 1. Check syntax by compiling
for f in files_to_check:
    full_path = os.path.join(base_path, f.replace('/', os.sep))
    print(f"Checking syntax: {f}...", end=" ")
    try:
        with open(full_path, 'r', encoding='utf-8') as file:
            content = file.read()
        compile(content, full_path, 'exec')
        print("[OK]")
    except Exception as e:
        print(f"[FAIL]: {e}")
        all_passed = False

# 2. Check imports
print("\nTesting imports of modules...")
try:
    import config
    import utils.loader
    import utils.helper
    print("[OK] Core utilities imported successfully")
except Exception as e:
    print(f"[FAIL] Core utilities import failed: {e}")
    all_passed = False

try:
    import customer_analytics.neural_network
    import customer_analytics.utils
    import dashboard.analytics
    print("[OK] Module A packages imported successfully")
except Exception as e:
    print(f"[FAIL] Module A import failed: {e}")
    all_passed = False

try:
    import natural_language.preprocessing
    import natural_language.sentiment
    import natural_language.embeddings
    import natural_language.ner
    import dashboard.nlp
    print("[OK] Module B packages imported successfully")
except Exception as e:
    print(f"[FAIL] Module B import failed: {e}")
    all_passed = False

try:
    import risk_detection.lstm_model
    import risk_detection.gru_model
    import risk_detection.anomaly_detection
    import dashboard.risk
    print("[OK] Module C packages imported successfully")
except Exception as e:
    print(f"[FAIL] Module C import failed: {e}")
    all_passed = False

if all_passed:
    print("\nALL SYSTEM CHECKS PASSED SUCCESSFULLY!")
    sys.exit(0)
else:
    print("\nSOME SYSTEM CHECKS FAILED.")
    sys.exit(1)
