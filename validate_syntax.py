import os, sys, py_compile

base_path = r"c:\Users\Udaya bhanu\Ai-project\Enterprise_AI_Platform"

files_to_check = [
    "config.py", "app.py",
    "utils/loader.py", "utils/helper.py",
    "customer_analytics/neural_network.py", "customer_analytics/utils.py",
    "natural_language/preprocessing.py", "natural_language/sentiment.py",
    "natural_language/embeddings.py", "natural_language/ner.py",
    "risk_detection/lstm_model.py", "risk_detection/gru_model.py",
    "risk_detection/anomaly_detection.py",
    "dashboard/home.py", "dashboard/analytics.py", "dashboard/nlp.py",
    "dashboard/risk.py", "dashboard/segmentation.py",
    "dashboard/feature.py", "dashboard/forecasting.py"
]

all_passed = True
for f in files_to_check:
    full_path = os.path.join(base_path, f.replace('/', os.sep))
    try:
        with open(full_path, 'r', encoding='utf-8') as fh:
            compile(fh.read(), full_path, 'exec')
        print(f"[OK] {f}")
    except SyntaxError as e:
        print(f"[SYNTAX FAIL] {f}: {e}")
        all_passed = False
    except FileNotFoundError:
        print(f"[MISSING] {f}")
        all_passed = False

if all_passed:
    print("\nALL SYNTAX CHECKS PASSED!")
else:
    print("\nSOME CHECKS FAILED.")
    sys.exit(1)
