# Runs the whole project in order. One command rebuilds every result the dashboard needs.
import time

from src.build_training_table import main as build_training_table_step
from src.evaluate import main as error_analysis_step
from src.explain import main as explain_step
from src.train import main as train_step

STEPS = [
    ("1/4 Build training table (PySpark)", build_training_table_step),
    ("2/4 Train baseline and LightGBM models", train_step),
    ("3/4 Explain predictions (SHAP)", explain_step),
    ("4/4 Error analysis and charts", error_analysis_step),
]


def main():
    total_start = time.time()
    for name, step in STEPS:
        print(f"\n=== {name} ===")
        start = time.time()
        step()
        print(f"Finished in {time.time() - start:.0f} s")
    print(f"\nPipeline complete in {time.time() - total_start:.0f} s.")
    print("Start the dashboard with: streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()