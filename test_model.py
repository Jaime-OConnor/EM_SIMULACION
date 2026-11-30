"""Tests a saved model on new random data.  Run: python test_model.py [model_path]"""

import sys

from core import (MODEL_PATH, ChargeDataset, compare_predictions, evaluate_detector,
                  generate_random_sets, load_model)

N_CHARGES = (5, 10)

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else MODEL_PATH
    model, stats = load_model(path)

    new_data = generate_random_sets(num_sets=18, n_charges=N_CHARGES, plot=False)
    new_ds = ChargeDataset(new_data, stats)
    print("\nMetrics on new data:")
    evaluate_detector(model, new_ds, stats)
    compare_predictions(model, new_ds, stats)
