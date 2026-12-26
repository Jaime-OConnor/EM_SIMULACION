"""Trains the detector and saves it.  Run: python train.py"""

from core import MODEL_PATH, save_model, train_charge_model

N_CHARGES = (5, 10)   # each set has between 5 and 10 charges; the network does NOT know how many

if __name__ == "__main__":
    model, _, _, _, stats = train_charge_model(
        n_charges=N_CHARGES,
        num_sets=800,       # NEW samples per epoch (not stored in RAM)
        epochs=20,
        batch_size=32,
        learning_rate=1e-3,
        n_test=1000,        # fixed test set
        num_workers=8,      # CPU cores generating data (lower it if things go wrong)
        min_sep=0,          # minimum separation between charges (m)
    )
    save_model(model, stats, MODEL_PATH)
