# exp_settings.py

PATIENT_IDS = list(range(1, 17))  # ID01–ID16

def get_experiment(test_patient_id: int) -> dict:
    remaining = [p for p in PATIENT_IDS if p != test_patient_id]

    return {
        "test":  [test_patient_id],
        "train": remaining,
    }