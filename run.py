import os
import subprocess
from joblib import Parallel, delayed

os.environ["MKL_THREADING_LAYER"] = "GNU"

def run_patient(patient_id):
    print(f"--- Starting Patient {patient_id} ---")
    subprocess.run(["python", "main.py", f"experiment_id={patient_id}"], check=True)
 
os.makedirs("results", exist_ok=True)
 
Parallel(n_jobs=2)(delayed(run_patient)(i) for i in range(1, 17))