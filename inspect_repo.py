
import pandas as pd
import scanpy as sc
import json
import os

print('=== 1. SINGLE-CELL METRICS ===')
n_path = 'data/pilot/tcga_pilot_subsample.h5ad'
if os.path.exists(n_path):
    a = sc.read_h5ad(n_path)
    print(f'Cells: {a.n_obs}')
    p_col = 'patient' if 'patient' in a.obs else ('sample' if 'sample' in a.obs else None)
    print(f'Patients: {a.obs[p_col].nunique() if p_col else "N/A"}')
    if 'cell_state' in a.obs:
        print('Cell States:\n', a.obs['cell_state'].value_counts(normalize=True) * 100)
    if 'idh_status' in a.obs:
        print('IDH Status:\n', a.obs['idh_status'].value_counts())
else:
    print('Neftel h5ad not found at target path.')

print('\n=== 2. PATIENT SPLITS ===')
s_path = 'splits/combined_full_cohort_neftel_patient_splits.json'
if os.path.exists(s_path):
    with open(s_path) as f:
        s = json.load(f)
    print({k: len(v) for k, v in s.items() if isinstance(v, list)})
else:
    print('Splits file not found.')

print('\n=== 3. CLINICAL DATA FILES ===')
for root, dirs, files in os.walk('data'):
    for file in files:
        if any(x in file.lower() for x in ['clinical', 'meta', 'tcga', 'cgga', 'verdict', 'outcome']) and file.endswith(('.csv', '.tsv', '.json')):
            p = os.path.join(root, file)
            try:
                df = pd.read_csv(p) if file.endswith('.csv') else pd.read_json(p)
                print(f'{p}: {len(df)} rows')
            except Exception:
                pass