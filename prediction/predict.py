import argparse
import os
import pandas as pd
from xgboost import XGBClassifier

def predict(features_path, patient_info_path, model_path, out_dir):
    features = pd.read_csv(features_path)
    patient_info = pd.read_csv(patient_info_path)
    os.makedirs(out_dir, exist_ok=True)

    merged = pd.merge(features, patient_info, on=('name'))\
               .drop(columns=['name', 'total_lung_vol'])\
               .rename(columns={'age' : 'age_at_approval'})

    model = XGBClassifier()
    model.load_model(model_path)

    X = merged[model.feature_names_in_]

    merged['pred'] = model.predict_proba(X)[:,1]
    merged = merged.groupby('pid').aggregate('mean')
    merged.to_csv(os.path.join(out_dir, 'preds.csv'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('features-path', type=str)
    parser.add_argument('patient-info-path', type=str)
    parser.add_argument('model-path', type=str)
    parser.add_argument('out-dir', type=str)
    args = parser.parse_args()
    main(**vars(args))
