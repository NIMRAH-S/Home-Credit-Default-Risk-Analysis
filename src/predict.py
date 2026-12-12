"""Predict on original-format application rows using the saved final model."""
import argparse
import pandas as pd
from joblib import load
from src.pipeline import clean_rows,features

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',default='data/raw/application_test.csv'); p.add_argument('--output',default='outputs/inference.csv'); a=p.parse_args()
    x=pd.read_csv(a.input); bundle=load('outputs/best_model.joblib'); prob=bundle['model'].predict_proba(bundle['preprocessor'].transform(features(clean_rows(x))))[:,1]; pd.DataFrame({'SK_ID_CURR':x.SK_ID_CURR,'TARGET':prob,'PREDICTED_CLASS':(prob>=bundle['threshold']).astype(int)}).to_csv(a.output,index=False)
if __name__=='__main__': main()
