"""Example: python inference.py --csv recent_100hz.csv --model models/selected_model.json"""
from pathlib import Path
import argparse
import json
import pandas as pd
from core import INPUT_COLUMNS, predict_recent

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--csv',type=Path,required=True)
    parser.add_argument('--model',type=Path,default=Path(__file__).resolve().parent/'models/selected_model.json')
    args=parser.parse_args();model=json.loads(args.model.read_text())
    frame=pd.read_csv(args.csv,usecols=INPUT_COLUMNS)
    output=predict_recent(frame,model)
    print(json.dumps({k:v.tolist() for k,v in output.items()},indent=2))

if __name__=='__main__':main()
