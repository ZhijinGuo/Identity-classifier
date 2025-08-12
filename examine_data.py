#!/usr/bin/env python3
"""
Script to examine the structure of data files for the multilabel classification project.
"""

import pandas as pd
import os

def examine_file(filepath, max_rows=5):
    """Examine a file and print its structure"""
    print(f"\n{'='*60}")
    print(f"FILE: {os.path.basename(filepath)}")
    print(f"{'='*60}")
    
    try:
        if filepath.endswith('.xlsx'):
            # Try to read Excel file
            xl_file = pd.ExcelFile(filepath)
            print(f"Sheet names: {xl_file.sheet_names}")
            
            for sheet_name in xl_file.sheet_names:
                print(f"\n--- Sheet: {sheet_name} ---")
                df = pd.read_excel(filepath, sheet_name=sheet_name)
                print(f"Shape: {df.shape}")
                print(f"Columns: {list(df.columns)}")
                print(f"First {max_rows} rows:")
                print(df.head(max_rows))
                
        elif filepath.endswith('.csv'):
            df = pd.read_csv(filepath)
            print(f"Shape: {df.shape}")
            print(f"Columns: {list(df.columns)}")
            print(f"First {max_rows} rows:")
            print(df.head(max_rows))
    except Exception as e:
        print(f"Error reading {filepath}: {e}")

def main():
    data_dir = "/Users/engs2742/Identity_classifier/data"
    
    # List all files in data directory
    files = os.listdir(data_dir)
    print(f"Files in {data_dir}:")
    for f in files:
        print(f"  - {f}")
    
    # Examine each data file
    data_files = [
        "user_descriptions_with_preds.xlsx",
        "tweets_data_original_copy.xlsx", 
        "New_Label_Mapping0226.xlsx",
        "NEW_Coded_Bios_and_Labels0229.xlsx"
    ]
    
    for filename in data_files:
        filepath = os.path.join(data_dir, filename)
        if os.path.exists(filepath):
            examine_file(filepath)
        else:
            print(f"\nFile not found: {filepath}")

if __name__ == "__main__":
    main()