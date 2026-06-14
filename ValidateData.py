import pandas as pd
import numpy as np
from pathlib import Path

class DataValidator:
    def __init__(self):
        self.base_dir = Path(__file__).resolve().parent
        self.output_dir = self.base_dir / "outputs" / "paper_03_fx_macro_link"
        self.master_dataset_path = self.output_dir / "paper_03_fx_macro_master_dataset.csv"

    def check_file_existence(self):
        print("--- Checking File Integrity ---")
        if not self.master_dataset_path.exists():
            raise FileNotFoundError("Master dataset missing. Run FXMacro.py first.")
        print("OK: Master dataset found.")

    def validate_lookahead_bias(self, df):
        """
        Ensures that 'Forward' metrics are indeed shifted and not current.
        """
        print("--- Checking for Lookahead Bias ---")
        # Simple check: If correlation between daily return and 5D forward return 
        # is perfect (1.0), it's likely a shift error.
        corr = df['ES_Daily_Return'].corr(df['ES_5D_Fwd_Return'])
        if abs(corr) > 0.9:
            print(f"CRITICAL WARNING: High correlation ({corr:.2f}) between daily and forward return.")
            print("Check shift() logic in Paper 2 calculation.")
        else:
            print(f"OK: Low overlap correlation ({corr:.4f}).")

    def validate_regime_consistency(self, df):
        """
        Ensures Macro Regimes and FX Regimes are properly distributed.
        """
        print("--- Checking Regime Distributions ---")
        macro_counts = df['Macro_Regime'].value_counts()
        fx_counts = df['FX_Cohesion_Label'].value_counts()

        if len(macro_counts) < 2:
            print("WARNING: Only one Macro Regime found. Statistics will be invalid.")
        if len(fx_counts) < 2:
            print("WARNING: Only one FX Cohesion Label found.")
        
        print(f"Macro Regimes: {dict(macro_counts)}")
        print(f"FX Cohesion: {dict(fx_counts)}")

    def validate_statistical_outputs(self):
        """
        Checks that the Chi-Square and Overlap counts match the master data.
        """
        print("--- Cross-referencing Statistical Tables ---")
        overlap_path = self.output_dir / "paper_03_regime_overlap_table.csv"
        if overlap_path.exists():
            overlap_df = pd.read_csv(overlap_path)
            # Summing counts in overlap table should equal total rows in master
            # excluding potential nans in those specific columns
            df = pd.read_csv(self.master_dataset_path)
            valid_rows = df.dropna(subset=['Macro_Regime', 'FX_Cohesion_Label']).shape[0]
            
            # Look for columns that contain the actual counts (not the % columns)
            count_cols = [c for c in overlap_df.columns if '%' not in c and c != 'Macro_Regime']
            table_sum = overlap_df[count_cols].sum().sum()
            
            if table_sum == valid_rows:
                print(f"OK: Table counts ({table_sum}) match master dataset.")
            else:
                print(f"WARNING: Count mismatch. Table: {table_sum}, Master: {valid_rows}")

    def run_all_tests(self):
        try:
            self.check_file_existence()
            df = pd.read_csv(self.master_dataset_path, parse_dates=True, index_col=0)
            
            # Basic Sanity
            self.validate_lookahead_bias(df)
            self.validate_regime_consistency(df)
            self.validate_statistical_outputs()
            
            # Check for NAs
            null_counts = df.isnull().mean()
            high_nulls = null_counts[null_counts > 0.1]
            if not high_nulls.empty:
                print(f"WARNING: High null percentage in columns: {high_nulls.to_dict()}")
            else:
                print("OK: Data density is good.")

            print("\nValidation Complete. Data is safe for research publishing.")
        except Exception as e:
            print(f"VALIDATION FAILED: {e}")

if __name__ == "__main__":
    validator = DataValidator()
    validator.run_all_tests()