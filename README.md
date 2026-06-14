# Research Brief: The FX-Macro Linkage (Paper 03)

## Abstract
This research investigates the statistical and predictive relationship between Foreign Exchange (FX) market cohesion and multi-layer macroeconomic regimes. By integrating Hidden Markov Model (HMM) derived FX correlation regimes with a proprietary "Destabilization Score" synthesized from Liquidity, Credit, Positioning, and Volatility pillars, this framework quantifies the systemic risk relationship between currency markets and equity performance.

## Methodology
1. **Data Fusion**: Merges the FX Cohesion time-series (from Paper 01) with the 4-layer Macro Regime dataset (from Paper 02).
2. **Regime Overlap Analysis**: Utilizes Chi-Square contingency tests and Cramer's V to determine the statistical dependence between macro stress levels and FX "locking" behavior.
3. **Incremental Modeling**: Trains Random Forest and Linear models to evaluate if combined FX-Macro signals provide superior predictive AUC and R-squared for equity returns compared to single-source models.
4. **Transition Dynamics**: Analyzes the synchronization of regime shifts between asset classes to identify leading indicators for market turning points.

## How to Run

### 1. Prerequisite Data
Ensure the following files are present in the `data/` subdirectory within this folder:
- `FX_Cohesion_Research_Data.csv` (Output from Paper 01)
- `paper_02_macro_master_dataset.csv` (Output from Paper 02)

### 2. Execution
Run the scripts in the following order to generate the full research output:

```bash
# Main research integration and statistical analysis
python FXMacro.py

# Generate 3-year chunked visual overlays for ES price action
python VisualOverlay.py

# Run data integrity and density validation suite
python ValidateData.py

# Aggregate all CSV outputs into a Markdown research brief
python AggregateResults.py
```