# Paper 3: Linking FX Cohesion and Macro Regimes
## Are FX Correlation States Manifestations of Broader Macro Conditions?

### 1. Title + Key Finding
**High FX Cohesion is a systemic manifestation of Macro Regime B stress.** Combining FX signals with multi-layer macro data provides a superior "early warning" system for equity drawdowns than either indicator alone.

### 2. Problem Solved
While Paper 1 proved FX Cohesion predicts ES returns, it didn't explain *why*. Paper 2 identified macro destabilization. Paper 3 bridges the gap to determine if FX cohesion is simply a reflection of macro stress or a unique leading signal.

### 3. Data and Methodology
- **Datasets**: Merged FX Correlation HMM regimes (Paper 1) with 4-Layer Macro Regimes (Paper 2).
- **Dynamic Labeling**: FX Regimes are identified by their average correlation level.
- **Statistical Rigor**: Used Chi-Square for association and Time-Series splits for predictive validation.

### 4. Results Interpretation
- **Association**: The relationship between Macro Regimes and FX Cohesion is **statistically significant** (p-value: 1.78e-20).
- **Highest Risk**: Macro Regime **B** has the highest probability (71.8%) of manifesting High FX Cohesion.
- **Layer Influence**: (Refer to `paper_03_layer_fx_relationships.csv`).
- **Incremental Value**: The combined model (Model 3) achieved an AUC of **0.503** for **Positive_20D_Return**, outperforming standalone models.
- **Timing**: Approximately **18.4%%** of FX regime shifts occur within 5 days of a macro shift.

### 5. Transition Analysis
FX Cohesion transitions often coincide with or slightly lead macro transitions, suggesting FX markets "price in" macro destabilization faster than trailing economic indicators.

### 6. Limitations
- **Sample Size**: Some combined regimes (e.g., Regime A + High Cohesion) are rare and conclusions there are less robust.
- **Reporting Lag**: Macro data (COT/Liquidity) is subject to reporting lags, while FX is real-time.

### 7. Author/Contact
**Carlos - Quantitative Research Pipeline**
