import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

def create_overlay_charts():
    """
    Generates ES price charts in 3-year chunks with FX Cohesion shading 
    and Macro Regime scatter overlays.
    """
    # Paths
    base_dir = Path(__file__).resolve().parent
    input_path = base_dir / "outputs" / "paper_03_fx_macro_link" / "paper_03_fx_macro_master_dataset.csv"
    output_dir = base_dir / "outputs" / "overlay_charts"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        print(f"Error: Master dataset not found at {input_path}. Please run FXMacro.py first.")
        return

    # Load data
    df = pd.read_csv(input_path, index_col=0, parse_dates=True)
    
    # Color Map for Macro Regimes
    # A: Stable (Green), B: Warning (Yellow), C: Unstable (Orange), D: Crisis (Red)
    macro_colors = {
        'A': '#2ca02c',  # Green
        'B': '#ffd700',  # Gold/Yellow
        'C': '#ff7f0e',  # Orange
        'D': '#d62728'   # Red
    }
    
    # Chunking parameters
    years_per_chunk = 3
    start_date = df.index.min()
    end_date = df.index.max()
    
    current_start = start_date
    while current_start <= end_date:
        current_end = current_start + pd.DateOffset(years=years_per_chunk)
        chunk = df.loc[current_start:current_end].copy()
        
        if chunk.empty:
            current_start = current_end
            continue
            
        fig, ax = plt.subplots(figsize=(16, 9))
        
        # 1. Plot ES Close Price (as the baseline)
        ax.plot(chunk.index, chunk['ES_Close'], color='black', alpha=0.4, label='ES Close', linewidth=1.2)
        
        # 2. Overlay FX Cohesion Shading (High Cohesion = Blue Shading)
        # We detect the spans of High Cohesion to avoid overlapping axvspan calls
        hc_mask = chunk['FX_Cohesion_Label'] == 'High Cohesion'
        if hc_mask.any():
            # Detect changes to find start/end dates of cohesion regimes
            changes = (chunk['FX_Cohesion_Label'] != chunk['FX_Cohesion_Label'].shift()).cumsum()
            is_first_span = True
            for _, group in chunk.groupby(changes):
                if group['FX_Cohesion_Label'].iloc[0] == 'High Cohesion':
                    ax.axvspan(group.index[0], group.index[-1], color='royalblue', alpha=0.1, 
                               label='High FX Cohesion' if is_first_span else "")
                    is_first_span = False
        
        # 3. Overlay Macro Regimes as scatter points on the ES line
        for regime, color in macro_colors.items():
            regime_data = chunk[chunk['Macro_Regime'] == regime]
            if not regime_data.empty:
                ax.scatter(regime_data.index, regime_data['ES_Close'], 
                           color=color, s=25, label=f'Macro Regime {regime}', zorder=3, alpha=0.8)

        # Formatting for readability
        title_start = current_start.strftime('%b %Y')
        title_end = chunk.index.max().strftime('%b %Y')
        ax.set_title(f"ES Overlay: FX Cohesion & Macro States ({title_start} - {title_end})", fontsize=15, fontweight='bold')
        ax.set_ylabel("S&P 500 E-mini (ES) Price", fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.3)
        
        # Sort and clean legend
        handles, labels = ax.get_legend_handles_labels()
        unique = [(h, l) for i, (h, l) in enumerate(zip(handles, labels)) if l not in labels[:i]]
        ax.legend(*zip(*unique), loc='upper left', frameon=True, fontsize=10, ncol=2)
        
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        save_path = output_dir / f"overlay_{current_start.strftime('%Y%m')}.png"
        plt.savefig(save_path, dpi=300)
        print(f"Generated chart: {save_path.name}")
        plt.close()

        current_start = current_end

if __name__ == "__main__":
    create_overlay_charts()