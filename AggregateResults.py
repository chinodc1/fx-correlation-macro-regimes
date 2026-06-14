import pandas as pd
from pathlib import Path

def aggregate_for_llm():
    """
    Reads all CSV outputs from Paper 3 and combines them into a single 
    Markdown file formatted for LLM ingestion.
    """
    base_dir = Path(__file__).resolve().parent
    output_dir = base_dir / "outputs" / "paper_03_fx_macro_link"
    final_report_path = output_dir / "llm_research_brief.md"

    if not output_dir.exists():
        print(f"Error: Output directory {output_dir} does not exist.")
        return

    files_to_summarize = [
        ("Statistical Summary", "paper_03_statistical_tests.csv"),
        ("Regime Overlap Contingency", "paper_03_regime_overlap_table.csv"),
        ("Macro Layer vs FX Relationship", "paper_03_layer_fx_relationships.csv"),
        ("Combined Regime Performance", "paper_03_combined_regime_performance.csv"),
        ("Predictive Model Comparison", "paper_03_model_comparison.csv"),
        ("Transition Timing Stats", "paper_03_transition_timing.csv"),
        ("Conditional Probabilities", "paper_03_conditional_probabilities.csv")
    ]

    markdown_content = []
    markdown_content.append("# Research Brief: The FX-Macro Linkage (Paper 03)")
    markdown_content.append("This document contains the raw numerical results from the Paper 3 research pipeline. Use this data to write a formal quantitative research paper.\n")

    for title, filename in files_to_summarize:
        file_path = output_dir / filename
        if file_path.exists():
            df = pd.read_csv(file_path)
            markdown_content.append(f"## {title}")
            markdown_content.append(f"Source: `{filename}`")
            markdown_content.append(df.to_markdown(index=False))
            markdown_content.append("\n")
        else:
            print(f"Warning: {filename} not found.")

    # Add a data snippet of the master dataset
    master_path = output_dir / "paper_03_fx_macro_master_dataset.csv"
    if master_path.exists():
        master_df = pd.read_csv(master_path, index_col=0)
        markdown_content.append("## Master Dataset (First 5 rows for context)")
        markdown_content.append(master_df.head().to_markdown())
        
        markdown_content.append("\n## Correlation Matrix (Key Features)")
        corr_cols = [
            'Avg_FX_Correlation', 'Destabilization_Score', 'ES_Realized_Vol_20D', 
            'ES_20D_Fwd_Return', 'VIX_Level', 'DXY_Abs_Return'
        ]
        available_cols = [c for c in corr_cols if c in master_df.columns]
        markdown_content.append(master_df[available_cols].corr().to_markdown())

    with open(final_report_path, "w") as f:
        f.write("\n".join(markdown_content))
    
    print(f"--- LLM Research Brief Created ---")
    print(f"Location: {final_report_path}")
    print("You can now upload or paste this file into your LLM of choice to generate the paper.")

if __name__ == "__main__":
    aggregate_for_llm()