# RoadAI ? AI-Based Road Network Extraction

Research demonstration for road extraction from satellite imagery.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deployment

Deploy this repository using Streamlit Community Cloud.
Set the main file path to `app.py` and use Python 3.11.

## Required model and research assets

- `checkpoints/best_model_transfer_exp2.pt`
- `research_artifacts_v1/live_edge_scoring_v1/reconstructed_entropy_edge_scorer_v1.joblib`
- Required JSON and CSV files under `research_artifacts_v1`

Large `.npy` arrays and local backups are excluded from Git.

## Research limitations

The live edge scorer is a reconstructed entropy-based experimental prototype.
Review flags do not automatically delete graph edges. The current Las Vegas
zero-shot pilot did not produce predicted road pixels.
