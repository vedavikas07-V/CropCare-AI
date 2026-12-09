# CropCare AI — Streamlit Community Cloud

This folder is the deployment root. It contains the app, required runtime files, and trained crop checkpoint. Training photos, local diagnosis history, virtual environments, and the 46.8 MB feature-extractor file are excluded.

## Deploy

1. Push this folder's contents to a GitHub repository.
2. In Streamlit Community Cloud, create an app from that repository, choose `app.py` as the entrypoint, and use Python 3.12.
3. The app uses `requirements.txt`, `packages.txt`, and `.streamlit/config.toml` from this folder.

On first startup, it downloads the pinned ResNet18 ONNX feature extractor from the ONNX Model Zoo's Hugging Face mirror and verifies its SHA-256 before loading it. The source model is Apache-2.0 licensed. The host needs outbound access to Hugging Face for that first download.

Community Cloud deploys from GitHub and supports public or private repositories. It hibernates apps after 12 hours without traffic.

## Model scope and limits

The crop selector supports tomato, potato, bell pepper, corn, and rice. Disease screening is limited to the selected crop's trained labels. The model's 78.3% held-out accuracy is from a balanced public-image sample, not field validation; displayed scores are not calibrated probabilities.

Diagnosis history is scoped to each visitor's browser session and clears when the session ends. Training image sources and attribution are listed on the About page; the rice dataset requires CC BY 4.0 attribution.
