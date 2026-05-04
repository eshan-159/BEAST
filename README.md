# BEAST: Behavioral Encoder with Anomaly Scoring using Temporal Signatures

BEAST is an end-to-end, multi-modal Variational Autoencoder (VAE) designed to detect anomalous user sessions. It models user behavior by encoding and fusing multiple modalities—device fingerprints, geolocation, temporal properties, and sequential actions—and scores anomalies using a robust tri-partite scoring system.

## 🚀 Key Features

* **Multi-Modal Feature Extraction:** Transforms high-dimensional categorical, temporal, and spatial features into rich embeddings.
  * *Device:* Hardware, browser, and network properties.
  * *Geo-Identity:* Latitude, longitude, and country dynamics.
  * *Temporal:* Circular encoding of time, day-of-week, and inter-arrival intervals.
  * *Behavioral Context:* Action sequences encoded via a multi-head Transformer encoder.
* **Cross-Modal Attention Fusion:** Intelligently weighs each modality to form a cohesive latent representation.
* **Tri-Partite Anomaly Scoring:**
  * **Reconstruction Loss:** Captures unpredictable deviations in session features.
  * **Mahalanobis Distance (Latent Space):** Compares session latents against user-specific historical profiles.
  * **Impossibility Score:** Enforces physical constraints (e.g., catches 'impossible travel').

## 🧠 System Architecture
![BEAST Architecture](outputs/arc.png)

## 📋 Requirements
The system runs in a Jupyter/Colab environment and relies on standard data science and deep learning libraries.

* `torch` >= 2.0.0
* `numpy`
* `pandas`
* `scikit-learn`
* `matplotlib`
* `seaborn`
* `pyarrow`

To install the required dependencies:
```bash
pip install torch numpy pandas scikit-learn matplotlib seaborn pyarrow
```

## 📊 Results & Evaluation

The implementation achieves highly accurate anomaly detection logic, successfully isolating disparate attack vectors like credential stuffing, impossible travel, and abnormal time bindings. 

### Performance Metrics (ROC & Precision-Recall)
The composite score fuses Reconstruction, Mahalanobis, and Impossibility scores to achieve state-of-the-art AUROC and AP curves.
![ROC PR Curves](outputs/roc_pr_curves.png)

### Latent Space Representation (t-SNE)
Clear separation between normal user sessions and distinct anomaly types in the continuous latent space.
![Latent Space](outputs/latent_space_tsne.png)

### Attention Weights Analysis
The dynamic cross-modal attention mechanism automatically shifts its focus to anomalous input streams, distinguishing between standard behavior and targeted attack vectors.
![Attention Weights](outputs/attention_weights.png)

### Anomaly Breakdown & Scoring Distributions
![Anomaly Type Breakdown](outputs/anomaly_type_breakdown.png)
![Score Distributions](outputs/score_distributions.png)

### Classification Status & Impossible Travel
Robust boundary decision making and a physically grounded haversine validation engine seamlessly spot velocity/geometry violations.
![Confusion Matrix & Thresholding](outputs/confusion_matrix.png)
![Impossible Travel](outputs/impossible_travel.png)

## 💻 Usage

Run the self-contained notebook `beast.ipynb` to execute the full pipeline locally:
1. **Gen-AI Data Simulation:** Simulates millions of realistic telemetry actions.
2. **Multi-Modal VAE Training:** Fits and anneals the latent autoencoder.
3. **User Profile Engine:** Calibrates Gaussian user-distributions for Mahalanobis distances.
4. **Scoring Engine:** Extracts anomalies globally and locally.

Simply execute all cells continuously.

## 🤝 Contribution
If you find this repository useful, feel free to give it a ⭐️ or submit a PR!
