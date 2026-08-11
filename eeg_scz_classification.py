"""
================================================================================
EEG-based Schizophrenia (SCZ) vs Healthy Control (HC) Classification
Recreation of the classical-ML (Random Forest) pipeline described in:

Alves et al. 2023, "Analysis of functional connectivity using machine
learning and deep learning in different data modalities from individuals
with schizophrenia", J. Neural Eng. 20 056025.

This script recreates the EEG side of the workflow ONLY (not the fMRI side,
and not the deep-learning models CNN/LSTM -- those are separate models the
paper also tested). It follows these stages:

  1. Load EEG data (16 channels, 128 Hz, 1-minute resting state)
  2. Extract per-channel time-series features: spectral entropy,
     Hjorth mobility & complexity, Lempel-Ziv complexity
  3. Build a 16x16 connectivity matrix per subject using normalized
     Transfer Entropy (TE) between every pair of channels
  4. Build a graph from that connectivity matrix and compute complex
     network measures (diameter, centrality, transitivity, density, etc.)
  5. Assemble 3 candidate feature tables:
       (A) flattened connectivity matrix
       (B) complex network measures
       (C) EEG time-series measures + complex network measures combined
  6. Train/test split (75/25), standardize features
  7. Grid-search a Random Forest under 10-fold stratified CV
  8. Evaluate on the held-out test set (AUC, accuracy, recall, precision)
  9. Interpret the trained model with SHAP

The paper does not describe an explicit artifact-removal step for the EEG
dataset (it re-uses data preprocessed in an earlier study), so no filtering/
ICA step is included here either. If you are working with raw clinical EEG,
you should add standard preprocessing (bandpass filter, notch filter,
ICA-based artifact removal, e.g. via MNE-Python) before feature extraction.
================================================================================
"""
import logging

logging.basicConfig(
    filename="random_forest_log.txt",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

import warnings
warnings.filterwarnings("ignore")

import os
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
import antropy as ant
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score, precision_score

import shap

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

CHANNELS = ["F3", "F4", "F7", "F8", "T3", "C3", "Cz", "C4",
            "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2"]
FS = 128            # sampling frequency (Hz), per the paper
DURATION_SEC = 60   # 1-minute recordings, per the paper
N_SAMPLES = FS * DURATION_SEC


# ==============================================================================
# STEP 1: LOAD REAL EEG DATA
# ==============================================================================
def load_eea_file(filepath, num_channels=16):
    """
    Reads the .eea file and forces it into a (channels, samples) 2D array.
    """
    try:
        data = np.loadtxt(filepath)
        # If the data loaded as a flat 1D array, reshape it
        if data.ndim == 1:
            data = data.reshape(num_channels, -1)
        # If it's 2D but the dimensions are flipped (samples, channels)
        elif data.ndim == 2 and data.shape[0] > data.shape[1]:
            data = data.T
        return data
    except ValueError:
        # Fallback for raw binary files
        data = np.fromfile(filepath, dtype=np.float32)
        return data.reshape(num_channels, -1)


def load_real_eeg_dataset(data_dir="dataset"):
    """
    Reads .eea files from 'norm' and 'sch' folders and returns them as a 
    dictionary of NumPy arrays.
    """
    eeg_data = {}
    labels = {}
    subject_id = 0
    
    base_path = Path(data_dir)
    
    # Map folders to their respective binary labels
    directories = [
        ("norm", 0),  # Healthy Control = 0
        ("sch", 1)    # Schizophrenia = 1
    ]
    
    for folder_name, label in directories:
        folder_path = base_path / folder_name
        
        if not folder_path.exists():
            print(f"Warning: Directory {folder_path} not found. Skipping...")
            continue
            
        # Process every .eea file in the directory
        for file_path in folder_path.glob("*.eea"):
            # Load the raw signal and ensure correct shape
            data = load_eea_file(file_path, num_channels=len(CHANNELS))
            
            # Store and label
            sid = f"{folder_name.upper()}_{subject_id:03d}"
            eeg_data[sid] = data
            labels[sid] = label
            
            subject_id += 1
            
    return eeg_data, labels


# ==============================================================================
# STEP 2: EEG TIME-SERIES FEATURES (per channel)
# ==============================================================================
def extract_eeg_timeseries_features(signal, fs=FS):
    """
    Computes the three EEG measures used in the paper:
      - spectral entropy: uncertainty/disorder in the frequency spectrum
      - Hjorth mobility & complexity: signal's mean frequency and
        deviation from a pure sine wave
      - Lempel-Ziv complexity: how repetitive vs. random the signal pattern is
    """
    spec_ent = ant.spectral_entropy(signal, sf=fs, method="fft", normalize=True)
    mobility, complexity = ant.hjorth_params(signal)
    binary_seq = (signal > np.median(signal)).astype(int)
    lzc = ant.lziv_complexity(binary_seq, normalize=True)
    return {
        "spectral_entropy": spec_ent,
        "hjorth_mobility": mobility,
        "hjorth_complexity": complexity,
        "lempel_ziv_complexity": lzc,
    }


def build_timeseries_feature_table(eeg_data):
    """One row per subject; one column per (channel, measure) pair."""
    rows = {}
    for sid, data in eeg_data.items():
        row = {}
        for ch_idx, ch_name in enumerate(CHANNELS):
            feats = extract_eeg_timeseries_features(data[ch_idx])
            for feat_name, val in feats.items():
                row[f"{ch_name}_{feat_name}"] = val
        rows[sid] = row
    return pd.DataFrame.from_dict(rows, orient="index")


# ==============================================================================
# STEP 3: TRANSFER-ENTROPY CONNECTIVITY MATRIX
# ==============================================================================
def _discretize(x, n_bins=4):
    """Equal-frequency (quantile) binning, needed for the histogram-based TE estimator."""
    edges = np.quantile(x, np.linspace(0, 1, n_bins + 1))
    edges[0] -= 1e-9
    edges[-1] += 1e-9
    return np.digitize(x, edges) - 1


def _joint_prob_fast(arrs, n_bins):
    """
    Fast joint-probability estimate via integer encoding + bincount,
    equivalent to (but much faster than) building a dict of tuple counts.
    Each array in `arrs` must contain integers in [0, n_bins-1].
    Returns a dict keyed by the tuple of bin indices -> probability.
    """
    k = len(arrs)
    n = len(arrs[0])
    codes = np.zeros(n, dtype=np.int64)
    for a in arrs:
        codes = codes * n_bins + a
    counts = np.bincount(codes, minlength=n_bins ** k)
    total = counts.sum()
    nonzero = np.nonzero(counts)[0]
    probs = {}
    for code in nonzero:
        c = int(code)
        idx = []
        for _ in range(k):
            idx.append(c % n_bins)
            c //= n_bins
        idx.reverse()
        probs[tuple(idx)] = counts[code] / total
    return probs


def transfer_entropy(x, y, lag=1, n_bins=4):
    """
    TE(X -> Y): how much knowing X's past reduces uncertainty about Y's
    future, beyond what Y's own past already explains. Non-linear,
    directional -- this is why the paper prefers it over plain correlation.
    Estimated with a plug-in histogram estimator (vectorized via bincount
    over integer-encoded bins for speed).
    """
    xd, yd = _discretize(x, n_bins), _discretize(y, n_bins)
    y_future, y_past, x_past = yd[lag:], yd[:-lag], xd[:-lag]

    p_yf_yp_xp = _joint_prob_fast([y_future, y_past, x_past], n_bins)
    p_yp_xp = _joint_prob_fast([y_past, x_past], n_bins)
    p_yf_yp = _joint_prob_fast([y_future, y_past], n_bins)
    p_yp = _joint_prob_fast([y_past], n_bins)

    te = 0.0
    for (yf, yp, xp), p_xyz in p_yf_yp_xp.items():
        p_xy = p_yp_xp.get((yp, xp), 1e-12)
        p_yz = p_yf_yp.get((yf, yp), 1e-12)
        p_y = p_yp.get((yp,), 1e-12)
        num = p_xyz * p_y
        den = p_xy * p_yz
        if num > 0 and den > 0:
            te += p_xyz * np.log2(num / den)
    return max(te, 0.0)


def normalized_transfer_entropy(x, y, lag=1, n_bins=4):
    """Normalizes TE(X->Y) by H(Y_future) so values are comparable across pairs/subjects."""
    te = transfer_entropy(x, y, lag, n_bins)
    yd = _discretize(y, n_bins)
    _, counts = np.unique(yd[lag:], return_counts=True)
    p = counts / counts.sum()
    h_y = -np.sum(p * np.log2(p + 1e-12))
    return te / h_y if h_y > 0 else 0.0


def build_connectivity_matrix(subject_data, threshold=0.5):
    """
    Computes the 16x16 normalized-TE connectivity matrix for one subject,
    then min-max normalizes and thresholds it at 0.5, per the paper
    ("a min-max normalization and then a thresholding process were
    performed with a value of 0.5 since these measures deal best with
    binary values").
    """
    n_ch = subject_data.shape[0]
    mat = np.zeros((n_ch, n_ch))
    for i in range(n_ch):
        for j in range(n_ch):
            if i != j:
                mat[i, j] = normalized_transfer_entropy(subject_data[i], subject_data[j])

    # min-max normalize to [0, 1]
    if mat.max() > mat.min():
        mat = (mat - mat.min()) / (mat.max() - mat.min())
    # threshold to binarize weak/strong connections
    mat = (mat >= threshold).astype(float)
    return mat


def build_all_connectivity_matrices(eeg_data):
    return {sid: build_connectivity_matrix(data) for sid, data in eeg_data.items()}


def flatten_connectivity_matrices(matrices):
    """One row per subject; one column per (i,j) electrode pair (off-diagonal)."""
    rows = {}
    n_ch = len(CHANNELS)
    pair_names = [f"{CHANNELS[i]}-{CHANNELS[j]}"
                  for i in range(n_ch) for j in range(n_ch) if i != j]
    for sid, mat in matrices.items():
        vals = [mat[i, j] for i in range(n_ch) for j in range(n_ch) if i != j]
        rows[sid] = dict(zip(pair_names, vals))
    return pd.DataFrame.from_dict(rows, orient="index")


# ==============================================================================
# STEP 4: COMPLEX NETWORK (GRAPH) MEASURES
# ==============================================================================
def compute_network_measures(mat):
    """
    Builds a directed graph from the connectivity matrix and computes the
    complex-network measures highlighted in the paper (diameter was the
    single most informative one across both fMRI and EEG data).
    """
    G = nx.from_numpy_array(mat, create_using=nx.DiGraph)
    UG = G.to_undirected()

    measures = {}
    measures["density"] = nx.density(G)
    measures["mean_degree"] = np.mean([d for _, d in UG.degree()])
    measures["transitivity"] = nx.transitivity(UG)

    try:
        measures["assortativity"] = nx.degree_assortativity_coefficient(UG)
    except Exception:
        measures["assortativity"] = 0.0

    if nx.is_connected(UG) and UG.number_of_edges() > 0:
        measures["diameter"] = nx.diameter(UG)
        measures["avg_shortest_path_length"] = nx.average_shortest_path_length(UG)
        measures["efficiency"] = nx.global_efficiency(UG)
    else:
        # disconnected graphs (common after thresholding): use the largest component
        largest_cc = max(nx.connected_components(UG), key=len)
        sub = UG.subgraph(largest_cc)
        measures["diameter"] = nx.diameter(sub) if sub.number_of_nodes() > 1 else 0
        measures["avg_shortest_path_length"] = (
            nx.average_shortest_path_length(sub) if sub.number_of_nodes() > 1 else 0
        )
        measures["efficiency"] = nx.global_efficiency(UG)

    bc = nx.betweenness_centrality(UG, weight="weight")
    cc = nx.closeness_centrality(UG)
    ec = nx.eigenvector_centrality(UG, max_iter=1000) if UG.number_of_edges() > 0 else {n: 0 for n in UG}
    knn = nx.average_neighbor_degree(UG)

    measures["mean_betweenness_centrality"] = np.mean(list(bc.values()))
    measures["mean_closeness_centrality"] = np.mean(list(cc.values()))
    measures["mean_eigenvector_centrality"] = np.mean(list(ec.values()))
    measures["mean_knn"] = np.mean(list(knn.values()))

    degrees = np.array([d for _, d in UG.degree()])
    measures["second_moment_degree"] = np.mean(degrees ** 2)
    p = degrees / degrees.sum() if degrees.sum() > 0 else degrees
    p = p[p > 0]
    measures["entropy_degree_distribution"] = -np.sum(p * np.log2(p)) if len(p) > 0 else 0.0

    try:
        measures["k_core"] = max(nx.core_number(UG).values())
    except Exception:
        measures["k_core"] = 0

    # community detection (largest community's internal avg path length)
    try:
        communities = nx.community.greedy_modularity_communities(UG)
        largest_comm = max(communities, key=len)
        sub = UG.subgraph(largest_comm)
        measures["AFC_largest_community_avg_path_length"] = (
            nx.average_shortest_path_length(sub) if sub.number_of_nodes() > 1 else 0
        )
    except Exception:
        measures["AFC_largest_community_avg_path_length"] = 0.0

    return measures


def build_network_feature_table(matrices):
    rows = {sid: compute_network_measures(mat) for sid, mat in matrices.items()}
    return pd.DataFrame.from_dict(rows, orient="index")


# ==============================================================================
# STEP 5: ASSEMBLE FEATURE TABLES
# ==============================================================================
def assemble_feature_tables(eeg_data):
    print("Extracting EEG time-series features (spectral entropy, Hjorth, Lempel-Ziv)...")
    ts_features = build_timeseries_feature_table(eeg_data)

    print("Building TE-based connectivity matrices (this is the slow step)...")
    matrices = build_all_connectivity_matrices(eeg_data)
    conn_features = flatten_connectivity_matrices(matrices)

    print("Computing complex network measures...")
    net_features = build_network_feature_table(matrices)

    combined_features = pd.concat([ts_features, net_features], axis=1)

    return {
        "connectivity_matrix": conn_features,
        "complex_network": net_features,
        "eeg_measures_plus_network": combined_features,
    }


# ==============================================================================
# STEP 6-8: TRAIN / TUNE / EVALUATE RANDOM FOREST
# ==============================================================================
# Practical default grid (72 combos x 10 folds = 720 fits per feature set) --
# runs in a few minutes on the synthetic demo data. The paper's own grid was
# larger (see FULL_PAPER_PARAM_GRID below); swap it in for a real dataset if
# you have the compute budget to spare.
PARAM_GRID = {
    "max_depth": [5, 10, 20],
    "max_features": [3, 5, 10],
    "min_samples_leaf": [1, 2],
    "min_samples_split": [2, 10],
    "n_estimators": [100, 200],
}

# The exact grid used in the paper (appendix C) -- much larger search space.
FULL_PAPER_PARAM_GRID = {
    "max_depth": [1, 2, 5, 10, 20, 80],
    "max_features": [2, 3, 5, 10],
    "min_samples_leaf": [1, 2, 3, 4, 5],
    "min_samples_split": [1, 2, 8, 10, 12, 20],
    "n_estimators": [1, 2, 3, 5, 10, 30, 50, 100, 200, 300, 500],
}


def train_and_evaluate_rf(X, y, feature_set_name, param_grid=None, cv_folds=10):
    """
    Full modeling step for one feature set:
      - 75/25 stratified train/test split
      - standardize features (fit on train only)
      - grid search RF hyperparameters under stratified k-fold CV
      - refit best model on full training set
      - evaluate once on the held-out test set
    """
    param_grid = param_grid or PARAM_GRID

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    logger.info(f"Starting Random Forest classification for feature set: {feature_set_name}")
    logger.info(f"Feature set shape: {X.shape}")
    logger.info(f"Cross-validation folds: {cv_folds}")

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    grid = GridSearchCV(
        RandomForestClassifier(random_state=RANDOM_STATE),
        param_grid=param_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
    )
    logger.info(f"Training samples: {X_train.shape}")
    logger.info(f"Test samples: {X_test.shape}")

    grid.fit(X_train_scaled, y_train)
    best_rf = grid.best_estimator_

    logger.info(f"Best parameters: {grid.best_params_}")
    logger.info(f"Best cross-validation ROC-AUC: {grid.best_score_:.4f}")

    y_pred = best_rf.predict(X_test_scaled)
    y_proba = best_rf.predict_proba(X_test_scaled)[:, 1]

    from sklearn.metrics import classification_report, confusion_matrix
    cm = confusion_matrix(y_test, y_pred)

    logger.info(f"Confusion Matrix:\n{cm}")

    report = classification_report(
        y_test,
        y_pred,
        target_names=["Normal", "Schizophrenia"]
    )

    logger.info(f"Classification Report:\n{report}")

    report_filename = f"classification_report_{feature_set_name}.txt"
    with open(report_filename, "w") as f:
        f.write(report)

    logger.info(f"Classification report saved to: {report_filename}")

    results = {
        "feature_set": feature_set_name,
        "best_params": grid.best_params_,
        "test_auc": roc_auc_score(y_test, y_proba),
        "test_accuracy": accuracy_score(y_test, y_pred),
        "test_recall": recall_score(y_test, y_pred),
        "test_precision": precision_score(y_test, y_pred),
    }
    logger.info("Evaluation completed.")
    logger.info(f"AUC: {results['test_auc']:.4f}")
    logger.info(f"Accuracy: {results['test_accuracy']:.4f}")
    logger.info(f"Precision: {results['test_precision']:.4f}")
    logger.info(f"Recall: {results['test_recall']:.4f}")

    return best_rf, scaler, X_train_scaled, X_test_scaled, y_train, y_test, results


# ==============================================================================
# STEP 9: SHAP INTERPRETATION
# ==============================================================================
def explain_with_shap(model, X_train_scaled, feature_names, out_path, top_n=15):
    """Computes SHAP values and saves a summary (beeswarm) plot of feature importance."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_train_scaled)

    # Depending on the SHAP version, a binary-classifier RF returns either:
    #   - a list of two (n_samples, n_features) arrays, one per class, or
    #   - a single (n_samples, n_features, n_classes) array.
    # Either way we want the SCZ (class 1) values.
    if isinstance(shap_values, list):
        sv = shap_values[1]
    elif shap_values.ndim == 3:
        sv = shap_values[:, :, 1]
    else:
        sv = shap_values

    plt.figure()
    shap.summary_plot(
        sv, X_train_scaled, feature_names=feature_names,
        show=False, max_display=top_n
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"SHAP summary plot saved to: {out_path}")


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================
def main():
    print("=" * 80)
    print("STEP 1: Loading real EEG dataset from 'dataset' directory")
    print("=" * 80)
    
    # Ensure this matches your actual directory name
    eeg_data, labels_dict = load_real_eeg_dataset("dataset") 
    subject_ids = list(eeg_data.keys())
    
    if len(subject_ids) == 0:
        print("Error: No data loaded. Please double check the 'dataset' path.")
        return
        
    y_all = pd.Series({sid: labels_dict[sid] for sid in subject_ids})
    print(f"Loaded {len(subject_ids)} subjects "
          f"({sum(y_all == 0)} HC/Norm, {sum(y_all == 1)} SCZ)\n")
    logger.info(f"Loaded {len(subject_ids)} subjects")
    logger.info(f"Class distribution: {sum(y_all == 0)} HC/Norm, {sum(y_all == 1)} SCZ")

    print("=" * 80)
    print("STEPS 2-5: Feature extraction (time-series, connectivity, network)")
    print("=" * 80)
    feature_tables = assemble_feature_tables(eeg_data)
    logger.info("Feature extraction completed")
    for feature_set_name, feature_table in feature_tables.items():
        logger.info(
            f"Feature set '{feature_set_name}': "
            f"{feature_table.shape[0]} subjects, {feature_table.shape[1]} features"
        )
    print()

    print("=" * 80)
    print("STEPS 6-8: Train + grid-search + evaluate Random Forest per feature set")
    print("=" * 80)
    all_results = []
    trained_models = {}

    for name, table in feature_tables.items():
        table = table.loc[subject_ids]  # ensure consistent row order with labels
        y = y_all.loc[subject_ids].values

        print(f"\n--- Feature set: {name} ({table.shape[1]} features) ---")
        model, scaler, X_train_s, X_test_s, y_train, y_test, results = train_and_evaluate_rf(
            table.values, y, name
        )
        all_results.append(results)
        trained_models[name] = {
            "model": model, "scaler": scaler,
            "X_train_scaled": X_train_s, "feature_names": table.columns.tolist(),
        }
        print(f"Best params: {results['best_params']}")
        print(f"Test AUC={results['test_auc']:.3f} | "
              f"Accuracy={results['test_accuracy']:.3f} | "
              f"Recall={results['test_recall']:.3f} | "
              f"Precision={results['test_precision']:.3f}")
        logger.info(
            f"Completed feature set '{name}': "
            f"AUC={results['test_auc']:.4f}, "
            f"Accuracy={results['test_accuracy']:.4f}, "
            f"Recall={results['test_recall']:.4f}, "
            f"Precision={results['test_precision']:.4f}"
        )

    print("\n" + "=" * 80)
    print("SUMMARY TABLE (compare to Table 2 in the paper)")
    print("=" * 80)
    summary_df = pd.DataFrame(all_results)[
        ["feature_set", "test_auc", "test_accuracy", "test_recall", "test_precision"]
    ]
    print(summary_df.to_string(index=False))

    print("\n" + "=" * 80)
    print("STEP 9: SHAP interpretation of the best-performing feature set")
    print("=" * 80)
    best_name = summary_df.sort_values("test_auc", ascending=False).iloc[0]["feature_set"]
    print(f"Explaining model trained on: {best_name}")
    logger.info(f"Best-performing feature set by test AUC: {best_name}")
    best_bundle = trained_models[best_name]

    # Optional: ensure output directory exists
    os.makedirs("/scz_classification/outputs", exist_ok=True)
    
    explain_with_shap(
        best_bundle["model"], best_bundle["X_train_scaled"],
        best_bundle["feature_names"], out_path="/scz_classification/outputs/shap_summary.png",
    )
    logger.info("SHAP analysis completed")
    logger.info("SHAP summary plot saved to: /scz_classification/outputs/shap_summary.png")

    summary_df.to_csv("/scz_classification/outputs/results_summary.csv", index=False)
    logger.info("Results summary saved to: /scz_classification/outputs/results_summary.csv")
    print("\nResults summary saved to: /scz_classification/outputs/results_summary.csv")


if __name__ == "__main__":
    main()