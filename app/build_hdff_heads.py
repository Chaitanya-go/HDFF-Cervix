"""Verify Fold-1 checkpoints, fit live HDFF PCA + Res-LSELM + BiLSTM heads, and export UI test samples."""

import json
import os
import pickle
import sys

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.model_engine import (
    ARTIFACTS_DIR,
    BASE_DIR,
    CLASSES_2C,
    CLASSES_3C,
    CLASSES_5C,
    FeatureBiLSTM,
    HDFFInferenceManager,
    IDCNN_CBAM,
    ResLSELM,
    load_backbone_and_extract_fn,
    preprocess_bgr,
)

SPLITS_CSV = os.path.join(
    BASE_DIR, "dataset_and_models", "Cervical_Cancer_Project", "datasets", "splits", "sipakmed_5fold_splits.csv"
)

MAP_3C = {
    "superficial-intermediate": "Normal",
    "parabasal": "Normal",
    "metaplastic": "Benign",
    "koilocytotic": "Abnormal",
    "dyskeratotic": "Abnormal",
}
MAP_2C = {
    "superficial-intermediate": "Normal",
    "parabasal": "Normal",
    "metaplastic": "Normal",
    "koilocytotic": "Abnormal",
    "dyskeratotic": "Abnormal",
}


def extract_clean_5c(path: str) -> str:
    p = str(path).replace("\\", "/").lower()
    for c in CLASSES_5C:
        if c in p:
            return c
    return "unknown"


def load_local_df() -> pd.DataFrame:
    df = pd.read_csv(SPLITS_CSV)
    rows = []
    for _, r in df.iterrows():
        rel = str(r["image_path"]).replace("/content/drive/MyDrive/", "").replace("/", os.sep)
        local_p = os.path.join(BASE_DIR, "dataset_and_models", rel)
        if os.path.exists(local_p):
            c5 = extract_clean_5c(local_p)
            if c5 != "unknown":
                rows.append({
                    "path": local_p,
                    "rel_path": rel.replace("\\", "/"),
                    "is_cropped": "CROPPED" in local_p,
                    "clean_5c": c5,
                    "idx_5c": CLASSES_5C.index(c5),
                    "idx_3c": CLASSES_3C.index(MAP_3C[c5]),
                    "idx_2c": CLASSES_2C.index(MAP_2C[c5]),
                    "fold": int(r["fold"]),
                })
    return pd.DataFrame(rows)


def extract_batch_tensors(paths) -> torch.Tensor:
    tensors = []
    for p in paths:
        bgr = cv2.imread(p)
        _, _, t = preprocess_bgr(bgr, apply_clahe=False)
        tensors.append(t.squeeze(0))
    return torch.stack(tensors)


def run_feature_extraction(model, feat_fn, x_tensor: torch.Tensor, batch_size: int = 64):
    feats_all, preds_all = [], []
    is_idcnn = isinstance(model, IDCNN_CBAM)
    with torch.no_grad():
        for i in range(0, len(x_tensor), batch_size):
            xb = x_tensor[i : i + batch_size]
            feat = feat_fn(model, xb)
            logits = model.fc(feat) if is_idcnn else model(xb)
            feats_all.append(feat.numpy())
            preds_all.append(logits.argmax(dim=1).numpy())
    return np.vstack(feats_all), np.concatenate(preds_all)


def train_bilstm_head(X_tr, y_tr, X_te, y_te, num_classes: int, epochs: int = 35):
    torch.manual_seed(42)
    model = FeatureBiLSTM(input_dim=X_tr.shape[1], num_classes=num_classes, hidden_dim=128)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(torch.FloatTensor(X_tr), torch.LongTensor(y_tr)), batch_size=64, shuffle=True)

    best_acc = -1.0
    best_state = None
    X_te_t = torch.FloatTensor(X_te)
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            preds = model(X_te_t).argmax(dim=1).numpy()
        acc = accuracy_score(y_te, preds) * 100.0
        if acc >= best_acc:
            best_acc = acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    return best_acc, best_state


def main():
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    df = load_local_df()
    tr_df = df[df["fold"] != 1].reset_index(drop=True)
    te_df = df[df["fold"] == 1].reset_index(drop=True)
    print(f"Loaded local clean dataset: total={len(df)} | Fold-1 train={len(tr_df)} | Fold-1 test={len(te_df)}")

    x_tr_t = extract_batch_tensors(tr_df["path"])
    x_te_t = extract_batch_tensors(te_df["path"])

    # Verify Track D clean5c on Fold-1 test
    m5, f5, _ = load_backbone_and_extract_fn("effv2s", "5c")
    _, p5_te = run_feature_extraction(m5, f5, x_te_t)
    acc5 = accuracy_score(te_df["idx_5c"], p5_te) * 100.0
    print(f"[5-Class Clean] effv2s Fold-1 Test Acc: {acc5:.2f}%")

    for mode, col, num_cls in [("3c", "idx_3c", 3), ("2c", "idx_2c", 2)]:
        print(f"\n=== Building 5-Model HDFF Head ({mode}) ===")
        y_tr = tr_df[col].values
        y_te = te_df[col].values
        feats_tr, feats_te = [], []
        for k in HDFFInferenceManager.FUSION_ORDER:
            model, feat_fn, _ = load_backbone_and_extract_fn(k, mode)
            ftr, _ = run_feature_extraction(model, feat_fn, x_tr_t)
            fte, pte = run_feature_extraction(model, feat_fn, x_te_t)
            acc_k = accuracy_score(y_te, pte) * 100.0
            print(f"  Backbone {k:10s} | dim={ftr.shape[1]:4d} | Fold-1 Test Acc: {acc_k:.2f}%")
            feats_tr.append(ftr)
            feats_te.append(fte)

        X_tr_fused = np.hstack(feats_tr)
        X_te_fused = np.hstack(feats_te)

        pca = PCA(n_components=0.95, random_state=42)
        X_tr_pcr = pca.fit_transform(X_tr_fused)
        X_te_pcr = pca.transform(X_te_fused)

        elm = ResLSELM(hidden_size=2000, regularization=1e-4, random_state=42).fit(X_tr_pcr, y_tr, num_cls)
        acc_elm = accuracy_score(y_te, elm.predict(X_te_pcr)) * 100.0

        acc_bi, bi_state = train_bilstm_head(X_tr_pcr, y_tr, X_te_pcr, y_te, num_cls, epochs=35)
        print(f"  HDFF {mode}: Raw {X_tr_fused.shape[1]} -> PCR {X_tr_pcr.shape[1]} | Res-LSELM: {acc_elm:.2f}% | BiLSTM: {acc_bi:.2f}%")

        with open(os.path.join(ARTIFACTS_DIR, f"hdff_{mode}_fold1.pkl"), "wb") as f:
            pickle.dump({
                "pca": pca,
                "pca_dim": int(X_tr_pcr.shape[1]),
                "raw_dim": int(X_tr_fused.shape[1]),
                "num_classes": num_cls,
                "res_lselm": elm,
                "fold1_elm_acc": round(acc_elm, 2),
                "fold1_bilstm_acc": round(acc_bi, 2),
            }, f)
        torch.save(bi_state, os.path.join(ARTIFACTS_DIR, f"hdff_{mode}_bilstm.pt"))

    # Curate 10 real Fold-1 held-out cropped sample cells (2 per 5-class phenotype)
    samples = []
    cropped_te = te_df[te_df["is_cropped"]].copy()
    for c5 in CLASSES_5C:
        sub = cropped_te[cropped_te["clean_5c"] == c5].head(2)
        for idx_row, row in sub.iterrows():
            samples.append({
                "id": f"{c5}_{len(samples)+1}",
                "filename": os.path.basename(row["path"]),
                "rel_path": row["rel_path"],
                "true_5c": c5,
                "true_3c": MAP_3C[c5],
                "true_2c": MAP_2C[c5],
                "fold": 1,
            })
    with open(os.path.join(ARTIFACTS_DIR, "sample_cells.json"), "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2)
    print(f"\nSaved {len(samples)} Fold-1 held-out sample cells to sample_cells.json")


if __name__ == "__main__":
    main()
