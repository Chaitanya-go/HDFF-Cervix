"""Unified PyTorch + HDFF inference engine for HDFF-Cervix Screening UI."""

import os
import pickle
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
from sklearn.decomposition import PCA

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_DIR = os.path.join(
    BASE_DIR, "dataset_and_models", "Cervical_Cancer_Project", "models", "checkpoints"
)
ARTIFACTS_DIR = os.path.join(BASE_DIR, "app", "artifacts")

CLASSES_5C = [
    "dyskeratotic",
    "koilocytotic",
    "metaplastic",
    "parabasal",
    "superficial-intermediate",
]
CLASSES_5C_LABELS = {
    "dyskeratotic": "Dyskeratotic (Abnormal - High-Grade Nuclear Atypia)",
    "koilocytotic": "Koilocytotic (Abnormal - HPV Halo / LSIL)",
    "metaplastic": "Metaplastic (Benign Reactive Epithelium)",
    "parabasal": "Parabasal (Normal Deep Squamous)",
    "superficial-intermediate": "Superficial-Intermediate (Normal Mature Squamous)",
}
CLASSES_3C = ["Normal", "Benign", "Abnormal"]
CLASSES_2C = ["Normal", "Abnormal"]

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# =============================================================================
# Custom IDCNN + CBAM (Exact Architecture Matching Colab Checkpoints)
# =============================================================================
class ChannelAttention(nn.Module):
    def __init__(self, in_planes: int, ratio: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x)))


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))


class CBAM(nn.Module):
    def __init__(self, in_planes: int, ratio: int = 16, kernel_size: int = 7):
        super().__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x


class InceptionDilatedBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        branch_ch = out_channels // 4
        self.b1 = nn.Sequential(
            nn.Conv2d(in_channels, branch_ch, 1, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.ReLU(inplace=True),
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(in_channels, branch_ch, 3, padding=1, dilation=1, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.ReLU(inplace=True),
        )
        self.b3 = nn.Sequential(
            nn.Conv2d(in_channels, branch_ch, 3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.ReLU(inplace=True),
        )
        self.b4 = nn.Sequential(
            nn.Conv2d(in_channels, branch_ch, 3, padding=3, dilation=3, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.ReLU(inplace=True),
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(branch_ch * 4, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.cbam = CBAM(out_channels)
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        res = self.shortcut(x)
        out = torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)
        out = self.cbam(self.fusion(out))
        return self.relu(out + res)


class IDCNN_CBAM(nn.Module):
    def __init__(self, num_classes: int = 3, feature_dim: int = 512):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.stage1 = InceptionDilatedBlock(64, 64)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.stage2 = InceptionDilatedBlock(64, 128)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.stage3 = InceptionDilatedBlock(128, 256)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.stage4 = InceptionDilatedBlock(256, feature_dim)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(feature_dim, num_classes)

    def forward_features(self, x):
        x = self.stem(x)
        x = self.pool1(self.stage1(x))
        x = self.pool2(self.stage2(x))
        x = self.pool3(self.stage3(x))
        x = self.stage4(x)
        return torch.flatten(self.global_pool(x), 1)

    def forward(self, x):
        feats = self.forward_features(x)
        return self.fc(self.dropout(feats))


# =============================================================================
# Analytical & Sequence Classifiers (Res-LSELM + FeatureBiLSTM)
# =============================================================================
class ResLSELM:
    def __init__(self, hidden_size: int = 2000, regularization: float = 1e-4, random_state: int = 42):
        self.hidden_size = hidden_size
        self.C = regularization
        self.random_state = random_state
        self.W = None
        self.b = None
        self.beta = None

    def fit(self, X: np.ndarray, y: np.ndarray, num_classes: int):
        np.random.seed(self.random_state)
        self.W = np.random.randn(X.shape[1], self.hidden_size) * 0.1
        self.b = np.random.randn(self.hidden_size) * 0.1
        H = np.maximum(0.0, np.dot(X, self.W) + self.b)
        H_res = np.hstack([H, X])
        Y_onehot = np.eye(num_classes)[y]
        I = np.eye(H_res.shape[1])
        H_T_H = np.dot(H_res.T, H_res)
        try:
            self.beta = np.linalg.solve(H_T_H + self.C * I, np.dot(H_res.T, Y_onehot))
        except np.linalg.LinAlgError:
            self.beta = np.linalg.pinv(H_T_H + self.C * I).dot(H_res.T).dot(Y_onehot)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        H = np.maximum(0.0, np.dot(X, self.W) + self.b)
        H_res = np.hstack([H, X])
        logits = np.dot(H_res, self.beta)
        # Res-LSELM regresses directly onto one-hot [0, 1] targets; clip non-negative
        # responses and normalize, falling back to softmax only if all entries <= 0.
        clipped = np.clip(logits, 0.0, None)
        row_sums = np.sum(clipped, axis=1, keepdims=True)
        probs = np.where(row_sums > 1e-8, clipped / np.maximum(row_sums, 1e-8), 0.0)
        fallback = row_sums[:, 0] <= 1e-8
        if np.any(fallback):
            exp_l = np.exp(logits[fallback] - np.max(logits[fallback], axis=1, keepdims=True))
            probs[fallback] = exp_l / np.sum(exp_l, axis=1, keepdims=True)
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)


class FeatureBiLSTM(nn.Module):
    def __init__(self, input_dim: int, num_classes: int = 3, hidden_dim: int = 128):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        out, _ = self.lstm(x)
        return self.fc(self.dropout(out[:, -1, :]))


# =============================================================================
# Preprocessing & Grad-CAM
# =============================================================================
def preprocess_bgr(img_bgr: np.ndarray, apply_clahe: bool = False) -> Tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Returns (resized_rgb_uint8, clahe_rgb_uint8, normalized_tensor_1x3x128x128)."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA)

    # Compute LAB-channel CLAHE visualization cleanly for inspection
    lab = cv2.cvtColor(resized, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    clahe_rgb = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2RGB)

    model_input = clahe_rgb if apply_clahe else resized
    arr = (model_input.astype(np.float32) / 255.0 - MEAN) / STD
    tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)
    return resized, clahe_rgb, tensor


def compute_gradcam(model: nn.Module, target_layer: nn.Module, tensor: torch.Tensor, target_class: int) -> np.ndarray:
    """Computes Grad-CAM saliency map (128x128 float in [0,1])."""
    activations = []
    gradients = []

    def fwd_hook(_m, _inp, out):
        activations.append(out.detach())

    def bwd_hook(_m, _grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)
    try:
        model.zero_grad()
        inp = tensor.clone().detach().requires_grad_(True)
        logits = model(inp)
        score = logits[0, target_class]
        score.backward()
        act = activations[0][0]
        grad = gradients[0][0]
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()
        cam = cv2.resize(cam, (128, 128), interpolation=cv2.INTER_CUBIC)
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)
        return cam
    finally:
        h1.remove()
        h2.remove()


def overlay_heatmap(rgb_128: np.ndarray, cam_128: np.ndarray) -> np.ndarray:
    heat = cv2.applyColorMap((cam_128 * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(rgb_128, 0.55, heat_rgb, 0.45, 0)
    return blended


# =============================================================================
# Model Loaders (Exact Architecture Matching Per Checkpoint)
# =============================================================================
def _load_sd(path: str):
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    return sd


def load_backbone_and_extract_fn(backbone_key: str, mode: str) -> Tuple[nn.Module, callable, nn.Module]:
    """Loads exact Fold-1 checkpoint for mode in {'3c', '2c', '5c'} -> (model, feat_fn, cam_layer)."""
    if mode == "3c":
        num_cls = 3
        files = {
            "idcnn": "custom_idcnn_cbam_3class_fold1_best.pth",
            "effb0": "efficientnet_b0_3class_fold1_best.pth",
            "densenet": "densenet121_3class_fold1_best.pth",
            "mobilenet": "mobilenetv2_3class_fold1_best.pth",
            "shufflenet": "shufflenetv2_3class_fold1_best.pth",
        }
    elif mode == "2c":
        num_cls = 2
        files = {
            "idcnn": "idcnn_2c_fold1_best.pth",
            "effb0": "effb0_2c_fold1_best.pth",
            "densenet": "densenet121_2c_fold1_best.pth",
            "mobilenet": "mobilenetv2_2c_fold1_best.pth",
            "shufflenet": "shufflenetv2_2c_fold1_best.pth",
        }
    elif mode == "5c":
        num_cls = 5
        files = {"effv2s": "effv2s_clean5c_fold1_best.pth"}
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    path = os.path.join(CKPT_DIR, files[backbone_key])
    sd = _load_sd(path)

    if backbone_key == "idcnn":
        model = IDCNN_CBAM(num_classes=num_cls, feature_dim=512)
        model.load_state_dict(sd, strict=True)
        model.eval()
        return model, lambda m, x: m.forward_features(x), model.stage4

    if backbone_key == "effb0":
        model = timm.create_model("tf_efficientnet_b0_ns", pretrained=False, num_classes=num_cls)
        model.load_state_dict(sd, strict=True)
        model.eval()
        return (
            model,
            lambda m, x: torch.flatten(m.global_pool(m.forward_features(x)), 1),
            model.conv_head,
        )

    if backbone_key == "densenet":
        # Check whether timm or torchvision keys match
        model = tv_models.densenet121(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, num_cls)
        try:
            model.load_state_dict(sd, strict=True)
        except Exception:
            model = timm.create_model("densenet121", pretrained=False, num_classes=num_cls)
            model.load_state_dict(sd, strict=True)
        model.eval()
        return (
            model,
            lambda m, x: torch.flatten(F.adaptive_avg_pool2d(F.relu(m.features(x)), (1, 1)), 1),
            model.features,
        )

    if backbone_key == "mobilenet":
        model = tv_models.mobilenet_v2(weights=None)
        model.classifier[1] = nn.Linear(model.last_channel, num_cls)
        model.load_state_dict(sd, strict=True)
        model.eval()
        return (
            model,
            lambda m, x: torch.flatten(F.adaptive_avg_pool2d(m.features(x), (1, 1)), 1),
            model.features[-1],
        )

    if backbone_key == "shufflenet":
        model = tv_models.shufflenet_v2_x1_0(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_cls)
        model.load_state_dict(sd, strict=True)
        model.eval()
        def _shuff_feat(m, x):
            x = m.conv1(x)
            x = m.maxpool(x)
            x = m.stage2(x)
            x = m.stage3(x)
            x = m.stage4(x)
            x = m.conv5(x)
            return x.mean([2, 3])
        return model, _shuff_feat, model.conv5

    if backbone_key == "effv2s":
        model = tv_models.efficientnet_v2_s(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_cls)
        model.load_state_dict(sd, strict=True)
        model.eval()
        return (
            model,
            lambda m, x: torch.flatten(m.avgpool(m.features(x)), 1),
            model.features[-1],
        )

    raise ValueError(f"Unknown backbone: {backbone_key}")


class HDFFInferenceManager:
    """Manages loaded backbones + fitted HDFF PCA, Res-LSELM, and BiLSTM heads."""

    FUSION_ORDER = ["mobilenet", "densenet", "shufflenet", "effb0", "idcnn"]
    BACKBONE_DISPLAY = {
        "idcnn": "Custom IDCNN + CBAM (1.8M, Scratch)",
        "effb0": "EfficientNet-B0 (5.3M, Pretrained)",
        "densenet": "DenseNet-121 (8.0M, Pretrained)",
        "mobilenet": "MobileNetV2 (3.5M, Pretrained)",
        "shufflenet": "ShuffleNetV2 (2.3M, Pretrained)",
        "effv2s": "EfficientNetV2-S (21.5M, Track D)",
    }

    def __init__(self):
        self.models: Dict[str, Dict[str, Tuple[nn.Module, callable, nn.Module]]] = {"3c": {}, "2c": {}, "5c": {}}
        self.hdff_heads: Dict[str, dict] = {}
        self._loaded = False

    def load_all(self):
        if self._loaded:
            return
        for mode in ("3c", "2c"):
            for k in self.FUSION_ORDER:
                self.models[mode][k] = load_backbone_and_extract_fn(k, mode)
            art_pkl = os.path.join(ARTIFACTS_DIR, f"hdff_{mode}_fold1.pkl")
            art_pt = os.path.join(ARTIFACTS_DIR, f"hdff_{mode}_bilstm.pt")
            if os.path.exists(art_pkl) and os.path.exists(art_pt):
                with open(art_pkl, "rb") as f:
                    pack = pickle.load(f)
                bilstm = FeatureBiLSTM(input_dim=pack["pca_dim"], num_classes=pack["num_classes"], hidden_dim=128)
                bilstm.load_state_dict(torch.load(art_pt, map_location="cpu", weights_only=True))
                bilstm.eval()
                pack["bilstm"] = bilstm
                self.hdff_heads[mode] = pack
        self.models["5c"]["effv2s"] = load_backbone_and_extract_fn("effv2s", "5c")
        self._loaded = True

    def predict(self, img_bgr: np.ndarray, apply_clahe: bool = False) -> dict:
        self.load_all()
        resized_rgb, clahe_rgb, tensor = preprocess_bgr(img_bgr, apply_clahe=apply_clahe)

        out = {
            "resized_rgb": resized_rgb,
            "clahe_rgb": clahe_rgb,
            "modes": {},
        }

        for mode, cls_names in [("3c", CLASSES_3C), ("2c", CLASSES_2C)]:
            t0 = time.perf_counter()
            backbone_results = []
            feats_list = []

            with torch.no_grad():
                for k in self.FUSION_ORDER:
                    model, feat_fn, _ = self.models[mode][k]
                    feat = feat_fn(model, tensor)
                    logits = model.fc(model.dropout(feat)) if k == "idcnn" else model(tensor)
                    probs = F.softmax(logits, dim=1)[0].numpy()
                    pred_idx = int(np.argmax(probs))
                    feats_list.append(feat.numpy())
                    backbone_results.append({
                        "key": k,
                        "name": self.BACKBONE_DISPLAY[k],
                        "prediction": cls_names[pred_idx],
                        "confidence": round(float(probs[pred_idx]) * 100.0, 2),
                        "probs": {cls_names[i]: round(float(probs[i]) * 100.0, 2) for i in range(len(cls_names))},
                        "feat_dim": int(feat.shape[1]),
                    })

            fused = np.hstack(feats_list)
            hdff_info = None
            if mode in self.hdff_heads:
                head = self.hdff_heads[mode]
                x_pcr = head["pca"].transform(fused)
                elm_probs = head["res_lselm"].predict_proba(x_pcr)[0]
                with torch.no_grad():
                    bilstm_logits = head["bilstm"](torch.from_numpy(x_pcr.astype(np.float32)))
                    bilstm_probs = F.softmax(bilstm_logits, dim=1)[0].numpy()
                elm_idx = int(np.argmax(elm_probs))
                bi_idx = int(np.argmax(bilstm_probs))
                hdff_info = {
                    "raw_dim": int(fused.shape[1]),
                    "pca_dim": int(head["pca_dim"]),
                    "compression_pct": round((1.0 - head["pca_dim"] / fused.shape[1]) * 100.0, 2),
                    "res_lselm": {
                        "prediction": cls_names[elm_idx],
                        "confidence": round(float(elm_probs[elm_idx]) * 100.0, 2),
                        "probs": {cls_names[i]: round(float(elm_probs[i]) * 100.0, 2) for i in range(len(cls_names))},
                    },
                    "bilstm": {
                        "prediction": cls_names[bi_idx],
                        "confidence": round(float(bilstm_probs[bi_idx]) * 100.0, 2),
                        "probs": {cls_names[i]: round(float(bilstm_probs[i]) * 100.0, 2) for i in range(len(cls_names))},
                    },
                }

            # Grad-CAM on Custom IDCNN+CBAM target stage4 for predicted class
            idcnn_model, _, idcnn_layer = self.models[mode]["idcnn"]
            cam_cls = int(np.argmax([backbone_results[-1]["probs"][c] for c in cls_names]))
            cam_map = compute_gradcam(idcnn_model, idcnn_layer, tensor, cam_cls)
            gradcam_rgb = overlay_heatmap(resized_rgb, cam_map)

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            out["modes"][mode] = {
                "backbones": backbone_results,
                "hdff": hdff_info,
                "gradcam_rgb": gradcam_rgb,
                "latency_ms": latency_ms,
            }

        # 5-Class Track D clean EfficientNetV2-S
        t0 = time.perf_counter()
        effv2s_model, _, effv2s_layer = self.models["5c"]["effv2s"]
        with torch.no_grad():
            logits5 = effv2s_model(tensor)
            probs5 = F.softmax(logits5, dim=1)[0].numpy()
        idx5 = int(np.argmax(probs5))
        cam5 = compute_gradcam(effv2s_model, effv2s_layer, tensor, idx5)
        out["modes"]["5c"] = {
            "prediction": CLASSES_5C[idx5],
            "clinical_label": CLASSES_5C_LABELS[CLASSES_5C[idx5]],
            "confidence": round(float(probs5[idx5]) * 100.0, 2),
            "probs": {CLASSES_5C[i]: round(float(probs5[i]) * 100.0, 2) for i in range(5)},
            "gradcam_rgb": overlay_heatmap(resized_rgb, cam5),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

        return out
