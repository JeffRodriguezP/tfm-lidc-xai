"""Métricas de clasificación con IC 95 % por bootstrap de pacientes (apartado 3.3.7.1)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


def umbral_youden(y: np.ndarray, p: np.ndarray) -> float:
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


N_INTERVALOS_ECE = 10


def tabla_calibracion(y: np.ndarray, p: np.ndarray, n: int = N_INTERVALOS_ECE) -> list[dict]:
    """Datos del diagrama de fiabilidad: `n` intervalos de igual anchura en [0, 1]. En cada uno se compara la
    probabilidad media predicha con la fracción observada de alta sospecha."""
    y, p = np.asarray(y), np.asarray(p)
    i = np.minimum((p * n).astype(int), n - 1)
    return [dict(desde=b / n, hasta=(b + 1) / n, nodulos=int((i == b).sum()),
                 prob_media=round(float(p[i == b].mean()), 4), fraccion_observada=round(float(y[i == b].mean()), 4))
            for b in range(n) if (i == b).any()]


def ece(y: np.ndarray, p: np.ndarray, n: int = N_INTERVALOS_ECE) -> float:
    """Error de calibración esperado: media de |observado − predicho| por intervalo, ponderada por su tamaño."""
    y, p = np.asarray(y), np.asarray(p)
    i = np.minimum((p * n).astype(int), n - 1)
    return float(sum(abs(y[i == b].sum() - p[i == b].sum()) for b in range(n)) / len(y))


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def temperatura(y_val: np.ndarray, p_val: np.ndarray) -> float:
    """Reescalado por temperatura (Tabla 22): T que minimiza la entropía cruzada EN VALIDACIÓN."""
    z, y_val = _logit(p_val), np.asarray(y_val)

    def perdida(log_t):
        s = z / np.exp(log_t)
        return float(np.mean(np.logaddexp(0, s) - y_val * s))

    return float(np.exp(minimize_scalar(perdida, bounds=(-3, 3), method="bounded").x))


def aplicar_temperatura(p: np.ndarray, t: float) -> np.ndarray:
    return 1 / (1 + np.exp(-_logit(p) / t))


def puntuales(y: np.ndarray, p: np.ndarray, pred: np.ndarray) -> dict:
    tp, tn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    fp, fn = int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum())
    return dict(auc=roc_auc_score(y, p), auprc=average_precision_score(y, p), brier=brier_score_loss(y, p),
                exactitud=(tp + tn) / len(y), sensibilidad=tp / (tp + fn), especificidad=tn / (tn + fp),
                exactitud_balanceada=(tp / (tp + fn) + tn / (tn + fp)) / 2,
                precision=tp / (tp + fp) if tp + fp else 0.0, f1=2 * tp / (2 * tp + fp + fn), ece=ece(y, p))


def matriz_confusion(y: np.ndarray, pred: np.ndarray) -> dict:
    y, pred = np.asarray(y), np.asarray(pred)
    return {k: int(((pred == a) & (y == b)).sum()) for k, a, b in (("vp", 1, 1), ("fp", 1, 0), ("fn", 0, 1), ("vn", 0, 0))}


def con_intervalos(y, p, pred, grupos, n_boot: int = 2000, semilla: int = 42) -> dict:
    """Bootstrap por paciente: se remuestrean pacientes (con todos sus nódulos), no nódulos."""
    y, p, pred, grupos = map(np.asarray, (y, p, pred, grupos))
    base = puntuales(y, p, pred)
    pac = np.unique(grupos)
    idx = {g: np.flatnonzero(grupos == g) for g in pac}
    rng = np.random.default_rng(semilla)
    muestras = {k: [] for k in base}
    for _ in range(n_boot):
        s = np.concatenate([idx[g] for g in rng.choice(pac, len(pac))])
        if len(np.unique(y[s])) < 2:
            continue
        for k, v in puntuales(y[s], p[s], pred[s]).items():
            muestras[k].append(v)
    return {k: dict(valor=round(float(v), 4),
                    ic95=[round(float(np.percentile(muestras[k], 2.5)), 4), round(float(np.percentile(muestras[k], 97.5)), 4)])
            for k, v in base.items()}
