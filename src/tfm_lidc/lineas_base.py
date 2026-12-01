"""Entrenamiento y evaluación de las líneas base tabulares (M0, y en adelante M1–M2).

Uso:
    python -m tfm_lidc.lineas_base --config configs/modelos/m0_diametro.yaml

Protocolo (Tabla 19): en cada uno de los 5 pliegues externos el modelo se ajusta con el subconjunto de
entrenamiento, el umbral de decisión se elige en la validación interna (Youden) y se predicen los nódulos
del pliegue de prueba. Las métricas se calculan sobre las predicciones fuera de muestra de los 5 pliegues,
con IC 95 % por bootstrap de pacientes.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from . import config
from .data import nodulos as dn
from .data import particion as dp
from .evaluation import controles, metricas
from .evaluation.importancia import por_permutacion
from sklearn.metrics import brier_score_loss, roc_auc_score
from .models import tabular


def _commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        sucio = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
        return sha + ("-modificado" if sucio else "")
    except Exception:
        return "sin-git"


def ajustar_pliegue(cfg_modelo: dict, semilla: int, X: pd.DataFrame, y: np.ndarray, rol: np.ndarray):
    """Un pliegue: ajusta con 'entrenamiento', elige el umbral con 'validacion' y predice 'prueba'.

    Las etiquetas de 'prueba' no se leen en ningún momento (lo verifica tests/test_fugas.py)."""
    tr, va, te = rol == "entrenamiento", rol == "validacion", rol == "prueba"
    modelo = tabular.construir(cfg_modelo, semilla).fit(X[tr], y[tr])
    umbral = metricas.umbral_youden(y[va], modelo.predict_proba(X[va])[:, 1])
    return modelo, umbral, modelo.predict_proba(X[te])[:, 1]


def predecir_fuera_de_pliegue(d: pd.DataFrame, cfg_modelo: dict, semilla: int, n_pliegues: int,
                              rng_permutacion: np.random.Generator | None = None) -> dict:
    """Predicción de cada nódulo con el modelo del pliegue en el que es prueba.

    Con `rng_permutacion`, las etiquetas de entrenamiento y validación se permutan en cada pliegue
    (control negativo de la Tabla 19); las de prueba no se tocan."""
    X, y = d[tabular.columnas(cfg_modelo)], d.etiqueta.values
    p, pred, umbrales, coefs = np.full(len(d), np.nan), np.full(len(d), -1), [], []
    p_cal, temps, modelos, roles = np.full(len(d), np.nan), [], [], []
    for k in range(n_pliegues):
        rol = d[f"rol_{k}"].values
        te = rol == "prueba"
        y_aj = y.copy()
        if rng_permutacion is not None:
            y_aj[~te] = rng_permutacion.permutation(y[~te])
        modelo, u, p_te = ajustar_pliegue(cfg_modelo, semilla, X, y_aj, rol)
        p[te], pred[te] = p_te, (p_te >= u).astype(int)
        umbrales.append(round(float(u), 4))
        # Reescalado por temperatura: T se ajusta con la validación del pliegue y se aplica a su prueba
        va = rol == "validacion"
        t = metricas.temperatura(y_aj[va], modelo.predict_proba(X[va])[:, 1])
        p_cal[te] = metricas.aplicar_temperatura(p_te, t)
        temps.append(round(t, 4))
        modelos.append(modelo)
        roles.append(rol)
        clf = modelo.named_steps["clf"]
        if hasattr(clf, "coef_"):
            nombres = modelo[:-1].get_feature_names_out()          # incluye las categorías codificadas
            coefs.append(dict(zip(nombres, np.round(clf.coef_[0], 4).tolist()),
                              intercepto=round(float(clf.intercept_[0]), 4)))
    assert not np.isnan(p).any(), "Hay nódulos sin predicción fuera de muestra"
    return dict(probabilidad=p, prediccion=pred, umbrales=umbrales, coeficientes=coefs,
                probabilidad_calibrada=p_cal, temperaturas=temps, modelos=modelos, roles=roles)


def ejecutar(ruta_cfg: str, n_control: int = 0, cambios_datos: dict | None = None, sufijo: str = "",
             rep_importancia: int = 0) -> dict:
    """`ruta_cfg` es configs/modelos/<modelo>.yaml; la raíz del repositorio está dos niveles por encima."""
    t0 = time.time()
    cfg = config.cargar(ruta_cfg)
    cfg["datos"].update(cambios_datos or {})           # sensibilidades (regla, lanzamiento inicial); quedan en el registro
    m, cp, regla = cfg["modelo"], cfg["particion"], cfg["datos"]["regla"]
    raiz = Path(ruta_cfg).resolve().parents[2]          # raíz del repositorio
    res_dir = Path(cfg["salidas"]["dir_resultados"])
    res_dir = res_dir if res_dir.is_absolute() else raiz / res_dir   # igual desde la terminal o desde un notebook
    datos_dir = res_dir / "datos"

    nod = dn.construir_o_cargar(cfg, datos_dir)
    part = dp.generar_o_cargar(nod, cfg, raiz)
    d = part.merge(nod, on=["nodule_id", "patient_id"], validate="one_to_one")
    cols = tabular.columnas(m)
    faltan = [c for c in cols if c not in d or (d[c].isna().any() and not m.get("imputar", False))]
    if faltan:
        raise ValueError(f"Faltan valores en {faltan}. Si es 'fabricante', indica datos.metadata_csv en configs/local.yaml")
    y = d.etiqueta.values

    oof = predecir_fuera_de_pliegue(d, m, cp["semilla"], cp["n_pliegues"])
    p_oof, pred_oof, umbrales, coefs = oof["probabilidad"], oof["prediccion"], oof["umbrales"], oof["coeficientes"]
    auc_por_pliegue = [round(float(roc_auc_score(y[d.pliegue == k], p_oof[d.pliegue == k])), 4) for k in range(cp["n_pliegues"])]

    control = None
    if n_control:
        control = controles.control_negativo(
            lambda rng: predecir_fuera_de_pliegue(d, m, cp["semilla"], cp["n_pliegues"], rng_permutacion=rng)["probabilidad"],
            y, n_permutaciones=n_control, semilla=cp["semilla"], auc_observado=float(roc_auc_score(y, p_oof)))
        control["nota"] = ("Con una sola variable el modelo solo puede aprender el signo: el AUC con etiquetas "
                           "permutadas oscila entre valores altos y bajos y la prueba es poco informativa.") if len(cols) == 1 else ""

    met = metricas.con_intervalos(y, p_oof, pred_oof, d.patient_id.values, cfg["evaluacion"]["n_bootstrap"], cp["semilla"])
    importancia = (por_permutacion(d[cols], y, oof["roles"], oof["modelos"], rep_importancia, cp["semilla"])
                   if rep_importancia else None)
    p_cal = oof["probabilidad_calibrada"]
    calibracion = dict(
        intervalos=metricas.N_INTERVALOS_ECE,
        sin_reescalar=dict(ece=round(metricas.ece(y, p_oof), 4), brier=round(float(brier_score_loss(y, p_oof)), 4),
                           tabla=metricas.tabla_calibracion(y, p_oof)),
        con_temperatura=dict(ece=round(metricas.ece(y, p_cal), 4), brier=round(float(brier_score_loss(y, p_cal)), 4),
                             temperaturas_por_pliegue=oof["temperaturas"], tabla=metricas.tabla_calibracion(y, p_cal)))
    commit = _commit()
    exp_id = f"{m['nombre']}{sufijo}__{regla}__s{cp['semilla']}__{commit}"
    out = res_dir / exp_id
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(nodule_id=d.nodule_id, patient_id=d.patient_id, pliegue=d.pliegue, etiqueta=y,
                      probabilidad=p_oof.round(6), prediccion=pred_oof,
                      probabilidad_calibrada=p_cal.round(6))).to_csv(out / "predicciones_oof.csv", index=False)
    registro = dict(
        experimento=exp_id, modelo=m["id"], commit=commit, fecha=time.strftime("%Y-%m-%d %H:%M:%S"),
        configuracion=cfg, huella_configuracion=config.huella(cfg),
        datos=dict(regla=regla, nodulos=int(len(d)), pacientes=int(d.patient_id.nunique()),
                   alta_sospecha=int(y.sum()), huella_particion=dp.huella(part),
                   sin_publicacion_inicial=bool(cfg["datos"].get("excluir_publicacion_inicial", False))),
        umbrales_por_pliegue=umbrales, coeficientes_por_pliegue=coefs, auc_prueba_por_pliegue=auc_por_pliegue,
        metricas=met, matriz_confusion=metricas.matriz_confusion(y, pred_oof), calibracion=calibracion,
        importancia_permutacion=importancia, control_negativo=control,
        entorno=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                     sklearn=sklearn.__version__, maquina=platform.platform()),
        carpeta_resultados=str(out), duracion_s=round(time.time() - t0, 1))
    (out / "registro.json").write_text(json.dumps(registro, indent=1, ensure_ascii=False))
    return registro


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--control-negativo", type=int, default=0, metavar="N",
                    help="repite el entrenamiento N veces con etiquetas permutadas (el AUC debe rondar 0,5)")
    ap.add_argument("--importancia", type=int, default=0, metavar="N", help="importancia por permutación con N repeticiones")
    a = ap.parse_args()
    r = ejecutar(a.config, a.control_negativo, rep_importancia=a.importancia)
    print(f"\n{r['modelo']} · {r['datos']['regla']} · {r['datos']['nodulos']} nódulos de {r['datos']['pacientes']} pacientes")
    for k, v in r["metricas"].items():
        print(f"  {k:<14} {v['valor']:.3f}  IC95 [{v['ic95'][0]:.3f}, {v['ic95'][1]:.3f}]")
    print(f"AUC de prueba por pliegue: {r['auc_prueba_por_pliegue']}")
    print(f"Umbrales por pliegue: {r['umbrales_por_pliegue']}")
    if r["control_negativo"]:
        c = r["control_negativo"]
        print(f"Control negativo ({c['n_permutaciones']} permutaciones): AUC media {c['auc_media']:.3f} "
              f"[{c['auc_p2_5']:.3f}, {c['auc_p97_5']:.3f}] · {'superado' if c['superado'] else 'NO superado: revisar fuga'}")
        print(f"P-valor por permutación del AUC observado: {c['p_valor']:.4f}")
    print(f"Resultados en {r['carpeta_resultados']}")


if __name__ == "__main__":
    main()
