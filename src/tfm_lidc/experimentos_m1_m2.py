"""Ejecuta en una sola orden los análisis de M1 y M2 y las comparaciones con corrección de Holm.

    python -m tfm_lidc.experimentos_m1_m2                 # todo (con controles por permutación)
    python -m tfm_lidc.experimentos_m1_m2 --sin-controles  # más rápido

M0 se ejecuta únicamente como referencia de las comparaciones; su configuración no cambia.
Solo cubre M0–M2.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from . import config
from .evaluation import comparaciones as cmp
from .lineas_base import ejecutar

M1B = ["m1b_logistica", "m1b_bosque"]
M2 = ["m2_logistica", "m2_bosque", "m2_mlp", "m2_logistica_diam_vol", "m2_bosque_diam_vol"]
ABLACIONES = {f"{b}_{s}": b for b in ("m2_logistica", "m2_bosque") for s in ("sin_sutileza", "sin_espic_lobul")}
TODOS = ["m0_diametro", "m1_metadatos", *M1B, *M2, *ABLACIONES]
CONTROLES = {"m1_metadatos": 1000, "m2_logistica": 1000, "m2_logistica_diam_vol": 1000,
             "m2_bosque": 200, "m2_bosque_diam_vol": 200, "m2_mlp": 200}
REPETICIONES_IMPORTANCIA = 30

# Familias de comparaciones para Holm: (nombre de la familia, [(modelo, referencia)])
FAMILIAS = {
    "A · M2 frente a M0": [(m, "m0_diametro") for m in M2],
    "B · M1b frente a M0 (confusión)": [(m, "m0_diametro") for m in M1B],
    "C · ablación frente a M2 completo": list(ABLACIONES.items()),
}

# Variantes de datos: (sufijo, cambios sobre base.yaml, modelos que se ejecutan)
VARIANTES = {
    "R1": ("", {}, TODOS),
    "R1 sin lanzamiento inicial": ("_sin_inicial", {"excluir_publicacion_inicial": True}, TODOS),
    "R2": ("", {"regla": "R2"}, TODOS),
    "R3a": ("", {"regla": "R3a"}, TODOS),
    "R3b": ("", {"regla": "R3"}, TODOS),          # en el código R3 = R3b de la memoria
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raiz", default=".", help="raíz del repositorio")
    ap.add_argument("--sin-controles", action="store_true")
    a = ap.parse_args()
    raiz = Path(a.raiz).resolve()
    resumen, filas, salida = [], [], None
    for variante, (sufijo, cambios, modelos) in VARIANTES.items():
        preds, huellas = {}, set()
        for nombre in modelos:
            ruta = raiz / "configs" / "modelos" / f"{nombre}.yaml"
            principal = variante == "R1"
            n_control = CONTROLES.get(nombre, 0) if principal and not a.sin_controles else 0
            rep_imp = REPETICIONES_IMPORTANCIA if principal and nombre.startswith(("m2_", "m1")) else 0
            t0 = time.time()
            r = ejecutar(str(ruta), n_control, cambios, sufijo, rep_imp)
            preds[nombre] = pd.read_csv(Path(r["carpeta_resultados"]) / "predicciones_oof.csv").set_index("nodule_id")
            huellas.add(r["datos"]["huella_particion"])
            c = r["control_negativo"] or {}
            resumen.append(dict(
                variante=variante, modelo=nombre, nodulos=r["datos"]["nodulos"], pacientes=r["datos"]["pacientes"],
                alta=r["datos"]["alta_sospecha"], commit=r["commit"],
                **{k: v["valor"] for k, v in r["metricas"].items()},
                auc_ic95_inf=r["metricas"]["auc"]["ic95"][0], auc_ic95_sup=r["metricas"]["auc"]["ic95"][1],
                ece_temperatura=r["calibracion"]["con_temperatura"]["ece"],
                brier_temperatura=r["calibracion"]["con_temperatura"]["brier"],
                permutaciones=c.get("n_permutaciones"), auc_permutado_media=c.get("auc_media"),
                p_permutacion=c.get("p_valor"), control_superado=c.get("superado"), **r["matriz_confusion"]))
            salida = Path(r["carpeta_resultados"]).parent / "comparaciones_m1_m2"
            salida.mkdir(exist_ok=True)
            if r["importancia_permutacion"]:
                pd.DataFrame(r["importancia_permutacion"]).to_csv(salida / f"importancia_{nombre}.csv", index=False)
            if principal:
                tabla = [dict(version=v, **fila) for v in ("sin_reescalar", "con_temperatura") for fila in r["calibracion"][v]["tabla"]]
                pd.DataFrame(tabla).to_csv(salida / f"calibracion_{nombre}.csv", index=False)
            print(f"{variante:<27} {nombre:<30} AUC {r['metricas']['auc']['valor']:.3f}  ({time.time() - t0:.0f} s)", flush=True)
            pd.DataFrame(resumen).to_csv(salida / "resumen_modelos.csv", index=False)
        assert len(huellas) == 1, f"Los modelos de '{variante}' no comparten partición: {huellas}"
        cfg = config.cargar(raiz / "configs/modelos/m0_diametro.yaml")
        for familia, pares in FAMILIAS.items():
            for modelo, ref in pares:
                A, B = preds[modelo], preds[ref]
                assert set(A.index) == set(B.index) and A.index.is_unique, "Comparación no pareada"
                B = B.loc[A.index]
                assert (A.etiqueta == B.etiqueta).all()
                filas.append(dict(regla=variante, familia=familia, modelo=modelo, referencia=ref,
                                  **cmp.delta_auc_pareado(A.etiqueta, A.probabilidad, B.probabilidad, A.patient_id,
                                                          cfg["evaluacion"]["n_bootstrap"], cfg["particion"]["semilla"])))
        # Holm se recalcula con todo lo acumulado; cada (variante, familia) es independiente
        cmp.corregir_por_familia(pd.DataFrame(filas)).to_csv(salida / "comparaciones_holm.csv", index=False)
    print(f"Tablas en {salida}")


if __name__ == "__main__":
    main()
