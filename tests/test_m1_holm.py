"""Pruebas de la corrección de Holm, las comparaciones pareadas, la calibración, la regla R3a y las configuraciones M1."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tfm_lidc import config
from tfm_lidc.data import nodulos as dn
from tfm_lidc.evaluation import comparaciones as cmp
from tfm_lidc.evaluation import metricas
from tfm_lidc.evaluation.importancia import por_permutacion
from tfm_lidc.models import tabular

MODELOS = Path(__file__).resolve().parents[1] / "configs" / "modelos"


def test_holm_valores_conocidos():
    assert np.allclose(cmp.holm([0.01, 0.03, 0.04]), [0.03, 0.06, 0.06])
    assert np.allclose(cmp.holm([0.04, 0.01, 0.03]), [0.06, 0.03, 0.06])      # respeta el orden de entrada
    assert np.allclose(cmp.holm([0.5, 0.6]), [1.0, 1.0])                      # se recorta a 1
    assert np.allclose(cmp.holm([0.02]), [0.02])                              # una sola comparación no cambia


def test_holm_coincide_con_la_definicion_escalonada():
    rng = np.random.default_rng(0)
    for _ in range(200):
        p = rng.uniform(0, 0.2, rng.integers(1, 9))
        rechazadas, m = np.zeros(len(p), bool), len(p)
        for paso, i in enumerate(np.argsort(p)):                              # definición: parar en el primer fallo
            if p[i] > 0.05 / (m - paso):
                break
            rechazadas[i] = True
        assert np.array_equal(cmp.holm(p) <= 0.05, rechazadas)


def test_holm_rechaza_entradas_invalidas():
    with pytest.raises(ValueError):
        cmp.holm([0.1, np.nan])


def test_holm_se_aplica_por_familia_y_global():
    t = pd.DataFrame(dict(regla=["R1"] * 3, familia=["A", "A", "B"], p_sin_corregir=[0.01, 0.04, 0.03]))
    r = cmp.corregir_por_familia(t)
    assert np.allclose(r.p_holm, [0.02, 0.04, 0.03]) and np.allclose(r.p_holm_global, [0.03, 0.06, 0.06])


def test_delta_auc_pareado():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(100), 3)
    y = rng.integers(0, 2, 300)
    bueno, ruido = y + rng.normal(0, .5, 300), rng.normal(size=300)
    r = cmp.delta_auc_pareado(y, bueno, ruido, g, 500, 1)
    assert r["delta_auc"] > 0.3 and r["ic95_inf"] > 0 and r["p_sin_corregir"] < 0.01
    igual = cmp.delta_auc_pareado(y, bueno, bueno, g, 200, 1)
    assert igual["delta_auc"] == 0 and igual["p_sin_corregir"] == 1.0


def test_ece_y_temperatura():
    assert metricas.ece([0, 0, 1, 1], [0, 0, 1, 1]) == 0
    assert np.isclose(metricas.ece([0, 1], [0.9, 0.9]), 0.4)
    rng = np.random.default_rng(0)
    real = rng.uniform(.05, .95, 4000)
    y = (rng.uniform(size=4000) < real).astype(int)
    exagerada = metricas.aplicar_temperatura(real, 0.4)                       # probabilidades demasiado extremas
    t = metricas.temperatura(y, exagerada)
    assert t > 1.8 and metricas.ece(y, metricas.aplicar_temperatura(exagerada, t)) < metricas.ece(y, exagerada)


def test_regla_r3a():
    notas = {"a": [3, 3, 3], "b": [3, 3, 4], "c": [4, 4], "d": [2, 3, 3]}
    lect = pd.DataFrame([dict(ann_id=f"{n}{i}", scan_id=1, patient_id="P", series_uid="S", malignancy=v,
                              diametro_mm=5.0, volumen_mm3=60.0, publicacion_inicial=False,
                              **{c: 1 for c in dn.ATRIBUTOS}) for n, vs in notas.items() for i, v in enumerate(vs)])
    asig = pd.DataFrame(dict(ann_id=lect.ann_id, nodule_id=lect.ann_id.str[0]))
    nod = dn.tabla_nodulos(lect, asig).set_index("nodule_id")
    assert nod.etiqueta_r3a["a"] == 0 and nod.etiqueta_r3a["b"] == 1 and np.isnan(nod.etiqueta_r3a["c"])
    assert nod.etiqueta_r3["c"] == 1 and np.isnan(nod.etiqueta_r2["a"]) and nod.etiqueta_r3a["d"] == 0


@pytest.mark.parametrize("ruta", sorted(MODELOS.glob("m1*.yaml")), ids=lambda p: p.stem)
def test_m1_nunca_usa_la_malignidad_ni_atributos(ruta):
    cols = tabular.columnas(config.cargar(ruta)["modelo"])
    permitidas = {"grosor_mm", "px_mm", "espaciado_z_mm", "contraste", "fabricante", "diametro_mm"}
    assert set(cols) <= permitidas, cols
    assert ("diametro_mm" in cols) == ruta.stem.startswith("m1b")


@pytest.mark.parametrize("nombre,fuera", [("sin_sutileza", ["subtlety"]), ("sin_espic_lobul", ["spiculation", "lobulation"])])
def test_las_ablaciones_quitan_solo_lo_declarado(nombre, fuera):
    for base in ("m2_logistica", "m2_bosque"):
        completo = set(tabular.columnas(config.cargar(MODELOS / f"{base}.yaml")["modelo"]))
        abl = set(tabular.columnas(config.cargar(MODELOS / f"{base}_{nombre}.yaml")["modelo"]))
        assert abl < completo and {c.split("_")[0] for c in completo - abl} == set(fuera)


def test_importancia_detecta_la_variable_informativa():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(dict(util=rng.normal(size=300), ruido=rng.normal(size=300)))
    y = (X.util + rng.normal(0, .3, 300) > 0).astype(int).values
    rol = np.where(np.arange(300) < 200, "entrenamiento", "prueba")
    m = tabular.construir(dict(variables=["util", "ruido"], estimador="logistica"), 0).fit(X[:200], y[:200])
    r = {f["variable"]: f["caida_auc_media"] for f in por_permutacion(X, y, [rol, rol], [m, m], 5)}
    assert r["util"] > 0.2 > abs(r["ruido"]) * 5
