import numpy as np
from scipy.optimize import brentq

from core.permeabilidade_relativa import calcular_fluxo_fracionario_agua, derivada_fluxo_fracionario_agua


def solucao_deslocamento_pistao(x, t, velocidade_total, phi, swi, sor):
    sw_max = 1.0 - sor
    x, t = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(t, dtype=float))
    x_frente = velocidade_total * t / (phi * (sw_max - swi))
    return np.where(x < x_frente, sw_max, swi)


def saturacao_frente_buckley_leverett(swi, sor, mu_w, mu_o, krw0=None,
    kro0=None, nw=None, no=None, sw_inj=None):
    sw_max = 1.0 - sor
    sw_inj = sw_max if sw_inj is None else sw_inj
    if krw0 is None or kro0 is None or nw is None or no is None:
        print("informe krw0, kro0, nw e no para o modelo de Corey")
        return
    fw_i = calcular_fluxo_fracionario_agua(
        swi, mu_w, mu_o, swi, sor, krw0, kro0, nw, no,
    )

    def residuo(sw):
        fw = calcular_fluxo_fracionario_agua(
            sw, mu_w, mu_o, swi, sor, krw0, kro0, nw, no,
        )
        derivada = derivada_fluxo_fracionario_agua(
            sw, mu_w, mu_o, swi, sor, krw0, kro0, nw, no,
        )
        return derivada - (fw - fw_i) / (sw - swi)

    estados = np.linspace(swi + 1e-5 * (sw_max - swi), sw_inj, 1001)
    valores = np.array([residuo(sw) for sw in estados])
    intervalos = np.flatnonzero(valores[:-1] * valores[1:] <= 0.0)
    if intervalos.size == 0:
        print("não foi possível determinar a saturação da frente")
        return
    indice = intervalos[-1]
    sw_frente = brentq(residuo, estados[indice], estados[indice + 1])
    velocidade_frente = derivada_fluxo_fracionario_agua(
        sw_frente, mu_w, mu_o, swi, sor, krw0, kro0, nw, no,
    )
    return sw_frente, velocidade_frente


def solucao_buckley_leverett(x, t, velocidade_total, phi, swi, sor,
    mu_w, mu_o, krw0=None, kro0=None, nw=None, no=None, sw_inj=None):
    sw_max = 1.0 - sor
    sw_inj = sw_max if sw_inj is None else sw_inj
    x, t = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(t, dtype=float))
    frente = saturacao_frente_buckley_leverett(
        swi, sor, mu_w, mu_o, krw0, kro0, nw, no, sw_inj,
    )
    if frente is None:
        return
    sw_frente, derivada_frente = frente
    derivada_injecao = derivada_fluxo_fracionario_agua(
        sw_inj, mu_w, mu_o, swi, sor, krw0, kro0, nw, no,
    )
    x_frente = velocidade_total * derivada_frente * t / phi
    x_injecao = velocidade_total * derivada_injecao * t / phi
    sw = np.full(x.shape, swi, dtype=float)

    injeta = (t > 0.0) & (x < x_injecao)
    sw[injeta] = sw_inj

    rarefacao = (t > 0.0) & (x >= x_injecao) & (x < x_frente)
    estados = np.linspace(sw_frente, sw_inj, 2001)
    derivadas = np.array([
        derivada_fluxo_fracionario_agua(
            estado, mu_w, mu_o, swi, sor, krw0, kro0, nw, no,
        )
        for estado in estados
    ])
    ordem = np.argsort(derivadas)
    derivadas_ordenadas, indices = np.unique(derivadas[ordem], return_index=True)
    estados_ordenados = estados[ordem][indices]
    velocidades_caracteristicas = phi * x[rarefacao] / (velocidade_total * t[rarefacao])
    sw[rarefacao] = np.interp(
        velocidades_caracteristicas, derivadas_ordenadas, estados_ordenados,
    )
    return sw
