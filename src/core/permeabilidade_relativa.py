import numpy as np


def calcular_permeabilidades_relativas(Sw, modelo, swi, sor, krw0=None,
    kro0=None, nw=None, no=None):
    sw_max = 1.0 - sor
    Sw = np.asarray(Sw, dtype=float)
    Sw_efetiva = np.clip((Sw - swi) / (sw_max - swi), 0.0, 1.0)

    if modelo == "pistao":
        tolerancia = 1e-12 * (sw_max - swi)
        agua_deslocou_oleo = Sw >= sw_max - tolerancia
        krw = np.where(agua_deslocou_oleo, 1.0, 0.0)
        kro = np.where(agua_deslocou_oleo, 0.0, 1.0)
        return krw, kro
    if modelo == "corey":
        if krw0 is None or kro0 is None or nw is None or no is None:
            print("informe krw0, kro0, nw e no para o modelo de Corey")
            return
        krw = krw0 * Sw_efetiva**nw
        kro = kro0 * (1.0 - Sw_efetiva)**no
        return krw, kro

    print("modelo deve ser 'pistao' ou 'corey'")
    return


def calcular_fluxo_fracionario_agua(Sw, mu_w, mu_o, swi, sor,
    krw0=None, kro0=None, nw=None, no=None, modelo="corey"):
    krw, kro = calcular_permeabilidades_relativas(
        Sw, modelo, swi, sor, krw0, kro0, nw, no,
    )
    if krw is None:
        return
    lambda_w = krw / mu_w
    lambda_o = kro / mu_o
    lambda_total = lambda_w + lambda_o
    if np.any(lambda_total <= 0.0):
        print("mobilidade total deve ser positiva")
        return
    return lambda_w / lambda_total


def derivada_fluxo_fracionario_agua(Sw, mu_w, mu_o, swi, sor,
    krw0=None, kro0=None, nw=None, no=None, modelo="corey"):
    sw_max = 1.0 - sor
    passo = 1e-6 * (sw_max - swi)
    esquerda = max(swi, Sw - passo)
    direita = min(sw_max, Sw + passo)
    if direita <= esquerda:
        return 0.0
    fw_esquerda = calcular_fluxo_fracionario_agua(
        esquerda, mu_w, mu_o, swi, sor, krw0, kro0, nw, no, modelo,
    )
    fw_direita = calcular_fluxo_fracionario_agua(
        direita, mu_w, mu_o, swi, sor, krw0, kro0, nw, no, modelo,
    )
    if fw_esquerda is None or fw_direita is None:
        return
    return (fw_direita - fw_esquerda) / (direita - esquerda)
