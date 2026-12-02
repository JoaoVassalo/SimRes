import numpy as np
from scipy.sparse import lil_matrix

from core.permeabilidade_relativa import calcular_fluxo_fracionario_agua, calcular_permeabilidades_relativas, derivada_fluxo_fracionario_agua
from core.peaceman import raio_equivalente, well_index
from core.solvers.linear.gauss import fatorar_gauss, resolver_gauss


def impes_bifasico_2d(p0, sw0, k, phi, mu_w, mu_o, Lx, Ly, h, t_final, dt_max, nx, ny,
    modelo_relperm="corey", swi=None, sor=None, krw0=None, kro0=None, nw=None, no=None,
    boundary_conditions=None, boundary_values=None, boundary_saturations=None, injection_wells=None, producer_wells=None, cfl=0.5):
    boundary_conditions = boundary_conditions or {}
    boundary_values = boundary_values or {}
    boundary_saturations = boundary_saturations or {}
    injection_wells = injection_wells or []
    producer_wells = producer_wells or []
    if swi is None or sor is None:
        print("informe as saturações residuais swi e sor")
        return
    sw_max = 1.0 - sor

    values = (p0, k, phi, mu_w, mu_o, Lx, Ly, h, t_final, dt_max, cfl)
    if not np.all(np.isfinite(values)) or min(k, phi, mu_w, mu_o, Lx, Ly, h, t_final, dt_max) <= 0:
        print("parâmetros do modelo devem ser finitos e positivos")
        return
    if nx < 1 or ny < 1 or not (0.0 <= swi < sw_max <= 1.0) or not (0.0 < cfl <= 1.0):
        print("malha, intervalo de saturação ou CFL inválidos")
        return
    if modelo_relperm not in {"pistao", "corey"}:
        print("modelo_relperm deve ser 'pistao' ou 'corey'")
        return
    if modelo_relperm == "corey" and (krw0 is None or kro0 is None or nw is None or no is None):
        print("informe krw0, kro0, nw e no para o modelo de Corey")
        return
    if modelo_relperm == "corey" and min(krw0, kro0, nw, no) <= 0.0:
        print("parâmetros de Corey devem ser positivos")
        return

    dx = Lx / nx
    dy = Ly / ny
    volume = dx * dy * h
    size = nx * ny
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dy
    pressure = np.full((1, ny, nx), p0, dtype=float)
    if np.isscalar(sw0):
        saturation = np.full((ny, nx), sw0, dtype=float)
    else:
        saturation = np.asarray(sw0, dtype=float).copy()
    if saturation.shape != (ny, nx) or not np.all(np.isfinite(saturation)):
        print("sw0 deve ser escalar ou ter forma (ny, nx) com valores finitos")
        return
    if np.any(saturation < swi) or np.any(saturation > sw_max):
        print("saturação inicial fora do intervalo físico")
        return

    sides = {"left", "right", "bottom", "top"}
    if not set(boundary_conditions).issubset(sides):
        print("fronteira desconhecida")
        return
    if any(kind not in {"pressure", "flow"} for kind in boundary_conditions.values()):
        print("as condições de contorno devem ser 'pressure' ou 'flow'")
        return
    for side, kind in boundary_conditions.items():
        if kind == "pressure" and side not in boundary_values:
            print(f"informe a pressão prescrita para {side}")
            return
    if any(not np.all(np.isfinite(value)) for value in boundary_values.values()):
        print("valores de contorno devem ser finitos")
        return

    if any(not (0 <= well["i"] < nx and 0 <= well["j"] < ny and well["rate"] >= 0) for well in injection_wells):
        print("injetores devem estar na malha e ter vazão não negativa")
        return
    if any(not (0 <= well["i"] < nx and 0 <= well["j"] < ny) for well in producer_wells):
        print("produtores devem estar dentro da malha")
        return

    face_data = {
        "left": [(0, j, h * dy, dx / 2) for j in range(ny)],
        "right": [(nx - 1, j, h * dy, dx / 2) for j in range(ny)],
        "bottom": [(i, 0, h * dx, dy / 2) for i in range(nx)],
        "top": [(i, ny - 1, h * dx, dy / 2) for i in range(nx)],
    }
    cell_index = lambda i, j: i + nx * j
    cell_k = np.full((ny, nx), k, dtype=float)
    times = [0.0]
    pressures = [pressure[0].copy()]
    saturations = [saturation.copy()]
    producer_total = [np.zeros(len(producer_wells))]
    producer_water = [np.zeros(len(producer_wells))]
    producer_oil = [np.zeros(len(producer_wells))]
    injection_total = [np.zeros(len(injection_wells))]
    injection_water = [np.zeros(len(injection_wells))]
    boundary_out = {side: [np.zeros(len(faces))] for side, faces in face_data.items()}

    while times[-1] < t_final:
        sw_old = saturation
        krw, kro = calcular_permeabilidades_relativas(
            sw_old, modelo_relperm, swi, sor, krw0, kro0, nw, no,
        )
        lambda_total = krw / mu_w + kro / mu_o
        if np.any(lambda_total <= 0.0) or not np.all(np.isfinite(lambda_total)):
            print("mobilidade total deve ser finita e positiva")
            return
        matrix = lil_matrix((size, size), dtype=float)

        def add_connection(i1, j1, i2, j2, area, distance):
            p1 = cell_index(i1, j1)
            p2 = cell_index(i2, j2)
            lambda_face = 2.0 * lambda_total[j1, i1] * lambda_total[j2, i2] / (
                lambda_total[j1, i1] + lambda_total[j2, i2]
            )
            transmissibility = k * lambda_face * area / distance
            matrix[p1, p1] += transmissibility
            matrix[p2, p2] += transmissibility
            matrix[p1, p2] -= transmissibility
            matrix[p2, p1] -= transmissibility

        for j in range(ny):
            for i in range(nx):
                if i + 1 < nx:
                    add_connection(i, j, i + 1, j, h * dy, dx)
                if j + 1 < ny:
                    add_connection(i, j, i, j + 1, h * dx, dy)

        rhs = np.zeros(size, dtype=float)
        for side, faces in face_data.items():
            kind = boundary_conditions.get(side, "flow")
            values_side = np.asarray(boundary_values.get(side, 0.0), dtype=float)
            if values_side.ndim == 0:
                values_side = np.full(len(faces), values_side)
            if values_side.shape != (len(faces),):
                print(f"valores de contorno para {side} devem ter {len(faces)} entradas")
                return
            for (i, j, area, distance), value in zip(faces, values_side):
                cell = cell_index(i, j)
                if kind == "pressure":
                    trans = k * lambda_total[j, i] * area / distance
                    matrix[cell, cell] += trans
                    rhs[cell] += trans * value
                else:
                    rhs[cell] += value

        producer_factors = np.zeros(len(producer_wells), dtype=float)
        for n, well in enumerate(producer_wells):
            i, j, pwf = well["i"], well["j"], well["pwf"]
            rw = well["rw"]
            req = raio_equivalente(np.sqrt(dx * dy))
            wi = well_index(req, rw, h)
            factor = k * lambda_total[j, i] * wi
            producer_factors[n] = factor
            cell = cell_index(i, j)
            matrix[cell, cell] += factor
            rhs[cell] += factor * pwf

        injection_rates = np.zeros(len(injection_wells), dtype=float)
        injection_water_rates = np.zeros(len(injection_wells), dtype=float)
        for n, well in enumerate(injection_wells):
            i, j, rate = well["i"], well["j"], well["rate"]
            cell = cell_index(i, j)
            rhs[cell] += rate
            injection_rates[n] = rate
            injection_water_rates[n] = rate * well.get("water_fraction", 1.0)

        factorization = fatorar_gauss(matrix.toarray())
        if factorization is None:
            print("falha ao montar o sistema de pressão")
            return
        pressure_new = resolver_gauss(factorization, rhs)
        if pressure_new is None or not np.all(np.isfinite(pressure_new)):
            print("falha ao resolver o sistema de pressão")
            return
        pressure_new = pressure_new.reshape(ny, nx)

        fw = calcular_fluxo_fracionario_agua(
            sw_old, mu_w, mu_o, swi, sor, krw0, kro0, nw, no, modelo_relperm,
        )
        water_out = np.zeros((ny, nx), dtype=float)
        total_out = np.zeros((ny, nx), dtype=float)
        for j in range(ny):
            for i in range(nx):
                if i + 1 < nx:
                    trans = k * (2.0 * lambda_total[j, i] * lambda_total[j, i + 1] / (lambda_total[j, i] + lambda_total[j, i + 1])) * h * dy / dx
                    q = trans * (pressure_new[j, i] - pressure_new[j, i + 1])
                    water_flux = q * (fw[j, i] if q >= 0 else fw[j, i + 1])
                    water_out[j, i] += water_flux
                    water_out[j, i + 1] -= water_flux
                    total_out[j, i] += max(q, 0.0)
                    total_out[j, i + 1] += max(-q, 0.0)
                if j + 1 < ny:
                    trans = k * (2.0 * lambda_total[j, i] * lambda_total[j + 1, i] / (lambda_total[j, i] + lambda_total[j + 1, i])) * h * dx / dy
                    q = trans * (pressure_new[j, i] - pressure_new[j + 1, i])
                    water_flux = q * (fw[j, i] if q >= 0 else fw[j + 1, i])
                    water_out[j, i] += water_flux
                    water_out[j + 1, i] -= water_flux
                    total_out[j, i] += max(q, 0.0)
                    total_out[j + 1, i] += max(-q, 0.0)

        boundary_fluxes = {}
        for side, faces in face_data.items():
            kind = boundary_conditions.get(side, "flow")
            values_side = np.asarray(boundary_values.get(side, 0.0), dtype=float)
            if values_side.ndim == 0:
                values_side = np.full(len(faces), values_side)
            side_fluxes = np.zeros(len(faces), dtype=float)
            for face_number, ((i, j, area, distance), value) in enumerate(zip(faces, values_side)):
                if kind == "pressure":
                    trans = k * lambda_total[j, i] * area / distance
                    q_out = trans * (pressure_new[j, i] - value)
                    sw_face = boundary_saturations.get(side, sw_old[j, i])
                    fw_face = fw[j, i] if q_out >= 0.0 else calcular_fluxo_fracionario_agua(
                        sw_face, mu_w, mu_o, swi, sor, krw0, kro0, nw, no, modelo_relperm,
                    )
                    water_out[j, i] += q_out * fw_face
                    total_out[j, i] += max(q_out, 0.0)
                else:
                    q_out = -value
                    if q_out >= 0.0:
                        fw_face = fw[j, i]
                        water_out[j, i] += q_out * fw_face
                        total_out[j, i] += q_out
                    else:
                        sw_face = boundary_saturations.get(side, sw_max)
                        fw_face = calcular_fluxo_fracionario_agua(sw_face, mu_w, mu_o, swi, sor, krw0, kro0, nw, no, modelo_relperm)
                        water_out[j, i] += q_out * fw_face
                side_fluxes[face_number] = q_out
            boundary_fluxes[side] = side_fluxes

        producer_rates = np.zeros(len(producer_wells), dtype=float)
        producer_water_rates = np.zeros(len(producer_wells), dtype=float)
        producer_oil_rates = np.zeros(len(producer_wells), dtype=float)
        for n, well in enumerate(producer_wells):
            i, j = well["i"], well["j"]
            q = producer_factors[n] * (pressure_new[j, i] - well["pwf"])
            fw_well = fw[j, i]
            producer_rates[n] = max(q, 0.0)
            producer_water_rates[n] = max(q, 0.0) * fw_well
            producer_oil_rates[n] = max(q, 0.0) * (1.0 - fw_well)
            water_out[j, i] += producer_rates[n] * fw_well
            total_out[j, i] += producer_rates[n]

        if modelo_relperm == "pistao":
            max_derivative = 1.0 / (sw_max - swi)
        else:
            derivatives = np.array([abs(derivada_fluxo_fracionario_agua(sw, mu_w, mu_o, swi, sor, krw0, kro0, nw, no)) for sw in np.linspace(swi + 1e-6 * (sw_max - swi), sw_max - 1e-6 * (sw_max - swi), 101)])
            max_derivative = float(np.max(derivatives))
        limits = phi * volume / np.maximum(total_out * max_derivative, np.finfo(float).tiny)
        dt_cfl = cfl * float(np.min(limits))
        dt = min(dt_max, t_final - times[-1], dt_cfl)
        water_source = np.zeros((ny, nx), dtype=float)
        for well, rate in zip(injection_wells, injection_water_rates):
            water_source[well["j"], well["i"]] += rate

        accepted = False
        for _ in range(40):
            sw_new = sw_old + dt * (water_source - water_out) / (phi * volume)
            if np.all(sw_new >= swi - 1e-10) and np.all(sw_new <= sw_max + 1e-10):
                accepted = True
                break
            dt *= 0.5
        if not accepted or dt <= np.finfo(float).eps * max(t_final, 1.0):
            print("não foi possível avançar a saturação dentro dos limites físicos")
            return
        saturation = np.clip(sw_new, swi, sw_max)
        tolerancia_saturacao = 1e-10 * (sw_max - swi)
        saturation[np.abs(saturation - swi) <= tolerancia_saturacao] = swi
        saturation[np.abs(saturation - sw_max) <= tolerancia_saturacao] = sw_max
        times.append(times[-1] + dt)
        pressure = np.concatenate((pressure, pressure_new[np.newaxis, :, :]), axis=0)
        pressures.append(pressure_new.copy())
        saturations.append(saturation.copy())
        producer_total.append(producer_rates)
        producer_water.append(producer_water_rates)
        producer_oil.append(producer_oil_rates)
        injection_total.append(injection_rates)
        injection_water.append(injection_water_rates)
        for side in face_data:
            boundary_out[side].append(boundary_fluxes[side])

    return {
        "x": x,
        "y": y,
        "t": np.asarray(times),
        "pressure": pressure,
        "saturation_water": np.asarray(saturations),
        "saturation_oil": 1.0 - np.asarray(saturations),
        "q_producer_total": np.asarray(producer_total),
        "q_producer_water": np.asarray(producer_water),
        "q_producer_oil": np.asarray(producer_oil),
        "q_injection_total": np.asarray(injection_total),
        "q_injection_water": np.asarray(injection_water),
        "q_boundary_out": {side: np.asarray(values) for side, values in boundary_out.items()},
    }
