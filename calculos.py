import numpy as np
from scipy.optimize import brentq

# ==============================================================================
# 1. MODELOS CONSTITUTIVOS (Compresión +, Tracción -)
# ==============================================================================

def tension_hormigon(eps, fc, ecu, modelo="Hognestad", traccion=False, params_conf=None):
    eps = np.asarray(eps, dtype=float)
    sigma = np.zeros_like(eps)
    
    comp = eps > 0
    ec = eps[comp]
    
    if modelo == "Hognestad":
        Ec = 4700.0 * np.sqrt(fc)
        eps0 = 2.0 * fc / Ec
        
        rama1 = ec <= eps0
        rama2 = (ec > eps0) & (ec <= ecu)
        
        sc = np.zeros_like(ec)
        sc[rama1] = fc * (2.0 * (ec[rama1] / eps0) - (ec[rama1] / eps0)**2)
        sc[rama2] = fc * (1.0 - 0.15 * ((ec[rama2] - eps0) / max(ecu - eps0, 1e-6)))
        sigma[comp] = sc

    elif modelo == "Mander":
        b = params_conf["b"]
        h = params_conf["h"]
        rec = params_conf["rec"]
        s = params_conf["s"]
        d_est = params_conf["d_est"]
        fyh = params_conf["fyh"]
        
        bc = b - 2 * rec
        dc = h - 2 * rec
        Ash = 2 * (np.pi * (d_est / 2)**2)
        
        ke = 0.75 * (1 - s / (2 * bc)) * (1 - s / (2 * dc))
        ke = max(ke, 0.1)
        rho_s = Ash / (s * max(bc, dc))
        fl_eff = ke * rho_s * fyh
        
        fcc = fc * (-1.254 + 2.254 * np.sqrt(1 + 7.94 * fl_eff / fc) - 2 * fl_eff / fc)
        Ec = 4700.0 * np.sqrt(fc)
        eps0 = 0.002
        eps_cc = eps0 * (1 + 5 * (fcc / fc - 1))
        Esec = fcc / eps_cc
        r = Ec / max(Ec - Esec, 1e-6)
        
        valid = ec <= ecu
        x = ec[valid] / eps_cc
        sc = np.zeros_like(ec)
        sc[valid] = (fcc * x * r) / (r - 1 + x**r)
        sigma[comp] = sc

    if traccion:
        trac = eps < 0
        et = np.abs(eps[trac])
        fr = 0.62 * np.sqrt(fc)
        Ec = 4700.0 * np.sqrt(fc)
        eps_cr = fr / Ec
        
        st = np.zeros_like(et)
        pre_cr = et <= eps_cr
        post_cr = et > eps_cr
        
        st[pre_cr] = -Ec * et[pre_cr]
        st[post_cr] = -fr * np.exp(-1000.0 * (et[post_cr] - eps_cr))
        sigma[trac] = st

    return sigma


def tension_acero(eps, fy, Es, modelo="Elastoplastico", esh=0.01, Esh=3000.0, esu=0.09):
    eps = np.asarray(eps, dtype=float)
    signo = np.sign(eps)
    e_abs = np.abs(eps)
    ey = fy / Es
    sigma = np.zeros_like(e_abs)
    
    if modelo == "Elastoplastico":
        sigma = np.minimum(e_abs * Es, fy)
        
    elif modelo == "Bilineal":
        elast = e_abs <= ey
        plast = (e_abs > ey) & (e_abs <= esu)
        sigma[elast] = e_abs[elast] * Es
        sigma[plast] = fy + Esh * (e_abs[plast] - ey)
        
    elif modelo == "Trilineal":
        elast = e_abs <= ey
        plat = (e_abs > ey) & (e_abs <= esh)
        hard = (e_abs > esh) & (e_abs <= esu)
        sigma[elast] = e_abs[elast] * Es
        sigma[plat] = fy
        sigma[hard] = fy + Esh * (e_abs[hard] - esh)
        
    return signo * sigma


# ==============================================================================
# 2. ANÁLISIS NO LINEAL POR FIBRAS: CURVA M(phi) Y ENVOLVENTE P(M)
# ==============================================================================

def calcular_M_phi(b, h, capas_acero, fc, fy, Es, ecu, P_ap_N,
                   mod_h="Hognestad", traccion=False, params_conf=None,
                   mod_a="Elastoplastico", esh=0.01, Esh=3000.0, esu=0.09,
                   n_fibras=150):
    dy = h / n_fibras
    y_fibras = np.linspace(-h/2 + dy/2, h/2 - dy/2, n_fibras)
    A_fibra = b * dy
    
    y_acero = np.array([c[0] for c in capas_acero])
    A_acero = np.array([c[1] for c in capas_acero])
    
    phi_max_est = (ecu + 0.015) / h
    phis = np.linspace(1e-8, phi_max_est, 120)
    
    res_phi, res_M = [0.0], [0.0]
    hitos = {"cr": None, "y": None, "max": None, "u": None}
    
    ey = fy / Es
    fr = 0.62 * np.sqrt(fc)
    Ec = 4700.0 * np.sqrt(fc)
    eps_cr = fr / Ec

    for phi in phis:
        def eq_axial(eps_c):
            eps_f = eps_c + phi * y_fibras
            sig_f = tension_hormigon(eps_f, fc, ecu, mod_h, traccion, params_conf)
            F_conc = np.sum(sig_f * A_fibra)
            
            eps_s = eps_c + phi * y_acero
            sig_s = tension_acero(eps_s, fy, Es, mod_a, esh, Esh, esu)
            F_steel = np.sum(sig_s * A_acero)
            return F_conc + F_steel - P_ap_N

        try:
            eps_c_sol = brentq(eq_axial, -0.05, ecu + 0.05, xtol=1e-7)
        except ValueError:
            break

        eps_f = eps_c_sol + phi * y_fibras
        eps_s = eps_c_sol + phi * y_acero
        
        if np.max(eps_f) > ecu or np.max(np.abs(eps_s)) > esu:
            break

        sig_f = tension_hormigon(eps_f, fc, ecu, mod_h, traccion, params_conf)
        sig_s = tension_acero(eps_s, fy, Es, mod_a, esh, Esh, esu)
        
        M_Nmm = np.sum(sig_f * A_fibra * y_fibras) + np.sum(sig_s * A_acero * y_acero)
        M_kNm = M_Nmm / 1e6
        
        res_phi.append(phi)
        res_M.append(M_kNm)
        
        if hitos["cr"] is None and np.min(eps_f) <= -eps_cr:
            hitos["cr"] = (phi, M_kNm)
        if hitos["y"] is None and np.min(eps_s) <= -ey:
            hitos["y"] = (phi, M_kNm)

    res_phi = np.array(res_phi)
    res_M = np.array(res_M)
    
    if len(res_M) > 1:
        idx_max = np.argmax(res_M)
        hitos["max"] = (res_phi[idx_max], res_M[idx_max])
        hitos["u"] = (res_phi[-1], res_M[-1])
        
    return res_phi, res_M, hitos


def envolvente_PM_fibras(b, h, capas_acero, fc, fy, Es, ecu,
                         mod_h="Hognestad", traccion=False, params_conf=None,
                         mod_a="Elastoplastico", esh=0.01, Esh=3000.0, esu=0.09):
    As_tot = sum(c[1] for c in capas_acero)
    P_min = -As_tot * fy * 0.98
    P_max = (0.85 * fc * (b * h - As_tot) + As_tot * fy) * 0.98
    
    cargas_P = np.linspace(P_min, P_max, 28)
    P_list, M_list = [], []
    
    for P_val in cargas_P:
        _, M_arr, hitos = calcular_M_phi(
            b, h, capas_acero, fc, fy, Es, ecu, P_val,
            mod_h, traccion, params_conf, mod_a, esh, Esh, esu, n_fibras=100
        )
        if hitos["max"] is not None:
            P_list.append(P_val / 1e3)
            M_list.append(hitos["max"][1])
            
    return np.array(M_list), np.array(P_list)


# ==============================================================================
# 3. DISEÑO NORMATIVO ACI 318-19 / NCh430 (BLOQUE DE WHITNEY)
# ==============================================================================

def diagrama_whitney(b, h, capas_acero, fc, fy, Es):
    ecu = 0.003
    ey = fy / Es
    
    if fc <= 28.0:
        beta1 = 0.85
    else:
        beta1 = max(0.85 - 0.05 * (fc - 28.0) / 7.0, 0.65)
        
    d_capas = np.array([h/2 - c[0] for c in capas_acero])
    A_capas = np.array([c[1] for c in capas_acero])
    d_max = np.max(d_capas)
    As_tot = np.sum(A_capas)
    
    P0 = (0.85 * fc * (b * h - As_tot) + As_tot * fy) / 1e3
    Pn_max = 0.80 * P0
    
    c_vals = np.concatenate([
        np.linspace(1e-3, d_max, 80),
        np.linspace(d_max, 3.0 * h, 50)
    ])
    
    Pn_arr, Mn_arr, phi_Pn_arr, phi_Mn_arr = [], [], [], []
    
    for c in c_vals:
        a = min(beta1 * c, h)
        Cc = 0.85 * fc * a * b
        y_cc = h/2 - a/2
        
        eps_s = ecu * (c - d_capas) / c
        fs = np.clip(eps_s * Es, -fy, fy)
        Fs = fs * A_capas
        y_s = h/2 - d_capas
        
        Pn = (Cc + np.sum(Fs)) / 1e3
        Mn = (Cc * y_cc + np.sum(Fs * y_s)) / 1e6
        
        eps_t = -np.min(eps_s)
        if eps_t <= ey:
            phi = 0.65
        elif eps_t >= 0.005:
            phi = 0.90
        else:
            phi = 0.65 + 0.25 * (eps_t - ey) / (0.005 - ey)
            
        Pn_arr.append(Pn)
        Mn_arr.append(max(Mn, 0.0))
        phi_Pn_arr.append(min(phi * Pn, 0.65 * Pn_max))
        phi_Mn_arr.append(phi * max(Mn, 0.0))
        
    return {
        "Pn": np.array(Pn_arr),
        "Mn": np.array(Mn_arr),
        "phi_Pn": np.array(phi_Pn_arr),
        "phi_Mn": np.array(phi_Mn_arr),
        "P0": P0,
        "Pn_max": Pn_max,
        "beta1": beta1
    }
