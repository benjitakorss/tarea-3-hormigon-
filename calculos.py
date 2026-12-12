import numpy as np
from scipy.optimize import brentq

# ==============================================================================
# 1. MODELOS CONSTITUTIVOS (Compresión +, Tracción -)
# ==============================================================================

def tension_hormigon(eps, fc, ecu, modelo="Hognestad", traccion=False, params_conf=None):
    """
    Calcula la tensión del hormigón (MPa) dada una deformación unitaria eps.
    """
    eps = np.asarray(eps, dtype=float)
    sigma = np.zeros_like(eps)
    
    # --- ZONA DE COMPRESIÓN (eps > 0) ---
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

    # --- ZONA DE TRACCIÓN (eps < 0) ---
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
    """
    Calcula la tensión del acero (MPa) dada una deformación unitaria eps.
    """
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
                   mod
