import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import calculos as calc

st.set_page_config(page_title="Tarea 3 - Flexo-Compresión Columnas", layout="wide")
st.title("Diseño a Flexo-Compresión de Columnas de Hormigón Armado")
st.caption("IN1118C Hormigón Armado I — UCSC (ACI 318-19 / NCh430)")

# ==============================================================================
# PANEL LATERAL: DATOS DE ENTRADA GLOBALES
# ==============================================================================
st.sidebar.header("1. Geometría y Materiales")
b = st.sidebar.number_input("Ancho b [mm]", min_value=150.0, max_value=2000.0, value=300.0, step=10.0)
h = st.sidebar.number_input("Alto h [mm]", min_value=150.0, max_value=2000.0, value=500.0, step=10.0)
rec = st.sidebar.number_input("Recubrimiento al centroide d' [mm]", min_value=20.0, max_value=150.0, value=45.0, step=5.0)

fc = st.sidebar.number_input("f'c [MPa]", min_value=15.0, max_value=100.0, value=25.0, step=5.0)
fy = st.sidebar.number_input("fy [MPa]", min_value=200.0, max_value=700.0, value=420.0, step=10.0)
Es = st.sidebar.number_input("Es [MPa]", min_value=180000.0, max_value=220000.0, value=200000.0, step=5000.0)
ecu = st.sidebar.number_input("Deformación última εcu", min_value=0.002, max_value=0.025, value=0.003, step=0.0005, format="%.4f")

st.sidebar.header("2. Armadura Longitudinal")
n_capas = st.sidebar.number_input("Número de capas de acero", min_value=2, max_value=6, value=2, step=1)
diametros_disp = [10, 12, 16, 18, 20, 22, 25, 28, 32]

capas_acero = []
y_posiciones = np.linspace(h/2 - rec, -h/2 + rec, int(n_capas))

for i in range(int(n_capas)):
    c1, c2 = st.sidebar.columns(2)
    n_barras = c1.number_input(f"N° barras C{i+1}", min_value=1, max_value=12, value=3, key=f"nb_{i}")
    diam = c2.selectbox(f"φ [mm] C{i+1}", diametros_disp, index=4, key=f"db_{i}")
    area_capa = n_barras * (np.pi * (diam / 2.0)**2)
    capas_acero.append((y_posiciones[i], area_capa))

As_total = sum(c[1] for c in capas_acero)
cuantia = As_total / (b * h)
st.sidebar.info(f"**As total:** {As_total:.1f} mm² | **Cuantía ρ:** {cuantia*100:.2f}%")

# ==============================================================================
# PESTAÑAS PRINCIPALES
# ==============================================================================
tabA, tabB = st.tabs(["Pestaña A: Análisis No Lineal M(φ) y P(M)", "Pestaña B: Diseño Normativo (Whitney)"])

# ------------------------------------------------------------------------------
# PESTAÑA A
# ------------------------------------------------------------------------------
with tabA:
    col_cfg, col_graf = st.columns([1, 2.3])
    
    with col_cfg:
        st.subheader("Modelos Constitutivos σ(ε)")
        mod_h = st.selectbox("Modelo Hormigón", ["Hognestad", "Mander"])
        traccion = st.checkbox("Incluir tracción (fr + tension stiffening)", value=False)
        
        params_conf = {"b": b, "h": h, "rec": rec, "s": 100.0, "d_est": 10.0, "fyh": 420.0}
        if mod_h == "Mander":
            params_conf["s"] = st.number_input("Separación estribos s [mm]", 30.0, 300.0, 100.0, 10.0)
            params_conf["d_est"] = st.number_input("Diámetro estribo [mm]", 6.0, 16.0, 10.0, 2.0)
            params_conf["fyh"] = st.number_input("fyh estribos [MPa]", 200.0, 600.0, 420.0, 20.0)
            
        mod_a = st.selectbox("Modelo Acero", ["Elastoplastico", "Bilineal", "Trilineal"])
        esh = st.number_input("εsh inicio endurecimiento", 0.003, 0.03, 0.010, 0.001, format="%.3f")
        Esh = st.number_input("Pendiente endurecimiento Esh [MPa]", 500.0, 15000.0, 3000.0, 500.0)
        esu = st.number_input("Deformación rotura acero εsu", 0.03, 0.15, 0.09, 0.01)
        
        # Vista previa leyes constitutivas
        e_prev_h = np.linspace(-0.001, ecu, 200)
        s_prev_h = calc.tension_hormigon(e_prev_h, fc, ecu, mod_h, traccion, params_conf)
        fig_prev = go.Figure()
        fig_prev.add_trace(go.Scatter(x=e_prev_h, y=s_prev_h, name="Hormigón"))
        fig_prev.update_layout(title="Vista previa σ-ε Hormigón", height=220, margin=dict(l=10,r=10,t=35,b=10))
        st.plotly_chart(fig_prev, use_container_width=True)

    with col_graf:
        P_max_est = (0.85 * fc * b * h + As_total * fy) / 1e3
        P_min_est = -(As_total * fy) / 1e3
        
        P_kN = st.slider("Carga Axial Aplicada P [kN]", float(round(P_min_est*0.9, 0)), float(round(P_max_est*0.9, 0)), 300.0, 10.0)
        razon_axial = (P_kN * 1e3) / (fc * b * h)
        
        phis, Ms, hitos = calc.calcular_M_phi(
            b, h, capas_acero, fc, fy, Es, ecu, P_kN * 1e3,
            mod_h, traccion, params_conf, mod_a, esh, Esh, esu
        )
        
        # Gráfico 1: M(phi)
        fig_Mphi = go.Figure()
        fig_Mphi.add_trace(go.Scatter(x=phis * 1e3, y=Ms, mode="lines", name="Curva M(φ)", line=dict(width=3)))
        
        nombres_hitos = {"cr": "Agrietamiento (Mcr)", "y": "Fluencia (My)", "max": "Máximo (Mmáx)", "u": "Último (Mu)"}
        for k, label in nombres_hitos.items():
            if hitos[k] is not None:
                fig_Mphi.add_trace(go.Scatter(
                    x=[hitos[k][0] * 1e3], y=[hitos[k][1]], mode="markers+text",
                    text=[label], textposition="top center", marker=dict(size=9), name=label
                ))
                
        ductilidad = (hitos["u"][0] / hitos["y"][0]) if (hitos["u"] and hitos["y"] and hitos["y"][0] > 0) else 0.0
        fig_Mphi.update_layout(
            title=f"Curva M(φ) | P = {P_kN:.1f} kN | P/(f'c·Ag) = {razon_axial:.3f} | Ductilidad μφ = {ductilidad:.2f}",
            xaxis_title="Curvatura φ [1/m] (x10⁻³ 1/mm)", yaxis_title="Momento M [kN·m]", height=360
        )
        st.plotly_chart(fig_Mphi, use_container_width=True)
        
        # Gráfico 2: Envolvente P(M) por fibras con vínculo visual
        M_env, P_env = calc.envolvente_PM_fibras(
            b, h, capas_acero, fc, fy, Es, ecu, mod_h, traccion, params_conf, mod_a, esh, Esh, esu
        )
        fig_PM_fib = go.Figure()
        fig_PM_fib.add_trace(go.Scatter(x=M_env, y=P_env, mode="lines+markers", name="Envolvente Fibras P(M)"))
        if hitos["max"] is not None:
            fig_PM_fib.add_trace(go.Scatter(
                x=[hitos["max"][1]], y=[P_kN], mode="markers",
                marker=dict(size=14, color="red", symbol="star"),
                name=f"Punto Operación ({hitos['max'][1]:.1f} kN·m, {P_kN:.1f} kN)"
            ))
        fig_PM_fib.update_layout(
            title="Diagrama de Interacción P(M) por Fibras (Vínculo en tiempo real)",
            xaxis_title="Momento Máximo Mmáx [kN·m]", yaxis_title="Carga Axial P [kN]", height=360
        )
        st.plotly_chart(fig_PM_fib, use_container_width=True)

        # Exportación CSV
        df_mphi = pd.DataFrame({"Curvatura_1_mm": phis, "Momento_kNm": Ms})
        st.download_button("Descargar resultados M(φ) en CSV", df_mphi.to_csv(index=False), "curva_M_phi.csv", "text/csv")

# ------------------------------------------------------------------------------
# PESTAÑA B
# ------------------------------------------------------------------------------
with tabB:
    st.subheader("Diagrama de Interacción Normativo ACI 318-19 / NCh430")
    res_w = calc.diagrama_whitney(b, h, capas_acero, fc, fy, Es)
    
    c_opt, c_grafB = st.columns([1, 2.3])
    with c_opt:
        superponer = st.checkbox("Superponer curva P(M) por fibras (Pestaña A)", value=True)
        st.markdown("**Verificar Solicitación $(P_u, M_u)$**")
        Pu_in = st.number_input("Carga última Pu [kN]", value=450.0, step=25.0)
        Mu_in = st.number_input("Momento último Mu [kN·m]", value=120.0, step=10.0)
        st.metric("Compresión Pura Nominal P0", f"{res_w['P0']:.1f} kN")
        st.metric("Compresión Máxima Pn,máx", f"{res_w['Pn_max']:.1f} kN")

    with c_grafB:
        fig_w = go.Figure()
        fig_w.add_trace(go.Scatter(x=res_w["Mn"], y=res_w["Pn"], mode="lines", name="Nominal Pn(Mn)"))
        fig_w.add_trace(go.Scatter(x=res_w["phi_Mn"], y=res_w["phi_Pn"], mode="lines", name="Diseño φPn(φMn)", line=dict(width=3)))
        
        if superponer:
            fig_w.add_trace(go.Scatter(x=M_env, y=P_env, mode="lines", name="Fibras P(M) (Pestaña A)", line=dict(dash="dash")))
            
        fig_w.add_trace(go.Scatter(
            x=[Mu_in], y=[Pu_in], mode="markers",
            marker=dict(size=12, color="crimson", symbol="diamond"), name="Solicitación (Mu, Pu)"
        ))
        fig_w.update_layout(
            title=f"Diagrama de Interacción (β1 = {res_w['beta1']:.2f})",
            xaxis_title="Momento [kN·m]", yaxis_title="Carga Axial [kN]", height=500
        )
        st.plotly_chart(fig_w, use_container_width=True)
        
        df_w = pd.DataFrame({"Mn_kNm": res_w["Mn"], "Pn_kN": res_w["Pn"], "phi_Mn_kNm": res_w["phi_Mn"], "phi_Pn_kN": res_w["phi_Pn"]})
        st.download_button("Descargar diagrama Whitney en CSV", df_w.to_csv(index=False), "diagrama_whitney.csv", "text/csv")
