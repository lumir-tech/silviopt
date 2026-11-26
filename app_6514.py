import math

import folium
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

import core

st.set_page_config(page_title="Pontos de apoio – calcário e adubação", layout="wide")
st.title("Pontos de apoio para calcário e adubação")
st.caption("Versão 1: distância em linha reta. Com a camada de carreadores, passa a usar a rede de estradas.")

PALETA = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4",
          "#f032e6", "#9a6324", "#808000", "#008080", "#000075", "#800000"]

# ------------------------------------------------------------- entradas
with st.sidebar:
    st.header("1. Dados")
    arq = st.file_uploader("KMZ/KML dos talhões", type=["kmz", "kml"])
    produto = st.text_input("Produto", "Calcário dolomítico")
    dose_padrao = st.number_input("Dose padrão (t/ha)", 0.0, 50.0, 2.0, 0.1)
    dose_arq = st.file_uploader("Doses por talhão (CSV/XLSX: CHAVE, DOSE)", type=["csv", "xlsx"])
    cap = st.number_input("Capacidade do caminhão (t)", 0.0, 100.0, 20.0, 1.0)
    st.header("2. Pontos")
    pmax = st.slider("Máximo de pontos a testar", 2, 20, 10)

if not arq:
    st.info("Envie o KMZ dos talhões na barra lateral para começar.")
    st.stop()


@st.cache_data(show_spinner="Lendo o arquivo...")
def carregar(raw, nome):
    return core.parse_talhoes(raw, nome)


df = carregar(arq.getvalue(), arq.name)
if df.empty:
    st.error("Não encontrei talhões no arquivo (precisa do atributo CD_TALHAO).")
    st.stop()

faz = st.sidebar.selectbox("Fazenda", sorted(df["fazenda"].unique()))
g = df[df["fazenda"] == faz].reset_index(drop=True)
g["dose_t_ha"] = dose_padrao

if dose_arq is not None:
    d = pd.read_csv(dose_arq, sep=None, engine="python") if dose_arq.name.endswith(".csv") else pd.read_excel(dose_arq)
    d.columns = [c.strip().upper() for c in d.columns]
    d["DOSE"] = pd.to_numeric(d["DOSE"].astype(str).str.replace(",", "."), errors="coerce")
    mapa = dict(zip(d["CHAVE"].astype(str), d["DOSE"]))
    g["dose_t_ha"] = g["chave"].map(mapa).fillna(dose_padrao)

st.subheader(f"{faz}: doses por talhão")
st.caption("Edite a dose direto na tabela, se precisar.")
ed = st.data_editor(
    g[["chave", "localidade", "regime", "ha", "dose_t_ha"]],
    disabled=["chave", "localidade", "regime", "ha"],
    hide_index=True, use_container_width=True, height=250,
)
g["dose_t_ha"] = ed["dose_t_ha"].values
g["ton"] = g["ha"] * g["dose_t_ha"]
st.write(f"**{len(g)} talhões · {g.ha.sum():,.1f} ha · {g.ton.sum():,.1f} t de {produto.lower()}**")

# ------------------------------------------------------------- cálculo
proj, cents, cand = core.build_geometry(g)
D = core.dist_matrix(cents, cand)
w = g["ton"].values
res = core.solve_pmedian(D, w, pmax)
p_sug = core.suggest_p(res)

st.subheader("Quantos pontos?")
curva = pd.DataFrame({"pontos": list(res), "t·km": [round(v[1]) for v in res.values()]}).set_index("pontos")
c1, c2 = st.columns([2, 1])
c1.line_chart(curva)
p = c2.number_input("Nº de pontos", 1, len(res), p_sug)
c2.caption(f"Sugestão pelo cotovelo da curva: **{p_sug}**")
base = res[1][1]
c2.metric("Redução de t·km vs. 1 ponto", f"{(1 - res[p][1] / base) * 100:.0f}%" if base else "-")

sel, custo = res[p]
k, dist = core.assign(D, sel)
g["ponto"] = k + 1
g["dist_km"] = dist
if cap > 0:
    g["viagens"] = np.ceil(g["ton"] / cap).astype(int)
    g["km_rodados"] = g["viagens"] * 2 * g["dist_km"]

pontos = []
for i, j in enumerate(sel):
    lon, lat = proj.inv(*cand[j])
    m = g["ponto"] == i + 1
    t_i = g.loc[m, "ton"].sum()
    pontos.append(dict(
        ponto=i + 1, lat=round(lat, 6), lon=round(lon, 6), talhoes=int(m.sum()),
        ton=round(t_i, 1),
        dist_media_km=round((g.loc[m, "ton"] * g.loc[m, "dist_km"]).sum() / t_i, 2) if t_i else 0,
    ))
pontos = pd.DataFrame(pontos)

# ------------------------------------------------------------- mapa
m = folium.Map(location=[pontos.lat.mean(), pontos.lon.mean()], zoom_start=13, tiles=None)
folium.TileLayer("OpenStreetMap", name="Mapa").add_to(m)
folium.TileLayer(
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    attr="Esri", name="Satélite", show=False).add_to(m)
for _, r in g.iterrows():
    cor = PALETA[(r["ponto"] - 1) % len(PALETA)]
    for ring in df.loc[df.chave == r["chave"], "rings"].iloc[0]:
        folium.Polygon(
            [(la, lo) for lo, la in ring], color=cor, weight=1, fill=True, fill_opacity=0.45,
            tooltip=f"{r['chave']} · {r['ha']:.1f} ha · {r['ton']:.1f} t · ponto {r['ponto']} · {r['dist_km']:.2f} km",
        ).add_to(m)
for _, r in pontos.iterrows():
    folium.Marker(
        [r.lat, r.lon], tooltip=f"Ponto {r.ponto}: {r.ton} t",
        icon=folium.DivIcon(html=f'<div style="background:{PALETA[(r.ponto-1)%len(PALETA)]};color:#fff;'
                                 f'border:2px solid #fff;border-radius:50%;width:26px;height:26px;'
                                 f'text-align:center;line-height:22px;font-weight:bold">{r.ponto}</div>'),
    ).add_to(m)
folium.LayerControl().add_to(m)
st.subheader("Mapa")
st_folium(m, height=520, use_container_width=True, returned_objects=[])

# ------------------------------------------------------------- resultados
st.subheader("Pontos sugeridos")
st.dataframe(pontos, hide_index=True, use_container_width=True)
st.subheader("Talhão → ponto")
cols = ["chave", "ha", "dose_t_ha", "ton", "ponto", "dist_km"] + (["viagens", "km_rodados"] if cap > 0 else [])
st.dataframe(g[cols].round(2), hide_index=True, use_container_width=True)
if cap > 0:
    st.write(f"**Total estimado:** {g.viagens.sum()} viagens · {g.km_rodados.sum():,.0f} km rodados (ida e volta).")

b1, b2 = st.columns(2)
b1.download_button("Baixar pontos (CSV)", pontos.to_csv(index=False).encode("utf-8"), "pontos.csv")
b2.download_button("Baixar talhões (CSV)", g[cols].to_csv(index=False).encode("utf-8"), "talhoes_ponto.csv")
