"""Leitura do KMZ/KML de talhões e sugestão de pontos de apoio (p-mediana).

Versão 1: distância em linha reta. Quando houver a camada de carreadores,
basta trocar `dist_matrix` por distâncias pela rede (NetworkX).
"""
import io
import math
import re
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd


# ----------------------------------------------------------------- leitura
def _local(tag):
    return tag.split("}")[-1]


def _num(txt):
    try:
        return float(str(txt).replace(".", "").replace(",", ".")) if "," in str(txt) else float(txt)
    except (TypeError, ValueError):
        return float("nan")


def read_kml_bytes(raw: bytes, filename: str) -> bytes:
    if filename.lower().endswith(".kmz"):
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            name = next(n for n in z.namelist() if n.lower().endswith(".kml"))
            return z.read(name)
    return raw


def parse_talhoes(raw: bytes, filename: str = "x.kmz") -> pd.DataFrame:
    """Devolve um DataFrame com um talhão por linha (ignora o perímetro)."""
    root = ET.fromstring(read_kml_bytes(raw, filename))
    rows = []
    for pm in root.iter():
        if _local(pm.tag) != "Placemark":
            continue
        desc = ""
        rings = []
        for el in pm.iter():
            t = _local(el.tag)
            if t == "description":
                desc = el.text or ""
            elif t == "outerBoundaryIs":
                for c in el.iter():
                    if _local(c.tag) == "coordinates" and c.text:
                        pts = [tuple(map(float, p.split(",")[:2])) for p in c.text.split()]
                        if len(pts) >= 3:
                            rings.append(pts)
        attrs = dict(re.findall(r"<td>([^<]+)</td>\s*<td>([^<]*)</td>", desc))
        if not rings or not attrs.get("CD_TALHAO"):
            continue  # perímetro ou feição sem talhão
        rows.append(
            dict(
                chave=attrs.get("CHAVE") or attrs["CD_TALHAO"],
                talhao=attrs["CD_TALHAO"],
                fazenda=attrs.get("FAZENDA", ""),
                localidade=attrs.get("LOCALIDADE", ""),
                regime=attrs.get("REGIME", ""),
                ha=_num(attrs.get("AREA_HA")),
                rings=rings,
            )
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------- geometria
class Proj:
    """Projeção plana local (metros) — suficiente para uma fazenda."""

    def __init__(self, lon0, lat0):
        self.lon0, self.lat0 = lon0, lat0
        self.kx = 111320.0 * math.cos(math.radians(lat0))
        self.ky = 110574.0

    def fwd(self, lon, lat):
        return (lon - self.lon0) * self.kx, (lat - self.lat0) * self.ky

    def inv(self, x, y):
        return x / self.kx + self.lon0, y / self.ky + self.lat0


def _ring_centroid(xy):
    x, y = xy[:, 0], xy[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    a = cr.sum() / 2
    if abs(a) < 1e-9:
        return x.mean(), y.mean(), 0.0
    return ((x + x1) * cr).sum() / (6 * a), ((y + y1) * cr).sum() / (6 * a), abs(a)


def build_geometry(df: pd.DataFrame):
    """Centroides e candidatos (vértices dos talhões ≈ bordas/carreadores)."""
    allpts = np.array([p for rings in df["rings"] for r in rings for p in r])
    proj = Proj(allpts[:, 0].mean(), allpts[:, 1].mean())
    cents, cand = [], []
    for rings in df["rings"]:
        cx = cy = aw = 0.0
        for r in rings:
            xy = np.array([proj.fwd(lo, la) for lo, la in r])
            x, y, a = _ring_centroid(xy)
            cx, cy, aw = cx + x * a, cy + y * a, aw + a
            cand.extend(map(tuple, xy))
        cents.append((cx / aw, cy / aw) if aw else tuple(xy.mean(0)))
    cents = np.array(cents)
    cand = np.vstack([np.array(cand), cents])
    # remove candidatos quase duplicados (grade de 60 m)
    key = np.round(cand / 60.0).astype(int)
    _, idx = np.unique(key, axis=0, return_index=True)
    cand = cand[np.sort(idx)]
    return proj, cents, cand


def dist_matrix(cents, cand):
    """Distância em km (linha reta) talhão x candidato."""
    d = np.sqrt(((cents[:, None, :] - cand[None, :, :]) ** 2).sum(-1))
    return d / 1000.0


# --------------------------------------------------------------- otimização
def _cost(D, w, sel):
    return float((w * D[:, sel].min(1)).sum())


def solve_pmedian(D, w, pmax):
    """Heurística gulosa + trocas. Retorna {p: (lista_de_candidatos, custo t·km)}."""
    n, m = D.shape
    sel, results = [], {}
    cur = np.full(n, np.inf)
    for p in range(1, min(pmax, m) + 1):
        costs = (w[:, None] * np.minimum(cur[:, None], D)).sum(0)
        costs[sel] = np.inf
        j = int(costs.argmin())
        sel.append(j)
        cur = np.minimum(cur, D[:, j])
        # busca local por troca
        for _ in range(20):
            improved = False
            for k in range(len(sel)):
                rest = [s for i, s in enumerate(sel) if i != k]
                other = D[:, rest].min(1) if rest else np.full(n, np.inf)
                c = (w[:, None] * np.minimum(other[:, None], D)).sum(0)
                c[rest] = np.inf
                j2 = int(c.argmin())
                if c[j2] < _cost(D, w, sel) - 1e-9 and j2 not in sel:
                    sel[k] = j2
                    improved = True
            if not improved:
                break
        cur = D[:, sel].min(1)
        results[p] = (list(sel), _cost(D, w, sel))
    return results


def suggest_p(results):
    """Cotovelo da curva custo x nº de pontos (maior distância até a reta
    que liga o primeiro ao último ponto da curva, ambos normalizados)."""
    ps = np.array(sorted(results))
    if len(ps) < 3:
        return int(ps[-1])
    c = np.array([results[p][1] for p in ps])
    x = (ps - ps[0]) / (ps[-1] - ps[0])
    y = (c - c.min()) / (c.max() - c.min() or 1)
    # reta de (0, 1) a (1, 0): distância proporcional a |x + y - 1|
    return int(ps[np.argmax(np.abs(x + y - 1))])


def assign(D, sel):
    s = np.array(sel)
    k = D[:, s].argmin(1)
    return k, D[np.arange(len(D)), s[k]]
