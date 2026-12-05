"""
AceroCalc — Aplicación Streamlit para el cálculo del factor de longitud efectiva (K)
y verificación de columnas de acero a compresión (AISC 360 Apéndice 7 y Capítulo E, Secc. E3).
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pandas as pd
import streamlit as st

from steel_k_core import (
    AISC_PROFILES,
    PRESETS,
    STEEL_GRADES,
    calc_aisc_compression,
    calc_k_dumonteil,
    calc_k_exact,
    find_profile,
    from_inches,
    get_girder_alpha,
    joint_label,
    make_member,
    nomogram_y_from_g,
    nomogram_y_from_k,
    solve_frame,
    to_inches,
)

st.set_page_config(
    page_title="AceroCalc · Factor K y Compresión AISC 360",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROFILE_NAMES = [p["name"] for p in AISC_PROFILES]


def fmt(val: float, decimals: int = 2) -> str:
    if not math.isfinite(val):
        return "∞"
    return f"{val:.{decimals}f}"


def init_state() -> None:
    if "preset_loaded" not in st.session_state:
        load_preset_into_state("ej1_aisc")
        st.session_state.preset_loaded = True


def load_preset_into_state(preset_id: str) -> None:
    preset = copy.deepcopy(PRESETS[preset_id])
    st.session_state.active_preset = preset_id
    st.session_state.frame = {
        "unitLength": preset["unitLength"],
        "braced": preset["braced"],
        "axis": preset["axis"],
        "bays": preset["bays"],
        "stories": preset["stories"],
        "supports": preset["supports"],
        "columns": preset["columns"],
        "beams": preset["beams"],
    }
    st.session_state.selected_col_id = preset["selectedColId"]
    cc = preset["compressionCheck"]
    st.session_state.e3_cfg = {
        "Fy": cc["Fy"],
        "E": cc["E"],
        "checkAxis": cc["checkAxis"],
        "PD": cc["PD"],
        "PL": cc["PL"],
    }


def resize_frame_state(n_bays: int, n_stories: int) -> None:
    f = st.session_state.frame
    while len(f["bays"]) < n_bays:
        f["bays"].append(f["bays"][-1] if f["bays"] else 20.0)
    f["bays"] = f["bays"][:n_bays]

    while len(f["stories"]) < n_stories:
        f["stories"].append(f["stories"][-1] if f["stories"] else 12.0)
    f["stories"] = f["stories"][:n_stories]

    n_cols = n_bays + 1
    while len(f["supports"]) < n_cols:
        f["supports"].append({"type": "fixed", "customG": 1.0})
    f["supports"] = f["supports"][:n_cols]

    def_col = f["columns"][0][0]["profileName"] if f["columns"] else "W14x30"
    def_beam = f["beams"][0][0]["profileName"] if f["beams"] else "W12x14"

    new_cols: List[List[Dict[str, Any]]] = []
    new_beams: List[List[Dict[str, Any]]] = []
    for st_idx in range(n_stories):
        row_c = f["columns"][st_idx] if st_idx < len(f["columns"]) else []
        while len(row_c) < n_cols:
            row_c.append(make_member(def_col))
        new_cols.append(row_c[:n_cols])

        row_b = f["beams"][st_idx] if st_idx < len(f["beams"]) else []
        while len(row_b) < n_bays:
            row_b.append(make_member(def_beam))
        new_beams.append(row_b[:n_bays])

    f["columns"] = new_cols
    f["beams"] = new_beams


def draw_frame_figure(frame_cfg: Dict[str, Any], sol: Dict[str, Any], selected_col_id: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=140)
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#0a101f")

    bays = frame_cfg["bays"]
    stories = frame_cfg["stories"]
    unit = frame_cfg["unitLength"]
    n_stories = len(stories)
    n_bays = len(bays)

    x_cols = [0.0]
    for b in bays:
        x_cols.append(x_cols[-1] + b)
    y_lvls = [0.0]
    for s in stories:
        y_lvls.append(y_lvls[-1] + s)

    total_w = x_cols[-1]
    total_h = y_lvls[-1]

    # Arriostramiento
    if frame_cfg["braced"]:
        for st_i in range(n_stories):
            for b_i in range(n_bays):
                ax.plot([x_cols[b_i], x_cols[b_i + 1]], [y_lvls[st_i], y_lvls[st_i + 1]],
                        linestyle="--", color="#334155", linewidth=1.3, zorder=1)
                ax.plot([x_cols[b_i + 1], x_cols[b_i]], [y_lvls[st_i], y_lvls[st_i + 1]],
                        linestyle="--", color="#334155", linewidth=1.3, zorder=1)

    # Trabes
    for st_i in range(n_stories):
        y = y_lvls[st_i + 1]
        for b_i in range(n_bays):
            x1, x2 = x_cols[b_i], x_cols[b_i + 1]
            beam = frame_cfg["beams"][st_i][b_i]
            ax.plot([x1, x2], [y, y], color="#64748b", linewidth=3.5, solid_capstyle="round", zorder=2)
            ax.text(
                0.5 * (x1 + x2),
                y + 0.025 * total_h,
                beam["profileName"],
                color="#cbd5e1",
                fontsize=8,
                ha="center",
                va="bottom",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#0f172a", edgecolor="#334155", lw=0.8),
                zorder=5,
            )

    # Columnas
    for c_res in sol["columns"]:
        st_i = c_res["story"]
        c_i = c_res["colLine"]
        x = x_cols[c_i]
        y1, y2 = y_lvls[st_i], y_lvls[st_i + 1]
        is_sel = c_res["id"] == selected_col_id
        color = "#38bdf8" if is_sel else "#e2e8f0"
        lw = 4.5 if is_sel else 3.0
        ax.plot([x, x], [y1, y2], color=color, linewidth=lw, solid_capstyle="round", zorder=3)

        ax.text(
            x,
            0.5 * (y1 + y2),
            f"K={fmt(c_res['K_dumonteil'], 2)}\n{c_res['profileName']}",
            color="#ffffff",
            fontsize=7.8,
            fontweight="bold" if is_sel else "normal",
            ha="center",
            va="center",
            bbox=dict(
                boxstyle="round,pad=0.28",
                facecolor="#0284c7" if is_sel else "#1e293b",
                edgecolor="#38bdf8" if is_sel else "#475569",
                lw=1.1,
            ),
            zorder=6,
        )

    # Nudos y apoyos
    for lvl in range(n_stories + 1):
        for c_i in range(n_bays + 1):
            x, y = x_cols[c_i], y_lvls[lvl]
            lbl = joint_label(lvl, c_i, n_stories)
            j_info = sol["joints"][lvl][c_i]
            if lvl == 0:
                sup_type = frame_cfg["supports"][c_i]["type"]
                marker = "^" if sup_type in ("pinned", "ideal_pinned") else "s"
                ax.scatter([x], [y], marker=marker, s=90, color="#94a3b8", zorder=4)
                ax.text(x, y - 0.055 * total_h, f"G={fmt(j_info['G'], 1)}", color="#94a3b8",
                        fontsize=7.5, ha="center", va="top")
            else:
                ax.scatter([x], [y], s=36, facecolor="#0f172a", edgecolor="#38bdf8", linewidth=1.4, zorder=4)

            ax.text(x - 0.02 * total_w, y + 0.018 * total_h, lbl, color="#38bdf8",
                    fontsize=9, fontweight="bold", ha="right", va="bottom", zorder=6)

    # Cotas
    dim_y = -0.12 * total_h
    for b_i, b_len in enumerate(bays):
        x1, x2 = x_cols[b_i], x_cols[b_i + 1]
        ax.annotate("", xy=(x2, dim_y), xytext=(x1, dim_y),
                    arrowprops=dict(arrowstyle="<->", color="#64748b", lw=1.0))
        ax.text(0.5 * (x1 + x2), dim_y + 0.015 * total_h, f"{b_len} {unit}",
                color="#94a3b8", fontsize=8, ha="center", va="bottom")

    dim_x = total_w + 0.08 * total_w
    for st_i, s_len in enumerate(stories):
        y1, y2 = y_lvls[st_i], y_lvls[st_i + 1]
        ax.annotate("", xy=(dim_x, y2), xytext=(dim_x, y1),
                    arrowprops=dict(arrowstyle="<->", color="#64748b", lw=1.0))
        ax.text(dim_x + 0.015 * total_w, 0.5 * (y1 + y2), f"{s_len} {unit}",
                color="#94a3b8", fontsize=8, ha="left", va="center")

    ax.set_xlim(-0.12 * total_w, total_w + 0.20 * total_w)
    ax.set_ylim(-0.19 * total_h, total_h + 0.14 * total_h)
    ax.axis("off")
    fig.tight_layout()
    return fig


def draw_nomogram_figure(ga: float, gb: float, k_exact: float, k_dum: float, braced: bool) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.2, 6.4), dpi=140)
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#0a101f")

    x_a, x_k, x_b = 0.0, 1.0, 2.0
    for x in (x_a, x_k, x_b):
        ax.plot([x, x], [0.0, 1.0], color="#475569", linewidth=2.0)

    ax.text(x_a, 1.045, r"$G_A$", color="#e2e8f0", fontsize=13, fontweight="bold", ha="center")
    ax.text(x_k, 1.045, r"$K$", color="#38bdf8", fontsize=14, fontweight="bold", ha="center")
    ax.text(x_b, 1.045, r"$G_B$", color="#e2e8f0", fontsize=13, fontweight="bold", ha="center")

    g_ticks = (
        [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 2.0, 3.0, 5.0, 10.0, 50.0, math.inf]
        if braced
        else [0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 20.0, 50.0, 100.0, math.inf]
    )
    k_ticks = (
        [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
        if braced
        else [1.0, 1.2, 1.4, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0, 10.0, 20.0, math.inf]
    )

    for g in g_ticks:
        y = nomogram_y_from_g(g, braced)
        lbl = f"{g:g}" if math.isfinite(g) else "∞"
        ax.plot([x_a - 0.04, x_a + 0.02], [y, y], color="#64748b", lw=1.0)
        ax.text(x_a - 0.06, y, lbl, color="#94a3b8", fontsize=8, ha="right", va="center")
        ax.plot([x_b - 0.02, x_b + 0.04], [y, y], color="#64748b", lw=1.0)
        ax.text(x_b + 0.06, y, lbl, color="#94a3b8", fontsize=8, ha="left", va="center")

    for k in k_ticks:
        y = nomogram_y_from_k(k, braced)
        lbl = f"{k:g}" if math.isfinite(k) else "∞"
        ax.plot([x_k - 0.04, x_k + 0.04], [y, y], color="#38bdf8", lw=1.2)
        ax.text(x_k + 0.06, y, lbl, color="#cbd5e1", fontsize=8, ha="left", va="center")

    ya = nomogram_y_from_g(ga, braced)
    yb = nomogram_y_from_g(gb, braced)
    yk = nomogram_y_from_k(k_exact, braced)

    ax.plot([x_a, x_b], [ya, yb], linestyle="--", color="#f59e0b", linewidth=2.2, zorder=4)
    ax.scatter([x_a, x_b], [ya, yb], color="#f59e0b", s=60, zorder=5)
    ax.scatter([x_k], [yk], color="#38bdf8", s=75, zorder=6)
    ax.text(
        x_k - 0.07,
        yk,
        f"K={fmt(k_exact, 2)}",
        color="#ffffff",
        fontsize=9,
        fontweight="bold",
        ha="right",
        va="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#0284c7", edgecolor="#38bdf8"),
        zorder=7,
    )

    mode_str = "Ladeo impedido (Arriostrado)" if braced else "Ladeo no impedido (Marco rígido)"
    ax.set_title(f"Nomograma de Jackson & Moreland\n{mode_str}", color="#f1f5f9", fontsize=11, pad=12)
    ax.text(
        1.0,
        -0.06,
        f"G_A = {fmt(ga, 2)}   ·   G_B = {fmt(gb, 2)}   ·   K (Dumonteil) = {fmt(k_dum, 3)}   ·   K (Exacto) = {fmt(k_exact, 3)}",
        color="#94a3b8",
        fontsize=8.5,
        ha="center",
    )
    ax.set_xlim(-0.35, 2.35)
    ax.set_ylim(-0.09, 1.10)
    ax.axis("off")
    fig.tight_layout()
    return fig


def main() -> None:
    init_state()

    st.title("📐 AceroCalc · Factor de Longitud Efectiva (K) y Compresión AISC 360")
    st.caption(
        "Cálculo de K en miembros de acero sujetos a compresión mediante nomogramas de Jackson & Moreland, "
        "ecuaciones de Dumonteil (1992) y verificación AISC 360 Capítulo E (Sección E3)."
    )

    # Sidebar: Presets
    with st.sidebar:
        st.header("Ejemplos precargados")
        for pid, pdata in PRESETS.items():
            if st.button(pdata["title"], key=f"btn_preset_{pid}", width="stretch"):
                load_preset_into_state(pid)
                st.rerun()

        st.divider()
        st.markdown(
            "**Modo sin internet:** Esta app funciona 100% local ejecutando "
            "`streamlit run streamlit_app.py` (o abriendo `index.html`)."
        )

    tabs = st.tabs([
        "1. Pórtico 2D (Constructor)",
        "2. Columna Individual & Nomograma",
        "3. Revisión por Compresión (AISC E3)",
        "4. Fórmulas y Referencia",
    ])

    f = st.session_state.frame

    # --- TAB 1: PÓRTICO 2D ---
    with tabs[0]:
        col_left, col_main = st.columns([1.05, 2.0], gap="large")

        with col_left:
            st.subheader("Configuración del Pórtico")
            braced_label = st.radio(
                "Comportamiento lateral",
                ["No arriostrado (Ladeo libre)", "Arriostrado (Ladeo impedido)"],
                index=1 if f["braced"] else 0,
                horizontal=True,
            )
            f["braced"] = braced_label.startswith("Arriostrado")

            c_u1, c_u2 = st.columns(2)
            units = ["ft", "in", "m", "cm"]
            new_unit = c_u1.selectbox("Unidad de longitud", units, index=units.index(f["unitLength"]))
            if new_unit != f["unitLength"]:
                old_u = f["unitLength"]
                f["bays"] = [round(from_inches(to_inches(v, old_u), new_unit), 2) for v in f["bays"]]
                f["stories"] = [round(from_inches(to_inches(v, old_u), new_unit), 2) for v in f["stories"]]
                f["unitLength"] = new_unit

            axis_opt = c_u2.selectbox("Eje de pandeo en plano", ["x (Ix)", "y (Iy)"], index=0 if f["axis"] == "x" else 1)
            f["axis"] = "x" if axis_opt.startswith("x") else "y"

            c_n1, c_n2 = st.columns(2)
            nb = int(c_n1.number_input("Crujías (vanos)", min_value=1, max_value=5, value=len(f["bays"]), step=1))
            ns = int(c_n2.number_input("Niveles (pisos)", min_value=1, max_value=5, value=len(f["stories"]), step=1))
            if nb != len(f["bays"]) or ns != len(f["stories"]):
                resize_frame_state(nb, ns)

            with st.expander(f"Claros de vigas ({f['unitLength']})", expanded=True):
                for idx in range(len(f["bays"])):
                    f["bays"][idx] = float(
                        st.number_input(
                            f"Vano {idx + 1}",
                            min_value=0.5,
                            value=float(f["bays"][idx]),
                            step=0.5,
                            key=f"bay_{idx}",
                        )
                    )

            with st.expander(f"Alturas de entrepiso ({f['unitLength']})", expanded=True):
                for st_i in range(len(f["stories"]) - 1, -1, -1):
                    f["stories"][st_i] = float(
                        st.number_input(
                            f"Piso {st_i + 1}",
                            min_value=0.5,
                            value=float(f["stories"][st_i]),
                            step=0.5,
                            key=f"story_{st_i}",
                        )
                    )

            with st.expander("Apoyos en base (Nivel 0)", expanded=True):
                sup_labels = {
                    "fixed": "Empotrada (G=1.0)",
                    "pinned": "Articulada (G=10.0)",
                    "ideal_fixed": "Teórico Emp. (G=0)",
                    "ideal_pinned": "Teórico Art. (G=∞)",
                    "custom": "Personalizado",
                }
                sup_keys = list(sup_labels.keys())
                for c_i in range(len(f["supports"])):
                    lbl = joint_label(0, c_i, len(f["stories"]))
                    cur = f["supports"][c_i]["type"]
                    chosen = st.selectbox(
                        f"Base {lbl}",
                        sup_keys,
                        index=sup_keys.index(cur),
                        format_func=lambda k: sup_labels[k],
                        key=f"sup_{c_i}",
                    )
                    f["supports"][c_i]["type"] = chosen
                    if chosen == "custom":
                        f["supports"][c_i]["customG"] = float(
                            st.number_input(
                                f"G personalizado ({lbl})",
                                min_value=0.0,
                                value=float(f["supports"][c_i].get("customG", 1.0)),
                                step=0.1,
                                key=f"sup_g_{c_i}",
                            )
                        )

            with st.expander("Asignación global rápida de perfiles", expanded=False):
                g_col = st.selectbox("Todas las columnas", PROFILE_NAMES, index=PROFILE_NAMES.index("W14x30"))
                g_beam = st.selectbox("Todas las trabes", PROFILE_NAMES, index=PROFILE_NAMES.index("W12x14"))
                if st.button("Aplicar a todo el pórtico", width="stretch"):
                    for st_i in range(len(f["stories"])):
                        for c_i in range(len(f["bays"]) + 1):
                            f["columns"][st_i][c_i] = make_member(g_col)
                        for b_i in range(len(f["bays"])):
                            f["beams"][st_i][b_i] = make_member(g_beam)
                    st.rerun()

        # Resolver pórtico
        sol = solve_frame({
            "braced": f["braced"],
            "axis": f["axis"],
            "bays": [to_inches(b, f["unitLength"]) for b in f["bays"]],
            "stories": [to_inches(s, f["unitLength"]) for s in f["stories"]],
            "supports": f["supports"],
            "columns": f["columns"],
            "beams": f["beams"],
        })

        col_ids = [c["id"] for c in sol["columns"]]
        if st.session_state.selected_col_id not in col_ids:
            st.session_state.selected_col_id = col_ids[0]

        with col_main:
            col_names = {c["id"]: f"{c['name']} ({c['profileName']})" for c in sol["columns"]}
            sel_id = st.selectbox(
                "Columna seleccionada para inspección y edición",
                col_ids,
                index=col_ids.index(st.session_state.selected_col_id),
                format_func=lambda cid: col_names[cid],
            )
            st.session_state.selected_col_id = sel_id
            sel_col = next(c for c in sol["columns"] if c["id"] == sel_id)

            fig_frame = draw_frame_figure(f, sol, sel_id)
            st.pyplot(fig_frame, clear_figure=True)

            # Tabla resumen
            rows = []
            for c in sol["columns"]:
                l_disp = from_inches(c["L_in"], f["unitLength"])
                le_disp = from_inches(c["Le_dumonteil_in"], f["unitLength"]) if math.isfinite(c["Le_dumonteil_in"]) else math.inf
                rows.append({
                    "Columna": c["name"],
                    "Perfil": c["profileName"],
                    f"L ({f['unitLength']})": round(l_disp, 2),
                    "GA": fmt(c["GA"], 2),
                    "GB": fmt(c["GB"], 2),
                    "K (Dumonteil)": fmt(c["K_dumonteil"], 2),
                    "K (Exacto)": fmt(c["K_exact"], 3),
                    f"Le ({f['unitLength']})": fmt(le_disp, 2),
                })
            st.subheader("Resultados de todas las columnas")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

            # Editor rápido de la columna seleccionada + trabe asociada
            c_ed1, c_ed2 = st.columns(2)
            with c_ed1:
                st.markdown(f"**Editar columna {sel_col['name']}**")
                cur_mem = f["columns"][sel_col["story"]][sel_col["colLine"]]
                cur_idx = PROFILE_NAMES.index(cur_mem["profileName"]) if cur_mem["profileName"] in PROFILE_NAMES else 0
                new_col_prof = st.selectbox("Perfil de columna", PROFILE_NAMES, index=cur_idx, key="sel_col_prof")
                if new_col_prof != cur_mem["profileName"]:
                    f["columns"][sel_col["story"]][sel_col["colLine"]] = make_member(new_col_prof)
                    st.rerun()

                m1, m2, m3 = st.columns(3)
                k1, k2 = st.columns(2)
                k1.metric("K (Dumonteil)", fmt(sel_col["K_dumonteil"], 3))
                k2.metric("K (Exacto)", fmt(sel_col["K_exact"], 3))

            with c_ed2:
                st.markdown("**Editar trabes conectadas al nudo superior**")
                st_b = sel_col["story"]
                for b_i in range(len(f["bays"])):
                    b_mem = f["beams"][st_b][b_i]
                    b_idx = PROFILE_NAMES.index(b_mem["profileName"]) if b_mem["profileName"] in PROFILE_NAMES else 0
                    lbl_l = joint_label(st_b + 1, b_i, len(f["stories"]))
                    lbl_r = joint_label(st_b + 1, b_i + 1, len(f["stories"]))
                    nb_prof = st.selectbox(f"Trabe {lbl_l}–{lbl_r}", PROFILE_NAMES, index=b_idx, key=f"beam_prof_{st_b}_{b_i}")
                    if nb_prof != b_mem["profileName"]:
                        f["beams"][st_b][b_i] = make_member(nb_prof, end_condition=b_mem["endCondition"], axial_ratio=b_mem["axialRatio"])
                        st.rerun()

            # Desglose paso a paso de la columna seleccionada
            with st.expander("Memoria de cálculo de G_A, G_B y K para la columna seleccionada", expanded=True):
                ja, jb = sel_col["jointA"], sel_col["jointB"]
                st.markdown(
                    f"- **Nudo inferior:** $G_A = {fmt(sel_col['GA'], 3)}$"
                    + (" *(Apoyo en base)*" if ja["isSupport"] else "")
                )
                if not jb["isSupport"]:
                    num_str = " + ".join(f"{t['I']}/{fmt(from_inches(t['L'], f['unitLength']), 2)}" for t in jb["colTerms"])
                    den_str = " + ".join(f"{t['I']}/{fmt(from_inches(t['L'], f['unitLength']), 2)}" for t in jb["girTerms"])
                    st.latex(rf"G_B = \frac{{{num_str}}}{{{den_str}}} = {fmt(sel_col['GB'], 3)}")
                st.latex(
                    rf"K_{{\text{{Dumonteil}}}} = {fmt(sel_col['K_dumonteil'], 4)} \quad | \quad "
                    rf"K_{{\text{{Exacto}}}} = {fmt(sel_col['K_exact'], 4)}"
                )

    # --- TAB 2: COLUMNA INDIVIDUAL & NOMOGRAMA ---
    with tabs[1]:
        s_left, s_right = st.columns([1.0, 1.3], gap="large")
        with s_left:
            st.subheader("Cálculo Directo de K")
            s_braced = st.radio(
                "Tipo de marco",
                ["No arriostrado (K ≥ 1.0)", "Arriostrado (0.5 ≤ K ≤ 1.0)"],
                index=1 if f["braced"] else 0,
                key="single_braced_radio",
            ).startswith("Arriostrado")

            mode = st.radio("Modo de entrada", ["Ingresar G_A y G_B", "Calcular desde Σ(EI/L)"], horizontal=True)

            if mode == "Ingresar G_A y G_B":
                c_g1, c_g2 = st.columns(2)
                inf_a = c_g1.checkbox("G_A = ∞ (Articulado teórico)", value=False)
                ga_val = math.inf if inf_a else float(
                    c_g1.number_input("G_A", min_value=0.0, value=float(sel_col["GA"]) if math.isfinite(sel_col["GA"]) else 10.0, step=0.1)
                )
                inf_b = c_g2.checkbox("G_B = ∞ (Articulado teórico)", value=False)
                gb_val = math.inf if inf_b else float(
                    c_g2.number_input("G_B", min_value=0.0, value=float(sel_col["GB"]) if math.isfinite(sel_col["GB"]) else 1.63, step=0.1)
                )
            else:
                c_s1, c_s2 = st.columns(2)
                col_a = c_s1.number_input("Nudo A: Σ(Ic/Lc)", min_value=0.0, value=51.70, step=0.1)
                gir_a = c_s2.number_input("Nudo A: Σ(αg·Ig/Lg)", min_value=0.0, value=51.70, step=0.1)
                col_b = c_s1.number_input("Nudo B: Σ(Ic/Lc)", min_value=0.0, value=10.488, step=0.1)
                gir_b = c_s2.number_input("Nudo B: Σ(αg·Ig/Lg)", min_value=0.0, value=6.429, step=0.1)
                ga_val = col_a / gir_a if gir_a > 0 else math.inf
                gb_val = col_b / gir_b if gir_b > 0 else math.inf
                st.info(f"G_A = {fmt(ga_val, 3)}   |   G_B = {fmt(gb_val, 3)}")

            k_dum_s = calc_k_dumonteil(ga_val, gb_val, s_braced)
            k_ex_s = calc_k_exact(ga_val, gb_val, s_braced)

            m_k1, m_k2 = st.columns(2)
            m_k1.metric("K (Dumonteil 1992)", fmt(k_dum_s, 3))
            m_k2.metric("K (Exacto Nomograma)", fmt(k_ex_s, 3))

            if s_braced:
                st.latex(r"K = \frac{3 G_A G_B + 1.4(G_A + G_B) + 0.64}{3 G_A G_B + 2.0(G_A + G_B) + 1.28} = " + fmt(k_dum_s, 4))
            else:
                st.latex(r"K = \sqrt{\frac{G_A(1.6 G_B + 4.0) + (4.0 G_B + 7.5)}{G_A + G_B + 7.5}} = " + fmt(k_dum_s, 4))

            st.markdown("**Valores teóricos idealizados (AISC Tabla C-A-7.1):**")
            st.table(pd.DataFrame([
                {"Condición de extremos": "Empotrado – Empotrado (sin ladeo)", "K teórico": 0.50, "K diseño": 0.65},
                {"Condición de extremos": "Empotrado – Articulado (sin ladeo)", "K teórico": 0.70, "K diseño": 0.80},
                {"Condición de extremos": "Articulado – Articulado (sin ladeo)", "K teórico": 1.00, "K diseño": 1.00},
                {"Condición de extremos": "Empotrado – Guiado (con ladeo)", "K teórico": 1.00, "K diseño": 1.20},
                {"Condición de extremos": "Empotrado – Libre / Voladizo", "K teórico": 2.00, "K diseño": 2.10},
            ]))

        with s_right:
            fig_nom = draw_nomogram_figure(ga_val, gb_val, k_ex_s, k_dum_s, s_braced)
            st.pyplot(fig_nom, clear_figure=True)

    # --- TAB 3: REVISIÓN AISC E3 ---
    with tabs[2]:
        e3_left, e3_right = st.columns([1.0, 1.35], gap="large")
        e3_cfg = st.session_state.e3_cfg

        with e3_left:
            st.subheader("Parámetros de Diseño AISC 360 Secc. E3")
            sync_from_col = st.checkbox("Sincronizar perfil, K y L desde la columna seleccionada del pórtico", value=True)

            if sync_from_col:
                prof_name = sel_col["profileName"]
                ag_val = sel_col["A"]
                k_val = round(sel_col["K_dumonteil"], 2) if math.isfinite(sel_col["K_dumonteil"]) else 2.0
                l_ft_val = from_inches(sel_col["L_in"], "ft")
                axis_e3 = st.radio(
                    "Eje de pandeo (radio de giro)",
                    ["Eje débil (ry)", "Eje fuerte (rx)"],
                    index=0 if e3_cfg["checkAxis"] == "y" else 1,
                    horizontal=True,
                )
                r_val = sel_col["ry"] if axis_e3.startswith("Eje débil") else sel_col["rx"]
                st.info(f"Perfil **{prof_name}** · $A_g={ag_val}$ in² · $K={k_val}$ · $L={l_ft_val:.2f}$ ft · $r={r_val}$ in")
            else:
                prof_name = st.selectbox("Perfil W", PROFILE_NAMES, index=PROFILE_NAMES.index("W14x82"))
                p_obj = find_profile(prof_name)
                ag_val = float(st.number_input("Área gruesa Ag (in²)", min_value=0.1, value=float(p_obj["A"]), step=0.1))
                k_val = float(st.number_input("Factor K", min_value=0.1, value=1.42, step=0.01))
                l_ft_val = float(st.number_input("Longitud L (ft)", min_value=0.1, value=14.0, step=0.5))
                axis_e3 = st.radio("Eje", ["Eje débil (ry)", "Eje fuerte (rx)"], horizontal=True)
                r_def = p_obj["ry"] if axis_e3.startswith("Eje débil") else p_obj["rx"]
                r_val = float(st.number_input("Radio de giro r (in)", min_value=0.1, value=float(r_def), step=0.01))

            grade_names = [g["name"] for g in STEEL_GRADES]
            g_choice = st.selectbox("Grado de acero", grade_names, index=0)
            g_obj = next(g for g in STEEL_GRADES if g["name"] == g_choice)
            c_m1, c_m2 = st.columns(2)
            fy_val = float(c_m1.number_input("Fy (ksi)", min_value=10.0, value=float(g_obj["Fy_ksi"]), step=1.0))
            e_val = float(c_m2.number_input("E (ksi)", min_value=1000.0, value=float(g_obj["E_ksi"]), step=500.0))

            load_mode = st.radio("Carga axial requerida Pu (LRFD)", ["Desde PD y PL", "Pu directo (kip)"], horizontal=True)
            if load_mode == "Desde PD y PL":
                c_l1, c_l2 = st.columns(2)
                pd_val = float(c_l1.number_input("Carga muerta PD (kip)", min_value=0.0, value=float(e3_cfg["PD"]), step=5.0))
                pl_val = float(c_l2.number_input("Carga viva PL (kip)", min_value=0.0, value=float(e3_cfg["PL"]), step=5.0))
                u1 = 1.4 * pd_val
                u2 = 1.2 * pd_val + 1.6 * pl_val
                pu_val = max(u1, u2)
            else:
                pu_val = float(st.number_input("Carga última Pu (kip)", min_value=0.0, value=600.0, step=10.0))
                u1, u2 = None, None

        res_e3 = calc_aisc_compression(
            K=k_val,
            L_in=l_ft_val * 12.0,
            r_in=r_val,
            Ag_in2=ag_val,
            Fy_ksi=fy_val,
            E_ksi=e_val,
            Pu_kip=pu_val,
        )

        with e3_right:
            if res_e3["passes"]:
                st.success(f"✅ CUMPLE: φcPn = {res_e3['phiPn_kip']:.2f} kip ≥ Pu = {pu_val:.2f} kip (DCR = {res_e3['dcr']:.3f})")
            else:
                st.error(f"❌ NO CUMPLE: φcPn = {res_e3['phiPn_kip']:.2f} kip < Pu = {pu_val:.2f} kip (DCR = {res_e3['dcr']:.3f})")

            r1, r2, r3 = st.columns(3)
            r1.metric("Le = K·L", f"{res_e3['Le_in']:.2f} in", f"{res_e3['Le_in']/12:.2f} ft")
            r2.metric("Esbeltez KL/r", f"{res_e3['slenderness']:.2f}", f"Límite: {res_e3['limitSlenderness']:.2f}")
            r3.metric("Euler Fe (E3-4)", f"{res_e3['Fe_ksi']:.2f} ksi", f"Fy/Fe = {res_e3['fyOverFe']:.2f}")

            r4, r5, r6 = st.columns(3)
            r4.metric("Esfuerzo crítico Fn", f"{res_e3['Fn_ksi']:.2f} ksi", f"Caso ({res_e3['caseCode']})")
            r5.metric("Nominal Pn", f"{res_e3['Pn_kip']:.2f} kip", f"ASD: {res_e3['pnOverOmega_kip']:.1f} kip")
            r6.metric("Diseño LRFD φcPn", f"{res_e3['phiPn_kip']:.2f} kip", f"Pu = {pu_val:.1f} kip")

            st.progress(min(1.0, res_e3["dcr"]) if math.isfinite(res_e3["dcr"]) else 1.0)

            st.subheader("Desarrollo matemático paso a paso")
            if u1 is not None:
                st.latex(
                    rf"U_1 = 1.4({pd_val:.1f}) = {u1:.1f}\text{{ kip}}, \quad "
                    rf"U_2 = 1.2({pd_val:.1f}) + 1.6({pl_val:.1f}) = {u2:.1f}\text{{ kip}} \Rightarrow P_u = {pu_val:.1f}\text{{ kip}}"
                )
            st.latex(
                rf"L_e = K \cdot L = ({k_val})({l_ft_val:.2f}\times 12) = {res_e3['Le_in']:.2f}\text{{ in}}, \quad "
                rf"\frac{{KL}}{{r}} = \frac{{{res_e3['Le_in']:.2f}}}{{{r_val}}} = {res_e3['slenderness']:.2f}"
            )
            st.latex(
                rf"F_e = \frac{{\pi^2 E}}{{(KL/r)^2}} = \frac{{\pi^2 ({e_val:.0f})}}{{{res_e3['slenderness']:.2f}^2}} = {res_e3['Fe_ksi']:.2f}\text{{ ksi}}, \quad "
                rf"\frac{{F_y}}{{F_e}} = {res_e3['fyOverFe']:.2f}"
            )
            if res_e3["isInelastic"]:
                st.latex(
                    rf"F_n = \left(0.658^{{F_y/F_e}}\right) F_y = \left(0.658^{{{res_e3['fyOverFe']:.3f}}}\right)({fy_val:.0f}) = {res_e3['Fn_ksi']:.2f}\text{{ ksi}}"
                )
            else:
                st.latex(rf"F_n = 0.877\,F_e = 0.877({res_e3['Fe_ksi']:.2f}) = {res_e3['Fn_ksi']:.2f}\text{{ ksi}}")
            st.latex(
                rf"\phi_c P_n = 0.90 \cdot ({res_e3['Fn_ksi']:.2f})({ag_val:.2f}) = {res_e3['phiPn_kip']:.2f}\text{{ kip}}"
            )

    # --- TAB 4: FÓRMULAS Y REFERENCIA ---
    with tabs[3]:
        g1, g2 = st.columns(2, gap="large")
        with g1:
            st.subheader("1. Factores de rigidez relativa G")
            st.latex(r"G = \frac{\sum \frac{E_c I_c}{L_c}}{\sum \alpha_g \left(1 - \frac{P_{ug}}{P_{crg}}\right) \frac{E_g I_g}{L_g}}")
            st.markdown(
                """
                - **Base articulada práctica:** $G = 10.0$ *(teórico $\\infty$)*
                - **Base empotrada práctica:** $G = 1.0$ *(teórico $0$)*
                - **Modificadores $\\alpha_g$ (Ec. 8.5.7):**
                  - Ambos extremos rígidos: $\\alpha_g = 1.0$
                  - Extremo cercano articulado: $\\alpha_g = 0$
                  - Arriostrado, lejano articulado / empotrado: $1.5$ / $2.0$
                  - No arriostrado, lejano articulado / empotrado: $0.5$ / $0.67$
                """
            )
        with g2:
            st.subheader("2. Ecuaciones de Dumonteil (1992) y AISC E3")
            st.latex(r"\text{Arriostrado (Ec. 8.5.8): } K = \frac{3 G_A G_B + 1.4(G_A + G_B) + 0.64}{3 G_A G_B + 2.0(G_A + G_B) + 1.28}")
            st.latex(r"\text{No arriostrado (Ec. 8.5.14): } K = \sqrt{\frac{G_A(1.6 G_B + 4.0) + (4.0 G_B + 7.5)}{G_A + G_B + 7.5}}")
            st.latex(r"\text{AISC E3-4: } F_e = \frac{\pi^2 E}{(KL/r)^2} \quad | \quad \phi_c = 0.90, \; \Omega_c = 1.67")


if __name__ == "__main__":
    main()
