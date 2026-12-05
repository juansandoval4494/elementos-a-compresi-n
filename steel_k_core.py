"""
Motor de cálculo estructural para factor de longitud efectiva (K)
y resistencia nominal a compresión por pandeo por flexión (AISC 360 Cap. E / Secc. E3).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

LENGTH_TO_IN = {
    "in": 1.0,
    "ft": 12.0,
    "cm": 1.0 / 2.54,
    "m": 100.0 / 2.54,
}

AISC_PROFILES: List[Dict[str, Any]] = [
    {"name": "W8x24",  "d": 7.93, "bf": 6.50,  "A": 7.08,  "Ix": 82.7,   "Iy": 18.3,  "rx": 3.42, "ry": 1.61},
    {"name": "W8x31",  "d": 8.00, "bf": 8.00,  "A": 9.13,  "Ix": 110.0,  "Iy": 37.1,  "rx": 3.47, "ry": 2.02},
    {"name": "W8x40",  "d": 8.25, "bf": 8.07,  "A": 11.7,  "Ix": 146.0,  "Iy": 49.1,  "rx": 3.53, "ry": 2.04},
    {"name": "W8x48",  "d": 8.50, "bf": 8.11,  "A": 14.1,  "Ix": 184.0,  "Iy": 60.9,  "rx": 3.61, "ry": 2.08},
    {"name": "W10x33", "d": 9.73, "bf": 7.96,  "A": 9.71,  "Ix": 171.0,  "Iy": 36.6,  "rx": 4.19, "ry": 1.94},
    {"name": "W10x49", "d": 9.98, "bf": 10.0,  "A": 14.4,  "Ix": 272.0,  "Iy": 93.4,  "rx": 4.35, "ry": 2.54},
    {"name": "W10x60", "d": 10.2, "bf": 10.1,  "A": 17.6,  "Ix": 341.0,  "Iy": 116.0, "rx": 4.39, "ry": 2.57},
    {"name": "W12x14", "d": 11.9, "bf": 3.97,  "A": 4.15,  "Ix": 88.65,  "Iy": 2.35,  "rx": 4.60, "ry": 0.752},
    {"name": "W12x26", "d": 12.2, "bf": 6.49,  "A": 7.65,  "Ix": 204.0,  "Iy": 17.3,  "rx": 5.17, "ry": 1.51},
    {"name": "W12x40", "d": 11.9, "bf": 8.01,  "A": 11.7,  "Ix": 307.0,  "Iy": 44.1,  "rx": 5.13, "ry": 1.94},
    {"name": "W12x53", "d": 12.1, "bf": 10.0,  "A": 15.6,  "Ix": 425.0,  "Iy": 95.8,  "rx": 5.23, "ry": 2.48},
    {"name": "W12x65", "d": 12.1, "bf": 12.0,  "A": 19.1,  "Ix": 533.0,  "Iy": 174.0, "rx": 5.28, "ry": 3.02},
    {"name": "W14x22", "d": 13.7, "bf": 5.00,  "A": 6.49,  "Ix": 199.0,  "Iy": 7.00,  "rx": 5.54, "ry": 1.04},
    {"name": "W14x30", "d": 13.8, "bf": 6.73,  "A": 8.85,  "Ix": 290.7,  "Iy": 19.6,  "rx": 5.74, "ry": 1.48},
    {"name": "W14x48", "d": 13.8, "bf": 8.03,  "A": 14.1,  "Ix": 484.0,  "Iy": 51.4,  "rx": 5.85, "ry": 1.91},
    {"name": "W14x68", "d": 14.0, "bf": 10.0,  "A": 20.0,  "Ix": 722.0,  "Iy": 121.0, "rx": 6.01, "ry": 2.46},
    {"name": "W14x82", "d": 14.3, "bf": 10.1,  "A": 24.0,  "Ix": 881.0,  "Iy": 148.0, "rx": 6.05, "ry": 2.48},
    {"name": "W14x90", "d": 14.0, "bf": 14.5,  "A": 26.5,  "Ix": 999.0,  "Iy": 362.0, "rx": 6.14, "ry": 3.70},
    {"name": "W16x26", "d": 15.7, "bf": 5.50,  "A": 7.68,  "Ix": 301.0,  "Iy": 9.59,  "rx": 6.26, "ry": 1.12},
    {"name": "W16x36", "d": 15.9, "bf": 6.99,  "A": 10.6,  "Ix": 448.0,  "Iy": 24.5,  "rx": 6.51, "ry": 1.52},
    {"name": "W16x57", "d": 16.4, "bf": 7.12,  "A": 16.8,  "Ix": 758.0,  "Iy": 43.1,  "rx": 6.72, "ry": 1.60},
    {"name": "W18x35", "d": 17.7, "bf": 6.00,  "A": 10.3,  "Ix": 510.0,  "Iy": 15.3,  "rx": 7.04, "ry": 1.22},
    {"name": "W18x50", "d": 18.0, "bf": 7.50,  "A": 14.7,  "Ix": 800.0,  "Iy": 40.1,  "rx": 7.38, "ry": 1.65},
    {"name": "W18x76", "d": 18.2, "bf": 11.0,  "A": 22.3,  "Ix": 1330.0, "Iy": 152.0, "rx": 7.73, "ry": 2.61},
    {"name": "W18x97", "d": 18.6, "bf": 11.1,  "A": 28.5,  "Ix": 1750.0, "Iy": 201.0, "rx": 7.82, "ry": 2.65},
    {"name": "W21x44", "d": 20.7, "bf": 6.50,  "A": 13.0,  "Ix": 843.0,  "Iy": 20.7,  "rx": 8.06, "ry": 1.26},
    {"name": "W21x62", "d": 21.0, "bf": 8.24,  "A": 18.3,  "Ix": 1330.0, "Iy": 57.5,  "rx": 8.54, "ry": 1.77},
    {"name": "W24x55", "d": 23.6, "bf": 7.01,  "A": 16.2,  "Ix": 1350.0, "Iy": 29.1,  "rx": 9.11, "ry": 1.34},
    {"name": "W24x76", "d": 23.9, "bf": 8.99,  "A": 22.4,  "Ix": 2100.0, "Iy": 82.5,  "rx": 9.69, "ry": 1.92},
]

STEEL_GRADES: List[Dict[str, Any]] = [
    {"id": "A992", "name": "ASTM A992 (Gr. 50)", "Fy_ksi": 50.0, "Fu_ksi": 65.0, "E_ksi": 29000.0},
    {"id": "A572-50", "name": "ASTM A572 Gr. 50", "Fy_ksi": 50.0, "Fu_ksi": 65.0, "E_ksi": 29000.0},
    {"id": "A36", "name": "ASTM A36", "Fy_ksi": 36.0, "Fu_ksi": 58.0, "E_ksi": 29000.0},
    {"id": "A500-B", "name": "ASTM A500 Gr. B", "Fy_ksi": 46.0, "Fu_ksi": 58.0, "E_ksi": 29000.0},
    {"id": "CUSTOM", "name": "Personalizado", "Fy_ksi": 50.0, "Fu_ksi": 65.0, "E_ksi": 29000.0},
]


def find_profile(name: str) -> Optional[Dict[str, Any]]:
    target = name.strip().lower()
    for p in AISC_PROFILES:
        if p["name"].lower() == target:
            return p
    return None


def to_inches(value: float, unit: str) -> float:
    return value * LENGTH_TO_IN.get(unit, 1.0)


def from_inches(inches: float, unit: str) -> float:
    return inches / LENGTH_TO_IN.get(unit, 1.0)


def get_girder_alpha(end_condition: str, braced: bool) -> float:
    if end_condition == "rigid_both":
        return 1.0
    if end_condition == "near_pinned":
        return 0.0
    if end_condition == "far_pinned":
        return 1.5 if braced else 0.5
    if end_condition == "far_fixed":
        return 2.0 if braced else 0.67
    return 1.0


def get_support_g(support_type: str, custom_g: float = 1.0) -> float:
    if support_type == "fixed":
        return 1.0
    if support_type == "pinned":
        return 10.0
    if support_type == "ideal_fixed":
        return 0.0
    if support_type == "ideal_pinned":
        return math.inf
    if support_type == "custom":
        return max(0.0, float(custom_g))
    return 1.0


def calc_k_dumonteil(ga: float, gb: float, braced: bool) -> float:
    inf_a = not math.isfinite(ga)
    inf_b = not math.isfinite(gb)

    if braced:
        if inf_a and inf_b:
            return 1.0
        if inf_a:
            return (3.0 * gb + 1.4) / (3.0 * gb + 2.0)
        if inf_b:
            return (3.0 * ga + 1.4) / (3.0 * ga + 2.0)
        num = 3.0 * ga * gb + 1.4 * (ga + gb) + 0.64
        den = 3.0 * ga * gb + 2.0 * (ga + gb) + 1.28
        return num / den
    else:
        if inf_a and inf_b:
            return math.inf
        if inf_a:
            return math.sqrt(1.6 * gb + 4.0)
        if inf_b:
            return math.sqrt(1.6 * ga + 4.0)
        num = ga * (1.6 * gb + 4.0) + (4.0 * gb + 7.5)
        den = ga + gb + 7.5
        return math.sqrt(num / den)


def calc_k_exact(ga: float, gb: float, braced: bool) -> float:
    inf_a = not math.isfinite(ga)
    inf_b = not math.isfinite(gb)

    if braced:
        if ga == 0.0 and gb == 0.0:
            return 0.5
        if inf_a and inf_b:
            return 1.0

        def f(k: float) -> float:
            u = math.pi / k
            if inf_a:
                return (gb / 4.0) * (u ** 3) * math.sin(u) + 0.5 * u * (math.sin(u) - u * math.cos(u))
            if inf_b:
                return (ga / 4.0) * (u ** 3) * math.sin(u) + 0.5 * u * (math.sin(u) - u * math.cos(u))
            return (
                (ga * gb / 4.0) * (u ** 3) * math.sin(u)
                + 0.5 * (ga + gb) * u * (math.sin(u) - u * math.cos(u))
                + 2.0 * (1.0 - math.cos(u) - 0.5 * u * math.sin(u))
            )

        lo, hi = 0.500001, 0.999999
        flo = f(lo)
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            fm = f(mid)
            if (flo <= 0.0 and fm <= 0.0) or (flo >= 0.0 and fm >= 0.0):
                lo, flo = mid, fm
            else:
                hi = mid
        return 0.5 * (lo + hi)
    else:
        if ga == 0.0 and gb == 0.0:
            return 1.0
        if inf_a and inf_b:
            return math.inf

        def f(k: float) -> float:
            u = math.pi / k
            if inf_a:
                return gb * u * u * math.sin(u) - 6.0 * u * math.cos(u)
            if inf_b:
                return ga * u * u * math.sin(u) - 6.0 * u * math.cos(u)
            return (ga * gb * u * u - 36.0) * math.sin(u) - 6.0 * (ga + gb) * u * math.cos(u)

        lo, hi = 1.000001, 2.0
        while f(hi) > 0.0 and hi < 500.0:
            hi *= 2.0
        if hi >= 500.0 and f(hi) > 0.0:
            return math.inf

        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if f(mid) > 0.0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)


def calc_joint_g(columns: List[Dict[str, Any]], girders: List[Dict[str, Any]]) -> Dict[str, Any]:
    sum_col = 0.0
    col_terms = []
    for c in columns:
        k = (c["E"] * c["I"]) / c["L"]
        sum_col += k
        col_terms.append({**c, "stiffness": k})

    sum_gir = 0.0
    gir_terms = []
    for g in girders:
        alpha = g.get("alpha", 1.0)
        axial = g.get("axialFactor", 1.0)
        k = alpha * axial * ((g["E"] * g["I"]) / g["L"])
        sum_gir += k
        gir_terms.append({**g, "alpha": alpha, "axialFactor": axial, "stiffness": k})

    g_val = math.inf if sum_gir == 0.0 else sum_col / sum_gir
    return {
        "G": g_val,
        "sumCol": sum_col,
        "sumGir": sum_gir,
        "colTerms": col_terms,
        "girTerms": gir_terms,
    }


def joint_label(lvl: int, col: int, n_stories: int) -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    idx = col * (n_stories + 1) + lvl
    if idx < len(letters):
        return letters[idx]
    return f"N{lvl}-{col + 1}"


def solve_frame(frame: Dict[str, Any]) -> Dict[str, Any]:
    bays: List[float] = frame["bays"]
    stories: List[float] = frame["stories"]
    n_bays = len(bays)
    n_cols = n_bays + 1
    n_stories = len(stories)
    axis = frame.get("axis", "x")
    braced = bool(frame.get("braced", False))

    def get_i(m: Dict[str, Any]) -> float:
        return m["Iy"] if axis == "y" else m["Ix"]

    joints: List[List[Dict[str, Any]]] = []
    for lvl in range(n_stories + 1):
        row = []
        for col in range(n_cols):
            if lvl == 0:
                sup = frame["supports"][col]
                g_val = get_support_g(sup["type"], sup.get("customG", 1.0))
                row.append({
                    "level": lvl,
                    "colLine": col,
                    "isSupport": True,
                    "supportType": sup["type"],
                    "G": g_val,
                    "colTerms": [],
                    "girTerms": [],
                })
            else:
                conn_cols = []
                c_below = frame["columns"][lvl - 1][col]
                conn_cols.append({
                    "label": f"C({lvl - 1}-{lvl},{col})",
                    "E": c_below["E"],
                    "I": get_i(c_below),
                    "L": stories[lvl - 1],
                    "profileName": c_below["profileName"],
                })
                if lvl < n_stories:
                    c_above = frame["columns"][lvl][col]
                    conn_cols.append({
                        "label": f"C({lvl}-{lvl + 1},{col})",
                        "E": c_above["E"],
                        "I": get_i(c_above),
                        "L": stories[lvl],
                        "profileName": c_above["profileName"],
                    })

                conn_girders = []
                if col > 0:
                    b_left = frame["beams"][lvl - 1][col - 1]
                    alpha = get_girder_alpha(b_left.get("endCondition", "rigid_both"), braced)
                    axial_ratio = max(0.0, min(0.99, float(b_left.get("axialRatio", 0.0))))
                    conn_girders.append({
                        "label": f"V({lvl},{col - 1}-{col})",
                        "E": b_left["E"],
                        "I": get_i(b_left),
                        "L": bays[col - 1],
                        "alpha": alpha,
                        "axialFactor": 1.0 - axial_ratio,
                        "profileName": b_left["profileName"],
                    })
                if col < n_bays:
                    b_right = frame["beams"][lvl - 1][col]
                    alpha = get_girder_alpha(b_right.get("endCondition", "rigid_both"), braced)
                    axial_ratio = max(0.0, min(0.99, float(b_right.get("axialRatio", 0.0))))
                    conn_girders.append({
                        "label": f"V({lvl},{col}-{col + 1})",
                        "E": b_right["E"],
                        "I": get_i(b_right),
                        "L": bays[col],
                        "alpha": alpha,
                        "axialFactor": 1.0 - axial_ratio,
                        "profileName": b_right["profileName"],
                    })

                res_g = calc_joint_g(conn_cols, conn_girders)
                row.append({"level": lvl, "colLine": col, "isSupport": False, **res_g})
        joints.append(row)

    column_results = []
    for st in range(n_stories):
        for col in range(n_cols):
            mem = frame["columns"][st][col]
            j_a = joints[st][col]
            j_b = joints[st + 1][col]
            ga = j_a["G"]
            gb = j_b["G"]
            k_dum = calc_k_dumonteil(ga, gb, braced)
            k_ex = calc_k_exact(ga, gb, braced)
            l_in = stories[st]
            lbl_a = joint_label(st, col, n_stories)
            lbl_b = joint_label(st + 1, col, n_stories)
            column_results.append({
                "id": f"st{st}_c{col}",
                "name": f"{lbl_a}–{lbl_b}",
                "story": st,
                "colLine": col,
                "profileName": mem["profileName"],
                "E": mem["E"],
                "A": mem["A"],
                "Ix": mem["Ix"],
                "Iy": mem["Iy"],
                "rx": mem["rx"],
                "ry": mem["ry"],
                "L_in": l_in,
                "GA": ga,
                "GB": gb,
                "jointA": j_a,
                "jointB": j_b,
                "K_dumonteil": k_dum,
                "K_exact": k_ex,
                "Le_dumonteil_in": k_dum * l_in if math.isfinite(k_dum) else math.inf,
                "Le_exact_in": k_ex * l_in if math.isfinite(k_ex) else math.inf,
            })

    return {"braced": braced, "axis": axis, "joints": joints, "columns": column_results}


def calc_aisc_compression(
    K: float,
    L_in: float,
    r_in: float,
    Ag_in2: float,
    Fy_ksi: float = 50.0,
    E_ksi: float = 29000.0,
    Pu_kip: float = 0.0,
    phi_c: float = 0.90,
    omega_c: float = 1.67,
) -> Dict[str, Any]:
    le_in = K * L_in
    slenderness = le_in / r_in if r_in > 0 else math.inf
    limit_slenderness = 4.71 * math.sqrt(E_ksi / Fy_ksi)
    fe_ksi = (math.pi ** 2 * E_ksi) / (slenderness ** 2) if (slenderness > 0 and math.isfinite(slenderness)) else 0.0
    fy_over_fe = Fy_ksi / fe_ksi if fe_ksi > 0 else math.inf

    is_inelastic = slenderness <= limit_slenderness
    case_code = "a" if is_inelastic else "b"
    fn_ksi = (0.658 ** fy_over_fe) * Fy_ksi if is_inelastic else 0.877 * fe_ksi

    pn_kip = fn_ksi * Ag_in2
    phi_pn_kip = phi_c * pn_kip
    pn_omega_kip = pn_kip / omega_c
    dcr = Pu_kip / phi_pn_kip if phi_pn_kip > 0 else math.inf
    passes = Pu_kip <= phi_pn_kip

    return {
        "K": K,
        "L_in": L_in,
        "Le_in": le_in,
        "r_in": r_in,
        "Ag_in2": Ag_in2,
        "Fy_ksi": Fy_ksi,
        "E_ksi": E_ksi,
        "Pu_kip": Pu_kip,
        "phi_c": phi_c,
        "omega_c": omega_c,
        "slenderness": slenderness,
        "limitSlenderness": limit_slenderness,
        "Fe_ksi": fe_ksi,
        "fyOverFe": fy_over_fe,
        "isInelastic": is_inelastic,
        "caseCode": case_code,
        "Fn_ksi": fn_ksi,
        "Pn_kip": pn_kip,
        "phiPn_kip": phi_pn_kip,
        "pnOverOmega_kip": pn_omega_kip,
        "dcr": dcr,
        "passes": passes,
    }


def nomogram_y_from_g(g: float, braced: bool) -> float:
    if not math.isfinite(g):
        return 1.0
    if g <= 0.0:
        return 0.0
    c = 0.5 if braced else 4.0
    return g / (g + c)


def nomogram_y_from_k(k: float, braced: bool) -> float:
    if braced:
        if k <= 0.5:
            return 0.0
        if k >= 1.0:
            return 1.0
    else:
        if k <= 1.0:
            return 0.0
        if not math.isfinite(k):
            return 1.0
    lo, hi = 0.0, 1e5
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if calc_k_exact(mid, mid, braced) < k:
            lo = mid
        else:
            hi = mid
    return nomogram_y_from_g(0.5 * (lo + hi), braced)


def make_member(
    profile_name: str,
    E_ksi: float = 29000.0,
    end_condition: str = "rigid_both",
    axial_ratio: float = 0.0,
) -> Dict[str, Any]:
    p = find_profile(profile_name)
    return {
        "profileName": p["name"] if p else profile_name,
        "E": E_ksi,
        "A": p["A"] if p else 10.0,
        "Ix": p["Ix"] if p else 100.0,
        "Iy": p["Iy"] if p else 20.0,
        "rx": p["rx"] if p else 4.0,
        "ry": p["ry"] if p else 1.5,
        "endCondition": end_condition,
        "axialRatio": axial_ratio,
    }


PRESETS: Dict[str, Dict[str, Any]] = {
    "ej1_aisc": {
        "title": "Ejemplo 1 — Columna W14x82 + Revisión AISC E3",
        "unitLength": "ft",
        "braced": False,
        "axis": "x",
        "bays": [35.0, 35.0],
        "stories": [14.0, 14.0],
        "supports": [
            {"type": "fixed", "customG": 1.0},
            {"type": "fixed", "customG": 1.0},
            {"type": "fixed", "customG": 1.0},
        ],
        "columns": [
            [make_member("W14x82"), make_member("W14x82"), make_member("W14x82")],
            [make_member("W14x82"), make_member("W14x82"), make_member("W14x82")],
        ],
        "beams": [
            [make_member("W24x55"), make_member("W24x55")],
            [make_member("W18x50"), make_member("W18x50")],
        ],
        "selectedColId": "st0_c1",
        "compressionCheck": {"Fy": 50.0, "E": 29000.0, "checkAxis": "y", "PD": 100.0, "PL": 300.0},
    },
    "ej2_udg": {
        "title": "Ejemplo 2 — Pórtico 2x2 Apuntes UDG",
        "unitLength": "ft",
        "braced": False,
        "axis": "x",
        "bays": [13.12, 9.84],
        "stories": [9.84, 13.12],
        "supports": [
            {"type": "fixed", "customG": 1.0},
            {"type": "pinned", "customG": 10.0},
            {"type": "fixed", "customG": 1.0},
        ],
        "columns": [
            [make_member("W14x30"), make_member("W14x30"), make_member("W14x30")],
            [make_member("W14x30"), make_member("W14x30"), make_member("W14x30")],
        ],
        "beams": [
            [make_member("W12x14"), make_member("W12x14")],
            [make_member("W12x14"), make_member("W12x14")],
        ],
        "selectedColId": "st0_c0",
        "compressionCheck": {"Fy": 50.0, "E": 29000.0, "checkAxis": "x", "PD": 40.0, "PL": 60.0},
    },
    "ej3_mccormac": {
        "title": "Ejemplo 7-1 — McCormac & Csernak",
        "unitLength": "ft",
        "braced": False,
        "axis": "x",
        "bays": [20.0, 30.0],
        "stories": [12.0, 10.0],
        "supports": [
            {"type": "pinned", "customG": 10.0},
            {"type": "pinned", "customG": 10.0},
            {"type": "pinned", "customG": 10.0},
        ],
        "columns": [
            [make_member("W8x24"), make_member("W8x40"), make_member("W8x24")],
            [make_member("W8x24"), make_member("W8x40"), make_member("W8x24")],
        ],
        "beams": [
            [make_member("W18x50"), make_member("W18x97")],
            [make_member("W16x36"), make_member("W16x57")],
        ],
        "selectedColId": "st0_c0",
        "compressionCheck": {"Fy": 50.0, "E": 29000.0, "checkAxis": "x", "PD": 40.0, "PL": 80.0},
    },
}
