import uuid
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import streamlit as st

# ==========================================
# PAGE CONFIG
# ==========================================
st.set_page_config(
    page_title="2D Supersonic Diffuser Analyzer",
    page_icon="📐",
    layout="wide",
)

GAMMA = 1.4

# ==========================================
# SESSION TRACKER
# ==========================================
@st.cache_resource
def _tracker_store():
    return {"active": set(), "total": set()}


def get_session_counts():
    store = _tracker_store()
    if "sid" not in st.session_state:
        st.session_state.sid = str(uuid.uuid4())[:8]
    sid = st.session_state.sid
    store["active"].add(sid)
    store["total"].add(sid)
    return len(store["active"]), len(store["total"])


active_sessions, total_sessions = get_session_counts()


def safe_float(val, fallback, min_val=None, max_val=None):
    try:
        x = float(val)
        if not np.isfinite(x):
            return float(fallback)
    except (TypeError, ValueError):
        return float(fallback)
    if min_val is not None:
        x = max(float(min_val), x)
    if max_val is not None:
        x = min(float(max_val), x)
    return x


# ==========================================
# GAS DYNAMICS / SHOCK RELATIONS
# ==========================================
def theta_beta_m(M, beta_rad, gamma=GAMMA):
    m2 = M * M
    sin2 = np.sin(beta_rad) ** 2
    num = 2.0 * (1.0 / np.tan(beta_rad)) * (m2 * sin2 - 1.0)
    den = m2 * (gamma + np.cos(2.0 * beta_rad)) + 2.0
    return np.arctan2(num, max(den, 1e-12))


def max_deflection_deg(M, gamma=GAMMA):
    mu = np.arcsin(np.clip(1.0 / max(M, 1.001), 0.0, 1.0))
    betas = np.linspace(mu + 1e-4, 0.5 * np.pi - 1e-4, 400)
    thetas = np.array([theta_beta_m(M, b, gamma) for b in betas])
    idx = int(np.argmax(thetas))
    return float(np.degrees(thetas[idx])), float(np.degrees(betas[idx]))


def solve_weak_oblique_beta_deg(M, theta_deg, gamma=GAMMA):
    M = max(float(M), 1.05)
    theta_max_deg, beta_max_deg = max_deflection_deg(M, gamma)
    detached = theta_deg > theta_max_deg
    theta_eff_deg = min(max(float(theta_deg), 0.0), theta_max_deg)
    theta_rad = np.radians(theta_eff_deg)

    mu = np.arcsin(np.clip(1.0 / M, 0.0, 1.0))
    lo = mu + 1e-5
    hi = np.radians(beta_max_deg)

    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if theta_beta_m(M, mid, gamma) < theta_rad:
            lo = mid
        else:
            hi = mid

    return float(np.degrees(0.5 * (lo + hi))), detached, theta_max_deg


def normal_shock_relations(M_n, gamma=GAMMA):
    Mn = max(float(M_n), 1.0)
    mn2 = Mn * Mn
    p_ratio = 1.0 + (2.0 * gamma / (gamma + 1.0)) * (mn2 - 1.0)
    rho_ratio = ((gamma + 1.0) * mn2) / (2.0 + (gamma - 1.0) * mn2)
    t_ratio = p_ratio / max(rho_ratio, 1e-12)

    m2_sq = (1.0 + 0.5 * (gamma - 1.0) * mn2) / max(gamma * mn2 - 0.5 * (gamma - 1.0), 1e-12)
    M_down = float(np.sqrt(max(m2_sq, 1e-9)))

    term1 = ((gamma + 1.0) * mn2 / (2.0 + (gamma - 1.0) * mn2)) ** (gamma / (gamma - 1.0))
    term2 = ((gamma + 1.0) / (2.0 * gamma * mn2 - (gamma - 1.0))) ** (1.0 / (gamma - 1.0))
    pt_ratio = float(np.clip(term1 * term2, 0.0, 1.0))
    return M_down, p_ratio, rho_ratio, t_ratio, pt_ratio


def oblique_shock_step(M1, theta_deg, gamma=GAMMA):
    beta_deg, detached, tmax_deg = solve_weak_oblique_beta_deg(M1, theta_deg, gamma)
    beta_rad = np.radians(beta_deg)
    theta_eff = min(theta_deg, tmax_deg)
    theta_rad = np.radians(theta_eff)

    Mn1 = M1 * np.sin(beta_rad)
    Mn2, p_ratio, rho_ratio, t_ratio, pt_ratio = normal_shock_relations(Mn1, gamma)
    sin_diff = max(np.sin(beta_rad - theta_rad), 1e-4)
    M2 = Mn2 / sin_diff
    return {
        "beta_deg": beta_deg,
        "theta_eff_deg": theta_eff,
        "theta_max_deg": tmax_deg,
        "detached": detached,
        "Mn1": Mn1,
        "M2": M2,
        "p_ratio": p_ratio,
        "rho_ratio": rho_ratio,
        "t_ratio": t_ratio,
        "pt_ratio": pt_ratio,
    }


def evaluate_diffuser_case(M_inf, ramp_deg, shock_pos_frac, include_reflection=True):
    """
    Simplified 2D supersonic diffuser model:
      1) Ramp oblique shock (turning by ramp_deg)
      2) Optional cowl-reflected oblique shock (turning flow back parallel to cowl)
      3) Terminal normal shock positioned by shock_pos_frac in [0.0, 1.0]
         (0.0 = throat/idealized attached terminal shock, 1.0 = stronger downstream/spillage penalty)
    """
    s1 = oblique_shock_step(M_inf, ramp_deg)
    M_after_1 = s1["M2"]
    pt_ratio = s1["pt_ratio"]
    p_static_ratio = s1["p_ratio"]
    t_static_ratio = s1["t_ratio"]
    beta1 = s1["beta_deg"]
    beta2 = np.nan

    if include_reflection and M_after_1 > 1.05:
        s2 = oblique_shock_step(M_after_1, s1["theta_eff_deg"])
        beta2 = s2["beta_deg"]
        M_before_term = s2["M2"]
        pt_ratio *= s2["pt_ratio"]
        p_static_ratio *= s2["p_ratio"]
        t_static_ratio *= s2["t_ratio"]
    else:
        M_before_term = M_after_1

    # Shock positioning factor models off-design movement relative to design throat
    pos_penalty = 1.0 + 0.12 * abs(shock_pos_frac - 0.5)
    M_term_in = max(1.0, M_before_term * (0.95 + 0.10 * shock_pos_frac))
    M_sub, pn, rhon, tn, ptn = normal_shock_relations(M_term_in)

    pi_d = float(np.clip((pt_ratio * ptn) / pos_penalty, 0.0, 1.0))
    # MIL-E-5008B reference baseline for comparison
    mil_ref = float(np.clip(1.0 - 0.075 * ((max(M_inf, 1.0) - 1.0) ** 1.35), 0.1, 1.0))

    return {
        "Ramp Angle (deg)": round(ramp_deg, 2),
        "Detached": "Yes" if s1["detached"] else "No",
        "Max Deflection (deg)": round(s1["theta_max_deg"], 2),
        "Shock Angle β1 (deg)": round(beta1, 2),
        "Reflected β2 (deg)": round(beta2, 2) if np.isfinite(beta2) else None,
        "Post-Ramp M": round(M_after_1, 3),
        "Pre-Terminal M": round(M_term_in, 3),
        "Subsonic Exit M": round(M_sub, 3),
        "Static P Ratio (P2/P1)": round(p_static_ratio * pn, 3),
        "Static T Ratio (T2/T1)": round(t_static_ratio * tn, 3),
        "Pressure Recovery (π_d)": round(pi_d, 4),
        "MIL-5008B Ref": round(mil_ref, 4),
    }


def safe_render(fig):
    try:
        st.pyplot(fig, clear_figure=True)
    finally:
        plt.close(fig)


# ==========================================
# HEADER
# ==========================================
h_col, s_col = st.columns([3.2, 1.3])
with h_col:
    st.title("📐 2D Supersonic Diffuser Shock & Pressure Recovery Analyzer")
    st.caption(
        "Oblique Shock Compression, Cowl Reflection, Shock Positioning & Total-Pressure Recovery (π_d)"
    )
with s_col:
    st.metric("Tracked Sessions", f"{total_sessions} unique", f"{active_sessions} active")

# ==========================================
# SIDEBAR CONTROLS
# ==========================================
st.sidebar.header("Diffuser Controls")

M_inf = safe_float(
    st.sidebar.number_input("Free-Stream Mach (M∞)", min_value=1.20, max_value=4.00, value=2.40, step=0.10, format="%.2f"),
    2.40,
    1.20,
    4.00,
)

shock_pos = safe_float(
    st.sidebar.slider("Shock Position (0 = Throat, 1 = Downstream)", 0.0, 1.0, 0.50, 0.05),
    0.50,
    0.0,
    1.0,
)

include_refl = st.sidebar.checkbox("Include Cowl-Reflected Oblique Shock", value=True)

st.sidebar.markdown("**Ramp Angles (at least 3 for comparison)**")
r1 = safe_float(st.sidebar.number_input("Ramp Angle 1 (deg)", 2.0, 35.0, 8.0, 0.5, format="%.1f"), 8.0, 2.0, 35.0)
r2 = safe_float(st.sidebar.number_input("Ramp Angle 2 (deg)", 2.0, 35.0, 14.0, 0.5, format="%.1f"), 14.0, 2.0, 35.0)
r3 = safe_float(st.sidebar.number_input("Ramp Angle 3 (deg)", 2.0, 35.0, 20.0, 0.5, format="%.1f"), 20.0, 2.0, 35.0)
add_r4 = st.sidebar.checkbox("Add 4th Ramp Angle", value=False)
ramp_angles = [r1, r2, r3]
if add_r4:
    r4 = safe_float(st.sidebar.number_input("Ramp Angle 4 (deg)", 2.0, 35.0, 24.0, 0.5, format="%.1f"), 24.0, 2.0, 35.0)
    ramp_angles.append(r4)

# ==========================================
# COMPUTATION
# ==========================================
rows = [evaluate_diffuser_case(M_inf, ang, shock_pos, include_refl) for ang in ramp_angles]
df = pd.DataFrame(rows)
best_idx = int(df["Pressure Recovery (π_d)"].idxmax())
best_row = df.iloc[best_idx]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Best Ramp Angle", f"{best_row['Ramp Angle (deg)']:.1f}°")
m2.metric("Peak Recovery (π_d)", f"{best_row['Pressure Recovery (π_d)']:.4f}")
m3.metric("Shock Angle β1", f"{best_row['Shock Angle β1 (deg)']:.2f}°")
m4.metric("Detached Status", str(best_row["Detached"]))

st.divider()

# ==========================================
# TABS
# ==========================================
tab1, tab2, tab3, tab4 = st.tabs([
    "2D Schematic & Recovery Plots",
    "Comparison Table & CSV",
    "Mach Sweep Sensitivity",
    "Governing Equations",
])

with tab1:
    fig, (ax_geom, ax_rec) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=140)
    fig.patch.set_facecolor("white")

    # Left: Simplified 2D Diffuser Schematic for best ramp angle
    theta_plot = float(best_row["Ramp Angle (deg)"])
    beta1_plot = float(best_row["Shock Angle β1 (deg)"])
    x_ramp = 4.0
    y_ramp = x_ramp * np.tan(np.radians(theta_plot))
    cowl_y = 3.2
    x_shock = cowl_y / max(np.tan(np.radians(beta1_plot)), 0.15)

    ramp_poly = Polygon(
        [[0.0, 0.0], [x_ramp, 0.0], [x_ramp, y_ramp], [6.5, y_ramp], [6.5, -0.6], [0.0, -0.6]],
        closed=True,
        facecolor="#cbd5e1",
        edgecolor="#334155",
        lw=1.5,
    )
    cowl_poly = Polygon(
        [[x_shock, cowl_y], [6.5, cowl_y], [6.5, cowl_y + 0.6], [x_shock, cowl_y + 0.6]],
        closed=True,
        facecolor="#94a3b8",
        edgecolor="#334155",
        lw=1.5,
    )
    ax_geom.add_patch(ramp_poly)
    ax_geom.add_patch(cowl_poly)
    ax_geom.plot([0.0, x_shock], [0.0, cowl_y], color="#dc2626", lw=2.2, ls="--", label="Primary Oblique Shock")
    if include_refl:
        ax_geom.plot([x_shock, min(6.2, x_shock + 2.2)], [cowl_y, y_ramp], color="#f97316", lw=1.8, ls=":", label="Reflected Shock")
    term_x = 4.2 + 1.8 * shock_pos
    ax_geom.plot([term_x, term_x], [y_ramp, cowl_y], color="#1d4ed8", lw=2.2, label="Terminal Normal Shock")

    ax_geom.set_xlim(0.0, 6.5)
    ax_geom.set_ylim(-0.6, cowl_y + 0.7)
    ax_geom.set_title(f"2D Diffuser Schematic (θ = {theta_plot:.1f}°)", fontweight="bold")
    ax_geom.set_xlabel("Axial Coordinate (normalized)")
    ax_geom.set_ylabel("Height (normalized)")
    ax_geom.grid(True, linestyle="--", alpha=0.3)
    ax_geom.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=8.5)

    # Right: Pressure recovery vs ramp angle
    ax_rec.plot(df["Ramp Angle (deg)"], df["Pressure Recovery (π_d)"], marker="o", lw=2.4, color="#1f4e79", label="Estimated π_d")
    ax_rec.plot(df["Ramp Angle (deg)"], df["MIL-5008B Ref"], marker="s", lw=1.8, ls="--", color="#0d9488", label="MIL-5008B Ref")
    ax_rec.set_ylim(0.0, 1.05)
    ax_rec.set_title(f"Pressure Recovery at M∞ = {M_inf:.2f}", fontweight="bold")
    ax_rec.set_xlabel("Ramp Deflection Angle θ (deg)")
    ax_rec.set_ylabel("Total Pressure Recovery π_d")
    ax_rec.grid(True, linestyle="--", alpha=0.35)
    ax_rec.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=8.5)

    fig.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.24, wspace=0.24)
    safe_render(fig)

    st.markdown("### Interpretation & Compression vs. Turning Trade-Off")
    st.markdown(
        "- **Compression vs. Turning:** Increasing ramp angle $\\theta$ decelerates supersonic flow more strongly via oblique shocks, reducing the terminal normal-shock Mach number and limiting entropy rise—until excessive turning approaches shock detachment or causes strong cowl-shock/boundary-layer losses.\n"
        "- **Shock Positioning:** Shifting the terminal normal shock away from the throat/design position introduces off-design losses and raises spillage/unstart risk.\n"
        "- **Model Scope:** Uses weak-solution $\\theta–\\beta–M$ bisection with clamped bounds so invalid or detached decimal inputs stay stable without crashing."
    )

with tab2:
    st.dataframe(df, use_container_width=True)
    st.download_button(
        "⬇️ Download Diffuser Comparison CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="supersonic_diffuser_a6.csv",
        mime="text/csv",
    )

with tab3:
    m_grid = np.linspace(1.4, 3.6, 45)
    fig_m, ax_m = plt.subplots(figsize=(10.5, 4.5), dpi=140)
    fig_m.patch.set_facecolor("white")
    for ang in ramp_angles:
        pis = [evaluate_diffuser_case(m, ang, shock_pos, include_refl)["Pressure Recovery (π_d)"] for m in m_grid]
        ax_m.plot(m_grid, pis, lw=2.0, label=f"θ = {ang:.1f}°")
    ax_m.set_ylim(0.0, 1.05)
    ax_m.set_title("Pressure Recovery Sensitivity Across Free-Stream Mach", fontweight="bold")
    ax_m.set_xlabel("Free-Stream Mach Number M∞")
    ax_m.set_ylabel("Pressure Recovery π_d")
    ax_m.grid(True, linestyle="--", alpha=0.35)
    ax_m.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, frameon=False)
    fig_m.subplots_adjust(left=0.07, right=0.98, top=0.90, bottom=0.24)
    safe_render(fig_m)

with tab4:
    st.markdown(r"""
    ### Oblique & Normal Shock Relations ($\gamma = 1.4$)
    - **$\theta–\beta–M$ Relation:** $\tan\theta = 2\cot\beta\frac{M_1^2\sin^2\beta - 1}{M_1^2(\gamma + \cos 2\beta) + 2}$
    - **Normal Component:** $M_{n1} = M_1\sin\beta$, $\quad M_2 = \frac{M_{n2}}{\sin(\beta - \theta)}$
    - **Total Pressure Recovery:** $\pi_d = \frac{P_{t,\text{exit}}}{P_{t,\infty}} = \pi_{\text{oblique},1}\,\pi_{\text{refl}}\,\pi_{\text{normal}} \cdot f(\text{pos})$
    """)
