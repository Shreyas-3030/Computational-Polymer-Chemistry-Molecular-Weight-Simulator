"""Computational Polymer Chemistry & Molecular Weight Simulator.

A First-Year Engineering Chemistry interactive Streamlit application for
simulating polymer molecular weight distributions (Flory-Schulz / Carothers),
chain-growth vs. step-growth polymerization metrics, and 3D freely-jointed
random-walk chain conformations.
"""

from __future__ import annotations

import csv
import html
import io
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from matplotlib.axes import Axes
from matplotlib.figure import Figure


@dataclass(frozen=True, slots=True)
class PolymerSpec:
    """Physical and chemical parameters for an engineering polymer."""

    name: str
    repeating_unit: str
    m0_g_per_mol: float
    bond_length_nm: float
    mechanism: str
    typical_applications: str


@dataclass(frozen=True, slots=True)
class MolecularWeightResult:
    """Simulated and theoretical molecular weight distribution metrics."""

    chain_degrees: np.ndarray
    molecular_weights: np.ndarray
    xn_theoretical: float
    xn_simulated: float
    mn_simulated: float
    mw_simulated: float
    pdi_simulated: float
    mn_theoretical: float
    mw_theoretical: float
    pdi_theoretical: float


@dataclass(frozen=True, slots=True)
class RandomWalkResult:
    """3D freely-jointed polymer chain conformation results."""

    coordinates: np.ndarray
    simulated_end_to_end_nm: float
    theoretical_rms_nm: float
    contour_length_nm: float


POLYMER_DATABASE: dict[str, PolymerSpec] = {
    "Polyethylene (PE)": PolymerSpec(
        name="Polyethylene (PE)",
        repeating_unit="–[CH₂–CH₂]–",
        m0_g_per_mol=28.05,
        bond_length_nm=0.154,
        mechanism="Chain-Growth (Addition)",
        typical_applications="Packaging films, HDPE pipes, chemical containers",
    ),
    "Polyvinyl Chloride (PVC)": PolymerSpec(
        name="Polyvinyl Chloride (PVC)",
        repeating_unit="–[CH₂–CHCl]–",
        m0_g_per_mol=62.49,
        bond_length_nm=0.154,
        mechanism="Chain-Growth (Addition)",
        typical_applications="Plumbing pipes, electrical insulation, window profiles",
    ),
    "Polystyrene (PS)": PolymerSpec(
        name="Polystyrene (PS)",
        repeating_unit="–[CH₂–CH(C₆H₅)]–",
        m0_g_per_mol=104.15,
        bond_length_nm=0.154,
        mechanism="Chain-Growth (Addition)",
        typical_applications="Thermal insulation foam, disposable labware, housings",
    ),
    "Nylon-6,6 (Polyamide)": PolymerSpec(
        name="Nylon-6,6 (Polyamide)",
        repeating_unit="–[NH–(CH₂)₆–NH–CO–(CH₂)₄–CO]–",
        m0_g_per_mol=226.32,
        bond_length_nm=0.147,
        mechanism="Step-Growth (Condensation)",
        typical_applications="High-tenacity fibers, gears, bearings, automotive parts",
    ),
    "PET (Polyester)": PolymerSpec(
        name="PET (Polyester)",
        repeating_unit="–[O–CH₂–CH₂–O–CO–C₆H₄–CO]–",
        m0_g_per_mol=192.17,
        bond_length_nm=0.145,
        mechanism="Step-Growth (Condensation)",
        typical_applications="Beverage bottles, textile fibers, biaxially oriented films",
    ),
}

OBSERVATION_CONVERSIONS: tuple[float, ...] = (0.80, 0.90, 0.95, 0.99)

_PALETTE = {
    "primary": "#1D4ED8",
    "teal": "#0F766E",
    "crimson": "#B91C1C",
    "amber": "#D97706",
    "green": "#15803D",
    "ink": "#0F172A",
    "muted": "#475569",
    "grid": "#E2E8F0",
    "spine": "#CBD5E1",
}


def inject_custom_styles() -> None:
    """Apply understated, laboratory-grade typography and spacing styles."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 2.1rem;
            padding-bottom: 3rem;
            max-width: 1320px;
        }
        .lab-header-meta {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            margin-bottom: 0.25rem;
        }
        .lab-eyebrow {
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: #64748B;
        }
        .lab-author-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            font-size: 0.8rem;
            font-weight: 500;
            color: #334155;
            background-color: var(--secondary-background-color, #FFFFFF);
            border: 1px solid rgba(148, 163, 184, 0.4);
            border-radius: 999px;
            padding: 0.22rem 0.75rem;
        }
        .lab-author-badge strong {
            color: #1D4ED8;
            font-weight: 600;
        }
        .lab-subtitle {
            font-size: 0.98rem;
            color: #475569;
            margin-top: 0.2rem;
            margin-bottom: 1.25rem;
            line-height: 1.5;
        }
        .spec-card {
            background-color: var(--secondary-background-color, #FFFFFF);
            border: 1px solid rgba(148, 163, 184, 0.35);
            border-radius: 10px;
            padding: 1rem 1.25rem 0.85rem 1.25rem;
            margin-bottom: 1.25rem;
        }
        .spec-grid {
            display: grid;
            grid-template-columns: 1.5fr 1fr 1fr 1.2fr;
            gap: 1rem;
            align-items: start;
        }
        @media (max-width: 900px) {
            .spec-grid {
                grid-template-columns: 1fr 1fr;
            }
        }
        .spec-item {
            border-right: 1px solid rgba(148, 163, 184, 0.28);
            padding-right: 0.75rem;
        }
        .spec-item:last-child {
            border-right: none;
            padding-right: 0;
        }
        .spec-label {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #64748B;
            margin-bottom: 0.25rem;
        }
        .spec-value {
            font-size: 0.98rem;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
            word-break: break-word;
        }
        .spec-formula {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.92rem;
        }
        .spec-footer {
            margin-top: 0.75rem;
            padding-top: 0.65rem;
            border-top: 1px solid rgba(148, 163, 184, 0.25);
            font-size: 0.84rem;
            color: #64748B;
        }
        [data-testid="stMetricValue"] {
            font-variant-numeric: tabular-nums;
            font-size: 1.55rem;
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.82rem;
            color: #475569;
        }
        h2, h3 {
            letter-spacing: -0.015em;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_polymer_spec_card(polymer: PolymerSpec) -> None:
    """Render a clean specification strip for the selected polymer."""
    unit_html = html.escape(polymer.repeating_unit)
    mech_html = html.escape(polymer.mechanism)
    apps_html = html.escape(polymer.typical_applications)

    st.markdown(
        f"""
        <div class="spec-card">
            <div class="spec-grid">
                <div class="spec-item">
                    <div class="spec-label">Repeating Unit</div>
                    <div class="spec-value spec-formula">{unit_html}</div>
                </div>
                <div class="spec-item">
                    <div class="spec-label">Monomer Molar Mass (M₀)</div>
                    <div class="spec-value">{polymer.m0_g_per_mol:.2f} g/mol</div>
                </div>
                <div class="spec-item">
                    <div class="spec-label">Backbone Bond Length (l)</div>
                    <div class="spec-value">{polymer.bond_length_nm:.3f} nm</div>
                </div>
                <div class="spec-item">
                    <div class="spec-label">Polymerization Mechanism</div>
                    <div class="spec-value">{mech_html}</div>
                </div>
            </div>
            <div class="spec-footer">
                <strong>Engineering Applications:</strong> {apps_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def compute_carothers_xn(p: float) -> float:
    """Compute theoretical number-average degree of polymerization via Carothers equation."""
    if not 0.0 < p < 1.0:
        raise ValueError(f"Fractional conversion p must be in (0, 1); got {p}.")
    return 1.0 / (1.0 - p)


def simulate_molecular_weights(
    m0: float,
    p: float,
    num_chains: int,
    seed: int | None = None,
) -> MolecularWeightResult:
    """Simulate chain molecular weights from a Flory-Schulz (geometric) distribution."""
    if m0 <= 0.0:
        raise ValueError(f"Monomer molar mass m0 must be positive; got {m0}.")
    if num_chains <= 0:
        raise ValueError(f"num_chains must be positive; got {num_chains}.")

    xn_theoretical = compute_carothers_xn(p)
    rng = np.random.default_rng(seed)

    # Geometric distribution with termination probability q = (1 - p) gives the
    # Flory-Schulz most-probable degree of polymerization distribution.
    chain_degrees = rng.geometric(p=(1.0 - p), size=num_chains)
    molecular_weights = chain_degrees.astype(np.float64) * m0

    unique_mw, counts = np.unique(molecular_weights, return_counts=True)
    total_chains = float(np.sum(counts))
    total_mass = float(np.sum(counts * unique_mw))

    mn_sim = total_mass / total_chains
    mw_sim = float(np.sum(counts * (unique_mw**2))) / total_mass
    pdi_sim = mw_sim / mn_sim

    return MolecularWeightResult(
        chain_degrees=chain_degrees,
        molecular_weights=molecular_weights,
        xn_theoretical=xn_theoretical,
        xn_simulated=float(np.mean(chain_degrees)),
        mn_simulated=mn_sim,
        mw_simulated=mw_sim,
        pdi_simulated=pdi_sim,
        mn_theoretical=m0 * xn_theoretical,
        mw_theoretical=m0 * (1.0 + p) / (1.0 - p),
        pdi_theoretical=1.0 + p,
    )


def simulate_3d_random_walk(
    num_segments: int,
    bond_length_nm: float,
    seed: int | None = None,
) -> RandomWalkResult:
    """Generate a 3D freely-jointed random-walk polymer chain conformation."""
    if num_segments <= 0:
        raise ValueError(f"num_segments must be positive; got {num_segments}.")
    if bond_length_nm <= 0.0:
        raise ValueError(f"bond_length_nm must be positive; got {bond_length_nm}.")

    rng = np.random.default_rng(seed)
    raw_vectors = rng.normal(loc=0.0, scale=1.0, size=(num_segments, 3))
    norms = np.linalg.norm(raw_vectors, axis=1, keepdims=True)

    # Guard against the negligible probability of an exact zero-norm vector.
    zero_mask = norms[:, 0] == 0.0
    while np.any(zero_mask):
        replacement = rng.normal(loc=0.0, scale=1.0, size=(int(np.sum(zero_mask)), 3))
        raw_vectors[zero_mask] = replacement
        norms = np.linalg.norm(raw_vectors, axis=1, keepdims=True)
        zero_mask = norms[:, 0] == 0.0

    unit_vectors = raw_vectors / norms
    steps = unit_vectors * bond_length_nm

    origin = np.zeros((1, 3), dtype=np.float64)
    coordinates = np.vstack((origin, np.cumsum(steps, axis=0)))

    simulated_r = float(np.linalg.norm(coordinates[-1] - coordinates[0]))
    theoretical_rms = float(bond_length_nm * np.sqrt(num_segments))
    contour_length = float(num_segments * bond_length_nm)

    return RandomWalkResult(
        coordinates=coordinates,
        simulated_end_to_end_nm=simulated_r,
        theoretical_rms_nm=theoretical_rms,
        contour_length_nm=contour_length,
    )


def _style_2d_axis(ax: Axes) -> None:
    """Apply clean publication-grade styling to a 2D Matplotlib axis."""
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(_PALETTE["spine"])
    ax.spines["bottom"].set_color(_PALETTE["spine"])
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.tick_params(colors=_PALETTE["muted"], labelsize=9)
    ax.set_axisbelow(True)
    ax.grid(True, color=_PALETTE["grid"], linestyle="-", linewidth=0.7, alpha=0.85)


def plot_mwd_histogram(
    molecular_weights: np.ndarray,
    mn: float,
    mw: float,
    polymer_name: str,
    p: float,
) -> Figure:
    """Create the simulated molecular weight distribution histogram with Mn and Mw markers."""
    fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=140, facecolor="#FFFFFF")
    _style_2d_axis(ax)

    bins = min(50, max(20, int(np.sqrt(molecular_weights.size) * 0.55)))
    ax.hist(
        molecular_weights,
        bins=bins,
        color=_PALETTE["primary"],
        alpha=0.78,
        edgecolor="#FFFFFF",
        linewidth=0.55,
        label="Simulated Chains",
    )

    ax.axvline(
        mn,
        color=_PALETTE["crimson"],
        linestyle="--",
        linewidth=1.9,
        label=rf"$\bar{{M}}_n$ = {mn:,.1f} g/mol",
    )
    ax.axvline(
        mw,
        color=_PALETTE["teal"],
        linestyle="-.",
        linewidth=1.9,
        label=rf"$\bar{{M}}_w$ = {mw:,.1f} g/mol",
    )

    ax.set_title(
        f"Molecular Weight Distribution · {polymer_name} (p = {p:.3f})",
        fontsize=11,
        fontweight="bold",
        color=_PALETTE["ink"],
        loc="left",
        pad=12,
    )
    ax.set_xlabel("Chain Molecular Weight $M_i$ (g/mol)", fontsize=9.5, color=_PALETTE["ink"])
    ax.set_ylabel("Chain Count ($N_i$)", fontsize=9.5, color=_PALETTE["ink"])
    ax.legend(
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=_PALETTE["grid"],
        fontsize=8.8,
    )
    fig.tight_layout()
    return fig


def plot_carothers_curve(selected_p: float, selected_xn: float) -> Figure:
    """Create the Carothers degree-of-polymerization curve from 50% to 99.5% conversion."""
    fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=140, facecolor="#FFFFFF")
    _style_2d_axis(ax)

    p_grid = np.linspace(0.50, 0.995, 400)
    xn_grid = 1.0 / (1.0 - p_grid)

    ax.fill_between(
        p_grid * 100.0,
        xn_grid,
        color=_PALETTE["teal"],
        alpha=0.07,
    )
    ax.plot(
        p_grid * 100.0,
        xn_grid,
        color=_PALETTE["teal"],
        linewidth=2.2,
        label=r"Carothers Law: $\bar{X}_n = \frac{1}{1 - p}$",
    )
    ax.scatter(
        [selected_p * 100.0],
        [selected_xn],
        color=_PALETTE["crimson"],
        s=68,
        zorder=5,
        edgecolor="#FFFFFF",
        linewidth=1.4,
        label=rf"Operating Point: {selected_p * 100:.1f}% ($\bar{{X}}_n$ = {selected_xn:.1f})",
    )

    offset_x = -62.0 if selected_p > 0.84 else 14.0
    offset_y = -24.0 if selected_xn > 140.0 else 16.0
    ax.annotate(
        f"p = {selected_p:.3f}\n" + rf"$\bar{{X}}_n$ = {selected_xn:.1f}",
        xy=(selected_p * 100.0, selected_xn),
        xytext=(offset_x, offset_y),
        textcoords="offset points",
        fontsize=8.8,
        fontweight="bold",
        color=_PALETTE["ink"],
        bbox={
            "boxstyle": "round,pad=0.35",
            "fc": "#FFFFFF",
            "ec": _PALETTE["crimson"],
            "lw": 1.0,
            "alpha": 0.96,
        },
        arrowprops={"arrowstyle": "->", "color": _PALETTE["crimson"], "lw": 1.1},
    )

    ax.set_title(
        "Carothers Equation · Degree of Polymerization vs. Conversion",
        fontsize=11,
        fontweight="bold",
        color=_PALETTE["ink"],
        loc="left",
        pad=12,
    )
    ax.set_xlabel("Monomer Conversion $p$ (%)", fontsize=9.5, color=_PALETTE["ink"])
    ax.set_ylabel(r"Theoretical Degree of Polymerization ($\bar{X}_n$)", fontsize=9.5, color=_PALETTE["ink"])
    ax.set_xlim(49.5, 100.5)
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=_PALETTE["grid"],
        fontsize=8.8,
    )
    fig.tight_layout()
    return fig


def plot_3d_chain(
    coordinates: np.ndarray,
    bond_length_nm: float,
    r_sim: float,
    r_rms: float,
    polymer_name: str,
) -> Figure:
    """Plot the 3D random-walk polymer chain conformation with start/end markers."""
    fig = plt.figure(figsize=(7.6, 5.1), dpi=140, facecolor="#FFFFFF")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#FFFFFF")

    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor("#F8FAFC")
        pane.set_edgecolor(_PALETTE["grid"])

    xs, ys, zs = coordinates[:, 0], coordinates[:, 1], coordinates[:, 2]
    ax.plot(
        xs,
        ys,
        zs,
        color=_PALETTE["primary"],
        linewidth=1.35,
        alpha=0.88,
        label="Polymer Backbone",
    )

    ax.scatter(
        [xs[0]],
        [ys[0]],
        [zs[0]],
        color=_PALETTE["green"],
        s=65,
        marker="o",
        edgecolor="#FFFFFF",
        linewidth=0.8,
        label="Chain Start (0, 0, 0)",
    )
    ax.scatter(
        [xs[-1]],
        [ys[-1]],
        [zs[-1]],
        color=_PALETTE["crimson"],
        s=75,
        marker="^",
        edgecolor="#FFFFFF",
        linewidth=0.8,
        label="Chain End",
    )
    ax.plot(
        [xs[0], xs[-1]],
        [ys[0], ys[-1]],
        [zs[0], zs[-1]],
        color=_PALETTE["amber"],
        linestyle="--",
        linewidth=1.7,
        label=f"End-to-End Vector (r = {r_sim:.2f} nm)",
    )

    ax.view_init(elev=22, azim=38)
    ax.tick_params(colors=_PALETTE["muted"], labelsize=8)
    ax.set_title(
        f"3D Random-Walk Conformation · {polymer_name}\n"
        f"l = {bond_length_nm:.3f} nm   |   Simulated r = {r_sim:.2f} nm   |   "
        f"Theoretical RMS = {r_rms:.2f} nm",
        fontsize=10,
        fontweight="bold",
        color=_PALETTE["ink"],
        pad=10,
    )
    ax.set_xlabel("X (nm)", fontsize=9, color=_PALETTE["ink"], labelpad=6)
    ax.set_ylabel("Y (nm)", fontsize=9, color=_PALETTE["ink"], labelpad=6)
    ax.set_zlabel("Z (nm)", fontsize=9, color=_PALETTE["ink"], labelpad=6)
    ax.legend(
        loc="upper left",
        fontsize=8.3,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=_PALETTE["grid"],
    )
    fig.tight_layout()
    return fig


def build_observation_rows(
    m0: float,
    num_chains: int,
    seed: int,
) -> list[dict[str, str]]:
    """Build preset conversion comparison rows for lab-report observation tables."""
    rows: list[dict[str, str]] = []
    for idx, p_val in enumerate(OBSERVATION_CONVERSIONS):
        res = simulate_molecular_weights(
            m0=m0,
            p=p_val,
            num_chains=num_chains,
            seed=seed + 100 + idx,
        )
        rows.append(
            {
                "Conversion (p)": f"{p_val:.2f} ({p_val * 100:.0f}%)",
                "Theoretical Xn": f"{res.xn_theoretical:.2f}",
                "Simulated Mn (g/mol)": f"{res.mn_simulated:,.2f}",
                "Simulated Mw (g/mol)": f"{res.mw_simulated:,.2f}",
                "Simulated PDI": f"{res.pdi_simulated:.3f}",
                "Theoretical Mn (g/mol)": f"{res.mn_theoretical:,.2f}",
                "Theoretical Mw (g/mol)": f"{res.mw_theoretical:,.2f}",
                "Theoretical PDI (1+p)": f"{res.pdi_theoretical:.3f}",
            }
        )
    return rows


def rows_to_csv(rows: list[dict[str, str]]) -> str:
    """Serialize observation table rows to CSV for lab report export."""
    if not rows:
        return ""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def rows_to_markdown(rows: list[dict[str, str]]) -> str:
    """Format observation table rows as a copy-ready Markdown table."""
    if not rows:
        return ""
    headers = list(rows[0].keys())
    header_line = "| " + " | ".join(headers) + " |"
    separator_line = "| " + " | ".join("---" for _ in headers) + " |"
    data_lines = [
        "| " + " | ".join(row[col] for col in headers) + " |"
        for row in rows
    ]
    return "\n".join([header_line, separator_line, *data_lines])


def main() -> None:
    """Render the Streamlit Computational Polymer Chemistry Simulator dashboard."""
    st.set_page_config(page_title="Polymer Chemistry Simulator", layout="wide")
    inject_custom_styles()

    if "mc_seed" not in st.session_state:
        st.session_state.mc_seed = 42
    if "show_obs_table" not in st.session_state:
        st.session_state.show_obs_table = True

    # --- Sidebar Controls ---
    with st.sidebar:
        st.header("Simulation Controls")
        st.caption("Adjust polymer identity, reaction conversion, and Monte Carlo ensemble size.")

        selected_name = st.selectbox(
            "Engineering Polymer",
            options=list(POLYMER_DATABASE.keys()),
            index=0,
        )
        polymer = POLYMER_DATABASE[selected_name]

        p = st.slider(
            "Extent of Reaction / Conversion (p)",
            min_value=0.50,
            max_value=0.995,
            value=0.96,
            step=0.005,
            format="%.3f",
            help="Fractional conversion of functional groups or monomer units.",
        )
        num_chains = st.slider(
            "Simulated Polymer Chains (N)",
            min_value=1000,
            max_value=20000,
            value=5000,
            step=1000,
            help="Sample size for the Flory-Schulz molecular weight ensemble.",
        )
        num_segments = st.slider(
            "Single-Chain Segments (n)",
            min_value=50,
            max_value=1000,
            value=300,
            step=50,
            help="Number of backbone segments in the 3D random-walk conformation.",
        )

        st.divider()
        if st.button("Resample Monte Carlo Run"):
            st.session_state.mc_seed += 1
        st.caption(f"Monte Carlo Seed: `{st.session_state.mc_seed}`")

    # --- Page Header ---
    st.markdown(
        """
        <div class="lab-header-meta">
            <div class="lab-eyebrow">First-Year Engineering Chemistry · Computational Lab</div>
            <div class="lab-author-badge">Lead Developer · <strong>Shreyas Deore</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.title("Computational Polymer Chemistry & Molecular Weight Simulator")
    st.markdown(
        '<div class="lab-subtitle">'
        "Interactive simulation of Carothers polymerization kinetics, Flory–Schulz "
        "molecular weight distributions, polydispersity index (PDI), and 3D random-walk chain coils."
        "</div>",
        unsafe_allow_html=True,
    )

    render_polymer_spec_card(polymer)

    # --- Core Simulations ---
    mw_result = simulate_molecular_weights(
        m0=polymer.m0_g_per_mol,
        p=p,
        num_chains=num_chains,
        seed=st.session_state.mc_seed,
    )
    walk_result = simulate_3d_random_walk(
        num_segments=num_segments,
        bond_length_nm=polymer.bond_length_nm,
        seed=st.session_state.mc_seed,
    )

    # --- KPI Metrics Row ---
    st.subheader("Polymerization & Molecular Weight Metrics")
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)

    with kpi1:
        with st.container(border=True):
            st.metric(
                label="Degree of Polymerization (X̄ₙ)",
                value=f"{mw_result.xn_theoretical:.2f}",
                delta=f"Sim mean: {mw_result.xn_simulated:.2f}",
                delta_color="off",
                help="Theoretical Carothers value X̄ₙ = 1 / (1 - p) compared with simulated mean.",
            )
    with kpi2:
        with st.container(border=True):
            st.metric(
                label="Number-Average Weight (M̄ₙ)",
                value=f"{mw_result.mn_simulated:,.1f} g/mol",
                delta=f"{mw_result.mn_simulated - mw_result.mn_theoretical:+,.1f} vs. theory",
                help="M̄ₙ = Σ(NᵢMᵢ) / ΣNᵢ from the simulated Flory-Schulz ensemble.",
            )
    with kpi3:
        with st.container(border=True):
            st.metric(
                label="Weight-Average Weight (M̄w)",
                value=f"{mw_result.mw_simulated:,.1f} g/mol",
                delta=f"{mw_result.mw_simulated - mw_result.mw_theoretical:+,.1f} vs. theory",
                help="M̄w = Σ(NᵢMᵢ²) / Σ(NᵢMᵢ) from the simulated Flory-Schulz ensemble.",
            )
    with kpi4:
        with st.container(border=True):
            st.metric(
                label="Polydispersity Index (PDI)",
                value=f"{mw_result.pdi_simulated:.3f}",
                delta=f"{mw_result.pdi_simulated - mw_result.pdi_theoretical:+.3f} vs. (1 + p)",
                help="PDI = M̄w / M̄ₙ. Approaches 2.0 for Flory-Schulz distributions as p → 1.",
            )

    # --- Plots Row 1: MWD Histogram & Carothers Curve ---
    st.subheader("Distribution & Kinetics Analysis")
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        with st.container(border=True):
            fig_hist = plot_mwd_histogram(
                molecular_weights=mw_result.molecular_weights,
                mn=mw_result.mn_simulated,
                mw=mw_result.mw_simulated,
                polymer_name=polymer.name,
                p=p,
            )
            st.pyplot(fig_hist)
            plt.close(fig_hist)
            st.caption(
                "Heavier chains contribute disproportionately to M̄w, so M̄w always exceeds M̄ₙ "
                "for polydisperse synthetic polymers (PDI > 1)."
            )

    with chart_col2:
        with st.container(border=True):
            fig_carothers = plot_carothers_curve(
                selected_p=p,
                selected_xn=mw_result.xn_theoretical,
            )
            st.pyplot(fig_carothers)
            plt.close(fig_carothers)
            st.caption(
                "High molecular weight in step-growth polymerization requires conversion "
                "exceeding 98–99% because X̄ₙ = 1 / (1 − p) diverges steeply near p = 1."
            )

    # --- Plot Row 2: 3D Polymer Conformation ---
    st.subheader("3D Macromolecular Chain Conformation")
    walk_col_plot, walk_col_stats = st.columns([2.1, 1])

    with walk_col_plot:
        with st.container(border=True):
            fig_3d = plot_3d_chain(
                coordinates=walk_result.coordinates,
                bond_length_nm=polymer.bond_length_nm,
                r_sim=walk_result.simulated_end_to_end_nm,
                r_rms=walk_result.theoretical_rms_nm,
                polymer_name=polymer.name,
            )
            st.pyplot(fig_3d)
            plt.close(fig_3d)

    with walk_col_stats:
        with st.container(border=True):
            st.markdown("#### Coil Geometry")
            st.metric(
                label="Simulated End-to-End Distance (r)",
                value=f"{walk_result.simulated_end_to_end_nm:.3f} nm",
            )
            st.metric(
                label="Theoretical RMS Distance ⟨r²⟩¹/²",
                value=f"{walk_result.theoretical_rms_nm:.3f} nm",
            )
            st.metric(
                label="Extended Contour Length (n · l)",
                value=f"{walk_result.contour_length_nm:.2f} nm",
            )
            st.divider()
            st.caption(
                "For an isotropic 3D freely-jointed chain of $n$ bonds of length $l$, "
                "the fully stretched contour length grows linearly ($nl$), while the "
                "statistical random-coil size scales as $l\\sqrt{n}$."
            )

    # --- Governing Equations Reference (Collapsed by Default) ---
    with st.expander("Governing Equations & Physical Model"):
        eq_col1, eq_col2 = st.columns(2)
        with eq_col1:
            st.markdown("**Carothers & Flory–Schulz Distribution**")
            st.latex(r"\bar{X}_n = \frac{1}{1 - p}, \qquad P(X_i = x) = p^{x - 1}(1 - p)")
            st.latex(
                r"\bar{M}_n = \frac{\sum N_i M_i}{\sum N_i}, \qquad "
                r"\bar{M}_w = \frac{\sum N_i M_i^2}{\sum N_i M_i}, \qquad "
                r"\text{PDI} = \frac{\bar{M}_w}{\bar{M}_n}"
            )
        with eq_col2:
            st.markdown("**Freely-Jointed 3D Random-Walk Coil**")
            st.latex(r"\mathbf{R}_n = \sum_{k=1}^{n} l\,\hat{\mathbf{u}}_k, \qquad r = \|\mathbf{R}_n\|_2")
            st.latex(r"\langle r^2 \rangle^{1/2} = l\sqrt{n}")

    # --- Interactive Lab Report Observation Table ---
    st.subheader("Lab Report Observation Table")
    with st.container(border=True):
        st.markdown(
            f"Benchmark metrics for **{polymer.name}** "
            f"($M_0 = {polymer.m0_g_per_mol:.2f}\\text{{ g/mol}}$, $N = {num_chains:,}$ chains) "
            "across standard conversions $p = 0.80, 0.90, 0.95, 0.99$."
        )

        btn_col1, btn_col2, _ = st.columns([1.3, 1.4, 3])
        if btn_col1.button("Generate Observation Table", type="primary"):
            st.session_state.show_obs_table = True
        if btn_col2.button("Regenerate Table Samples"):
            st.session_state.mc_seed += 1
            st.session_state.show_obs_table = True
            st.rerun()

        if st.session_state.show_obs_table:
            obs_rows = build_observation_rows(
                m0=polymer.m0_g_per_mol,
                num_chains=num_chains,
                seed=st.session_state.mc_seed,
            )
            st.dataframe(obs_rows, hide_index=True)

            dl_col, md_col = st.columns([1, 2])
            with dl_col:
                st.download_button(
                    label="Download CSV for Lab Report",
                    data=rows_to_csv(obs_rows),
                    file_name=f"{polymer.name.split()[0].lower()}_observation_table.csv",
                    mime="text/csv",
                )
            with md_col:
                with st.expander("Copyable Markdown Table"):
                    st.code(rows_to_markdown(obs_rows), language="markdown")


if __name__ == "__main__":
    main()
