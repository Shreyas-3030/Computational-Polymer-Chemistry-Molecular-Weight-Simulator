# Computational Polymer Chemistry & Molecular Weight Simulator

**Lead Developer:** Shreyas Deore

An interactive **First-Year Engineering Chemistry** Streamlit web application for exploring polymerization kinetics, molecular weight distributions, polydispersity, and 3D polymer chain conformations.

---

## Project Overview

In polymer science and engineering, macromolecules do not have a single uniform molar mass. Instead, synthetic polymerization produces a **distribution of chain lengths** governed by reaction kinetics and monomer conversion. This simulator lets students and instructors:

1. **Compare 5 Industrial Engineering Polymers** (PE, PVC, PS, Nylon-6,6, and PET) with monomer molar mass $M_0$, backbone bond length $l$, repeating unit structure, and polymerization mechanism.
2. **Simulate Flory–Schulz Chain-Length Ensembles** across varying fractional conversions ($p$) and sample sizes ($N$).
3. **Visualize Key Distributions & Laws**:
   - Molecular Weight Distribution (MWD) histogram with $\bar{M}_n$ and $\bar{M}_w$ markers.
   - Carothers equation curve ($\bar{X}_n$ vs. conversion percentage).
   - 3D freely-jointed random-walk macromolecular coil conformation.
4. **Generate Lab-Ready Observation Tables** across $p = 0.80, 0.90, 0.95, 0.99$ with CSV export and copy-ready Markdown formatting.

---

## Mathematical Formulas

### 1. Carothers Equation (Degree of Polymerization)
For linear step-growth polymerization at fractional monomer conversion $p \in (0, 1)$:

$$\bar{X}_n = \frac{1}{1 - p}$$

### 2. Flory–Schulz Chain-Length Distribution & Molecular Weight Averages
Chain degrees of polymerization $X_i$ are sampled from a geometric distribution with termination probability $q = 1 - p$:

$$P(X_i = x) = p^{x - 1}(1 - p), \quad x \in \{1, 2, 3, \dots\}$$

Multiplying by the repeating-unit molar mass $M_0$ gives each chain's molar mass $M_i = X_i M_0$. From $N$ simulated chains:

- **Number-Average Molecular Weight ($\bar{M}_n$):**
  $$\bar{M}_n = \frac{\sum N_i M_i}{\sum N_i} \quad \left(\text{Theoretical: } \frac{M_0}{1 - p}\right)$$

- **Weight-Average Molecular Weight ($\bar{M}_w$):**
  $$\bar{M}_w = \frac{\sum N_i M_i^2}{\sum N_i M_i} \quad \left(\text{Theoretical: } \frac{M_0(1 + p)}{1 - p}\right)$$

- **Polydispersity Index ($\text{PDI}$):**
  $$\text{PDI} = \frac{\bar{M}_w}{\bar{M}_n} \quad \left(\text{Theoretical: } 1 + p \to 2.0 \text{ as } p \to 1\right)$$

### 3. 3D Random-Walk Polymer Chain Conformation
Modeling a polymer of $n$ segments of length $l$ as an isotropic 3D freely-jointed random walk:

- **Simulated End-to-End Distance:** $r = \|\mathbf{R}_n - \mathbf{R}_0\|_2$
- **Theoretical Root-Mean-Square (RMS) End-to-End Distance:**
  $$\langle r^2 \rangle^{1/2} = l\sqrt{n}$$

---

## Included Polymer Database

| Polymer | Repeating Unit | $M_0$ (g/mol) | Bond Length $l$ (nm) | Mechanism |
| --- | --- | --- | --- | --- |
| Polyethylene (PE) | `-[CH2-CH2]-` | 28.05 | 0.154 | Chain-Growth (Addition) |
| Polyvinyl Chloride (PVC) | `-[CH2-CHCl]-` | 62.49 | 0.154 | Chain-Growth (Addition) |
| Polystyrene (PS) | `-[CH2-CH(C6H5)]-` | 104.15 | 0.154 | Chain-Growth (Addition) |
| Nylon-6,6 (Polyamide) | `-[NH-(CH2)6-NH-CO-(CH2)4-CO]-` | 226.32 | 0.147 | Step-Growth (Condensation) |
| PET (Polyester) | `-[O-CH2-CH2-O-CO-C6H4-CO]-` | 192.17 | 0.145 | Step-Growth (Condensation) |

---

## Running Locally

Requires **Python 3.12+** (compatible with Python 3.10+ as well).

```bash
# 1. Create and activate a virtual environment (optional, recommended)
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the Streamlit application
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`.

---

## Deploying to Streamlit Community Cloud

1. Push `app.py`, `requirements.txt`, and `README.md` to a public (or connected) GitHub repository.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with your GitHub account.
3. Click **Create app** -> **Yup, I have an app**.
4. Select your repository, branch (e.g., `main`), and set **Main file path** to `app.py`.
5. Click **Deploy** — Streamlit Cloud will install packages from `requirements.txt` and launch the live simulator.
