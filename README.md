# HealthGuard — Privacy-Aware Healthcare Analytics Platform

**MSc COMP6265 Data Economy · Team 9**

## Overview

HealthGuard is an interactive analytics platform developed as part of the COMP6265 Data Economy module. The system demonstrates how k-anonymity can be operationalised within a realistic healthcare context, combining a privacy enforcement engine with a role-based governance layer and a structured audit trail.

The central design principle is that no individual patient record should ever be directly retrievable. Before any query executes, the dataset is anonymised through generalisation (exact ages are replaced with age-group bands) and suppression (records belonging to equivalence classes smaller than the configured k threshold are removed). A policy engine then evaluates every incoming query against nine ordered governance policies, covering concerns such as direct identifier access, raw quasi-identifier grouping, small cohort disclosure risk, and role-permission enforcement.

## Getting Started

### Prerequisites

- Python 3.12 or later
- pip

### Installation

```bash
git clone https://github.com/iam-vin243/healthguard.git
cd healthguard

python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### Running the application

```bash
streamlit run app.py
```

The application will be available at `http://localhost:8501`.

#### Recommended Demo Order

**Step 1 — Start with synthetic data (recommended first)**

When the app opens, use the built-in synthetic dataset to explore all features and see meaningful results immediately — no download required.

1. In the **Dataset & Anonymisation** tab → select **Generate synthetic dataset**
2. Set records to **2,000–5,000** (5,000 recommended for best trade-off curves)
3. Click **Generate Dataset**
4. Click  **Apply K-Anonymity** (keep k=3 to start)
5. Explore the **Query Engine** tab — run queries and click the governance demo buttons
6. Go to **Privacy vs Utility** tab → click **▶ Run Sweep** — you will see clear suppression curves rising from ~3% at k=2 to ~60% at k=15
7. Check the **Audit Log** tab to see all query decisions recorded

This is the best way to demonstrate the privacy–utility trade-off visually, since the synthetic data is designed to produce meaningful suppression at low k values.

**Step 2 — Switch to the real Kaggle dataset**

1. Upload the `healthcare_dataset.csv` which is present in the `code.zip` file.
    OR Download `healthcare_dataset.csv` from:
   [https://www.kaggle.com/datasets/prasad22/healthcare-dataset](https://www.kaggle.com/datasets/prasad22/healthcare-dataset)
2. Place the file in the same directory as `app.py`
3. In the app → **Dataset & Anonymisation** tab → select **Upload Kaggle CSV**
4. Upload the file and click **Apply K-Anonymity**

> **Important:** With 55,500 records and 4 quasi-identifiers, suppression will show as 0% at k=3. This is **mathematically correct** — each equivalence class already contains ~144 records on average, well above k=3, so nothing needs suppressing. To see visible suppression with the Kaggle data, increase k to **50 or above** in the sidebar, or add `Insurance_Provider` and `Test_Results` as additional quasi-identifiers.

## Repository Structure

```
app.py            Main Streamlit application (all five tabs)
data_loader.py    Dataset loading, column standardisation, and synthetic data generation
k_anonymity.py    Core anonymisation engine: generalisation, suppression, and utility metrics
policy_engine.py  Governance policy set (P01–P09) and role permission definitions
query_engine.py   Policy-gated query execution with small-cell suppression
logger.py         Session-scoped audit logger with CSV export
requirements.txt  Pinned Python dependencies
```

## Application Structure

The interface is organised across five tabs, each addressing a distinct stage of the privacy-preserving analytics workflow.

**Dataset and Anonymisation** — The user either generates a synthetic dataset (between 500 and 5,000 records) or uploads a real healthcare CSV. K-anonymity is then applied with configurable parameters: the k threshold, the set of quasi-identifiers, and the age bin width. The anonymised view suppresses all direct identifiers and replaces exact ages with generalised groups.

**Query Engine** — Aggregate queries (mean, median, sum, count, min, max) are submitted against the anonymised dataset, grouped by a chosen quasi-identifier. Each query is evaluated by the policy engine before execution. Result cells with fewer than k records are additionally suppressed at query time. Two demonstration buttons illustrate how a row-access request and a raw-age grouping are rejected by the governance layer.

**Privacy vs Utility Analysis** — A parameter sweep runs anonymisation across a user-defined range of k values and plots four metrics simultaneously: suppression percentage, records retained, billing mean absolute error, and the number of distinct quasi-identifier combinations. This provides a direct visualisation of the fundamental privacy–utility trade-off.

**Governance** — The policy evaluation interface allows any role/operation/column combination to be tested against the policy engine in isolation. A reference panel lists all nine policies with their triggering conditions and applicable roles, alongside the full role permissions matrix.

**Audit Log** — Every query attempt, governance decision, and system event is recorded with a timestamp, the role that initiated the action, the policy triggered, and the allow/deny outcome. The full log can be exported as a CSV file.

## Governance Policies

Nine policies are evaluated in order for each incoming operation. The first policy that triggers returns a denial; if all pass, the query is permitted.

| ID | Policy | Trigger condition |
|---|---|---|
| P01 | Row-Level Access Prohibition | Any row-access or unaggregated export operation |
| P02 | Direct Identifier Access Blocked | Query references Name, Doctor, Room Number, Hospital, or Admission Date |
| P03 | Raw Age Quasi-Identifier Violation | Group-by or column field set to `Age` rather than `Age_Group` |
| P04 | Small Cohort Privacy Threshold | Result group size falls below k |
| P05 | Quasi-Identifier Combination Risk | Three or more quasi-identifier filters applied simultaneously |
| P06 | Role Permission Denied | Requested operation outside the role's permitted set |
| P07 | Unaggregated Export Prohibited | Export attempted without the aggregate flag |
| P08 | Anonymised Dataset Not Available | Query submitted before k-anonymity has been applied |
| P09 | Insufficient Dataset Size | Fewer than 50 records remain after anonymisation |

## Role Permissions

| Operation | analyst | researcher | auditor | admin |
|---|---|---|---|---|
| aggregate | ✓ | ✓ | — | ✓ |
| filter | ✓ | ✓ | — | ✓ |
| visualise | ✓ | ✓ | — | ✓ |
| compare | — | ✓ | — | ✓ |
| configure | — | — | — | ✓ |
| view_audit | — | — | ✓ | ✓ |

## Using an External Dataset

A Kaggle-formatted healthcare CSV can be loaded via the upload option in the Dataset tab. Column names are normalised automatically to account for spacing and capitalisation differences. The minimum required columns are `Age`, `Gender`, and `Admission_Type`; all others are treated as optional.

## Implementation Notes

The k-anonymity implementation does not rely on any external privacy library. Generalisation and suppression are performed directly using pandas groupby operations, which keeps the logic transparent and auditable. The policy engine follows a chain-of-responsibility pattern — each policy is an independent method that either returns a denial or passes control to the next rule in the sequence.

## Dependencies

All dependencies are pinned in `requirements.txt`. The application requires Python 3.12 or later.

```
streamlit==1.57.0
plotly==6.7.0
pandas==3.0.1
numpy==2.3.5
```

## Licence

This project was developed for academic purposes as part of the MSc COMP6265 Data Economy module. It is not intended for production deployment and should not be used for clinical or operational decision-making.
