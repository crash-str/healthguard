"""Loads the healthcare dataset or generates a synthetic fallback with standardised column names."""

import os
import numpy as np
import pandas as pd

STANDARD_COLUMNS = [
    "Age", "Gender", "Blood_Type", "Medical_Condition",
    "Insurance_Provider", "Admission_Type", "Billing_Amount",
    "Medication", "Test_Results", "Hospital", "Doctor",
    "Name", "Room_Number", "Date_of_Admission",
]

SENSITIVE_DIRECT_IDS = ["Name", "Doctor", "Room_Number", "Hospital"]

QUASI_IDENTIFIERS_DEFAULT = ["Age_Group", "Gender", "Blood_Type", "Admission_Type"]

SENSITIVE_ATTRIBUTES = ["Medical_Condition", "Test_Results", "Medication"]


def generate_synthetic(n: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Generates a realistic synthetic healthcare dataset with skewed distributions."""
    rng = np.random.default_rng(seed)

    conditions = ["Diabetes", "Hypertension", "Asthma", "Cancer",
                  "Arthritis", "Obesity", "Heart Disease", "Kidney Disease"]
    condition_weights = [0.20, 0.18, 0.12, 0.08, 0.14, 0.10, 0.10, 0.08]

    blood_types = ["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"]
    blood_weights = [0.30, 0.06, 0.09, 0.02, 0.04, 0.01, 0.41, 0.07]

    genders = ["Male", "Female"]
    insurers = ["Aetna", "Blue Cross", "Medicare", "UnitedHealth", "Cigna"]
    admit_types = ["Emergency", "Elective", "Urgent"]
    admit_weights = [0.35, 0.45, 0.20]
    results = ["Normal", "Abnormal", "Inconclusive"]
    hospitals = [f"City Hospital {i}" for i in range(1, 8)]
    doctors = [f"Dr. {n}" for n in
               ["Smith", "Jones", "Patel", "Williams", "Brown", "Taylor", "Lee",
                "Garcia", "Martinez", "Anderson", "Thomas", "Jackson"]]
    medications = ["Aspirin", "Metformin", "Lisinopril",
                   "Atorvastatin", "Omeprazole", "Ibuprofen", "Amoxicillin"]

    # bimodal age: younger adults + elderly (realistic healthcare skew)
    ages_young = rng.integers(18, 45, int(n * 0.4))
    ages_old = rng.integers(60, 90, int(n * 0.4))
    ages_mid = rng.integers(45, 60, n - len(ages_young) - len(ages_old))
    ages = np.concatenate([ages_young, ages_mid, ages_old])
    rng.shuffle(ages)

    # log-normal billing (realistic cost distribution)
    billing = np.exp(rng.normal(9.5, 1.1, n)).round(2)
    billing = np.clip(billing, 500, 120_000)

    df = pd.DataFrame({
        "Name": [f"Patient_{i:05d}" for i in range(n)],
        "Age": ages,
        "Gender": rng.choice(genders, n),
        "Blood_Type": rng.choice(blood_types, n, p=blood_weights),
        "Medical_Condition": rng.choice(conditions, n, p=condition_weights),
        "Date_of_Admission": pd.date_range("2019-01-01", periods=n, freq="9h"),
        "Doctor": rng.choice(doctors, n),
        "Hospital": rng.choice(hospitals, n),
        "Insurance_Provider": rng.choice(insurers, n),
        "Billing_Amount": billing,
        "Room_Number": rng.integers(100, 600, n),
        "Admission_Type": rng.choice(admit_types, n, p=admit_weights),
        "Discharge_Date": pd.date_range("2019-01-05", periods=n, freq="9h"),
        "Medication": rng.choice(medications, n),
        "Test_Results": rng.choice(results, n, p=[0.55, 0.30, 0.15]),
    })
    return df


def standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalises column names to Title_Snake_Case."""
    df = df.copy()
    df.columns = (df.columns
                    .str.strip()
                    .str.replace(r"[\s\-]+", "_", regex=True)
                    .str.title()
                    .str.replace("_Of_", "_of_"))
    return df


def add_age_groups(df: pd.DataFrame, bin_size: int = 10) -> pd.DataFrame:
    """Adds Age_Group column."""
    df = df.copy()
    bins = list(range(0, 110, bin_size))
    labels = [f"{b}–{b + bin_size - 1}" for b in bins[:-1]]
    df["Age_Group"] = pd.cut(df["Age"], bins=bins, labels=labels, right=False)
    return df


def load_dataset(path: str | None = None, n_synthetic: int = 2000) -> pd.DataFrame:
    """
    Primary loader. Returns a standardised, enriched DataFrame.
    Loads from CSV at `path` if it exists, otherwise generates synthetic data.
    """
    if path and os.path.exists(path):
        df = pd.read_csv(path)
        df = standardise_columns(df)
    else:
        df = generate_synthetic(n_synthetic)

    required = ["Age", "Gender", "Admission_Type"]
    for col in required:
        if col in df.columns:
            df = df.dropna(subset=[col])

    if "Age" in df.columns:
        df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
        df = df.dropna(subset=["Age"])
        df["Age"] = df["Age"].astype(int)

    for col in ["Gender", "Blood_Type", "Admission_Type",
                "Medical_Condition", "Test_Results"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.title()

    if "Billing_Amount" in df.columns:
        df["Billing_Amount"] = pd.to_numeric(df["Billing_Amount"], errors="coerce")

    df = add_age_groups(df, bin_size=10)
    df = df.reset_index(drop=True)
    return df
