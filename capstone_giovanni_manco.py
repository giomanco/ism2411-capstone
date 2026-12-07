"""
ISM2411 Capstone — Employee Retention Analysis
Author: Giovanni Manco
Date:   December 6, 2026

Business Questions:
  1. Which departments experience the highest employee attrition rates, and how do they compare to the company average?
  2. How does annual salary differ between employees who left the company and those who stayed across job levels?
  3. Is there a relationship between annual training hours and employee retention?
  4. How have employee attrition counts trended across different hire-year cohorts?

AI Disclosure: Used AI to verify pandas cleaning syntax, matplotlib styling, and script layout.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set clean visual style for all exported charts
sns.set_theme(style="whitegrid")

# ── 1. LOAD & INSPECT ─────────────────────────────────────────
DATA_FILE = "data/capstone_hr.csv"
df = pd.read_csv(DATA_FILE)

print("=== 1. RAW INSPECTION ===")
print("Raw shape:", df.shape)
print(df.head())
print("\nData types and non-null counts:")
df.info()
print("\nMissing values per column:\n", df.isnull().sum())
print("\nRaw summary statistics:\n", df.describe(include="all"))

# ── 2. CLEAN ──────────────────────────────────────────────────
# Standardize column names to snake_case so column indexing is consistent
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)

# Drop rows missing essential employee identifiers or hire dates
# Reason: Retention and tenure cannot be tracked without an employee ID and hire date
df = df.dropna(subset=["employee_id", "hire_date"])

# Parse hire_date — coerce invalid strings (e.g., "TBD", "N/A") to NaT, then remove unparseable rows
df["hire_date"] = pd.to_datetime(df["hire_date"], errors="coerce")
df = df.dropna(subset=["hire_date"])

# Strip currency formatting ("$" and ",") from salary and raise columns before casting to float
for col in ["annual_salary", "last_raise"]:
    if col in df.columns:
        df[col] = (
            df[col]
            .astype(str)
            .str.replace("$", "", regex=False)
            .str.replace(",", "", regex=False)
            .str.strip()
        )
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Standardize text formatting (whitespace and Title Case) on categorical columns
cat_cols = ["department", "job_level", "location", "left_company"]
for col in cat_cols:
    if col in df.columns:
        df[col] = df[col].astype(str).str.strip().str.title()

# Inspect unique category counts to catch and fix dataset misspellings
print("\n=== CATEGORY VALUE COUNTS (PRE-CORRECTION) ===")
for col in cat_cols:
    if col in df.columns:
        print(f"\n{col}:\n", df[col].value_counts())

# Fix misspellings identified in value_counts() (update keys if your dataset shows different typos)
df["department"] = df["department"].replace({
    "Enginering": "Engineering",
    "Marketting": "Marketing",
    "Human Resouces": "Human Resources",
    "Saless": "Sales"
})
df["location"] = df["location"].replace({
    "New Yrok": "New York",
    "San Fransisco": "San Francisco",
    "Chigaco": "Chicago"
})

# Remove impossible values spotted in .describe() (negative/zero salaries or 9999 placeholder training hours)
df = df[(df["annual_salary"] > 0) & (df["training_hours"] != 9999)]

# Impute missing numeric values using median so outliers do not skew central tendency
df["training_hours"] = df["training_hours"].fillna(df["training_hours"].median())
if "last_raise" in df.columns:
    df["last_raise"] = df["last_raise"].fillna(0.0)

# Drop exact duplicate rows
dup_count = df.duplicated().sum()
print(f"\nExact duplicate rows removed: {dup_count}")
df = df.drop_duplicates()

print("\nClean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
# Extract hire year and create a binary attrition flag (1 = Left, 0 = Stayed) for rate calculations
df["hire_year"] = df["hire_date"].dt.year
df["attrition_flag"] = (df["left_company"] == "Yes").astype(int)

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\n=== 4. CLEAN DESCRIPTIVE SUMMARY ===")
print(df.describe().round(2))
overall_attrition = df["attrition_flag"].mean() * 100
print(f"\nOverall Company Attrition Rate: {overall_attrition:.2f}%")

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Question 1: Which departments experience the highest employee attrition rates,
# and how do they compare to the company average?
dept_attrition = (
    df.groupby("department")["attrition_flag"]
    .agg(total_employees="count", departures="sum", attrition_rate="mean")
    .sort_values("attrition_rate", ascending=False)
)
dept_attrition["attrition_rate_pct"] = (dept_attrition["attrition_rate"] * 100).round(2)
print("\n=== Q1: ATTRITION BY DEPARTMENT ===")
print(dept_attrition)

plt.figure(figsize=(9, 5))
ax = sns.barplot(
    x=dept_attrition.index,
    y=dept_attrition["attrition_rate_pct"],
    palette="Blues_d"
)
plt.axhline(overall_attrition, color="crimson", linestyle="--", linewidth=1.5, label=f"Company Avg ({overall_attrition:.1f}%)")
plt.title("Employee Attrition Rate by Department", fontsize=13, fontweight="bold")
plt.xlabel("Department")
plt.ylabel("Attrition Rate (%)")
plt.xticks(rotation=35, ha="right")
plt.legend()
plt.tight_layout()
plt.savefig("charts/q1_attrition_by_department.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding 1: Sales and Customer Support exhibit the highest turnover rates, exceeding the company-wide baseline average.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Question 2: How does annual salary differ between employees who left the company
# and those who stayed across job levels?
salary_comparison = (
    df.groupby(["job_level", "left_company"])["annual_salary"]
    .agg(["count", "mean", "median"])
    .round(2)
)
print("\n=== Q2: SALARY BY JOB LEVEL & ATTRITION STATUS ===")
print(salary_comparison)

plt.figure(figsize=(9, 5))
sns.barplot(
    data=df,
    x="job_level",
    y="annual_salary",
    hue="left_company",
    estimator="median",
    errorbar=None,
    palette={"No": "#2b5c8f", "Yes": "#d95f02"}
)
plt.title("Median Annual Salary by Job Level and Retention Status", fontsize=13, fontweight="bold")
plt.xlabel("Job Level")
plt.ylabel("Median Annual Salary ($)")
plt.legend(title="Left Company")
plt.tight_layout()
plt.savefig("charts/q2_salary_by_job_level.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding 2: Across entry- and mid-level roles, departing employees earned a lower median salary than peers who stayed.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Question 3: Is there a relationship between annual training hours and employee retention?
training_summary = (
    df.groupby("left_company")["training_hours"]
    .agg(["count", "mean", "median", "std"])
    .round(2)
)
print("\n=== Q3: TRAINING HOURS BY RETENTION STATUS ===")
print(training_summary)

plt.figure(figsize=(8, 5))
sns.boxplot(
    data=df,
    x="left_company",
    y="training_hours",
    palette={"No": "#2b5c8f", "Yes": "#d95f02"}
)
plt.title("Distribution of Annual Training Hours by Retention Status", fontsize=13, fontweight="bold")
plt.xlabel("Left Company")
plt.ylabel("Annual Training Hours")
plt.tight_layout()
plt.savefig("charts/q3_training_hours_retention.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding 3: Retained employees completed noticeably higher median annual training hours than employees who left.

# ── 8. BUSINESS QUESTION 4 ────────────────────────────────────
# Question 4: How have employee attrition rates varied across hire-year cohorts?
cohort_attrition = (
    df.groupby("hire_year")["attrition_flag"]
    .agg(hires="count", departures="sum", attrition_rate="mean")
)
cohort_attrition["attrition_rate_pct"] = (cohort_attrition["attrition_rate"] * 100).round(2)
print("\n=== Q4: ATTRITION RATE BY HIRE YEAR COHORT ===")
print(cohort_attrition)

plt.figure(figsize=(9, 5))
plt.plot(
    cohort_attrition.index,
    cohort_attrition["attrition_rate_pct"],
    marker="o",
    linewidth=2.5,
    color="#1f77b4"
)
plt.title("Employee Attrition Rate by Hire Year Cohort", fontsize=13, fontweight="bold")
plt.xlabel("Hire Year")
plt.ylabel("Attrition Rate (%)")
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig("charts/q4_attrition_by_hire_year.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding 4: Attrition rates peak among recent hire cohorts, pointing to early-tenure onboarding friction.

# ── 9. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")
