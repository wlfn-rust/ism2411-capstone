"""
ISM2411 Capstone — IT Help Desk Ticket Analysis
Author: [Your Name]
Date:   [Submission Date]

Business Questions:
  1. [Choose and enter your instructor-approved question 1]
  2. [Choose and enter your instructor-approved question 2]
  3. [Choose and enter your instructor-approved question 3]

AI Disclosure: AI was used to help adapt the Python/pandas/matplotlib
syntax and build the data-cleaning script. The student must choose the
business questions, interpret the results, and write the report.
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── PROJECT PATHS ─────────────────────────────────────────────
# Keep this script in the project folder and the raw CSV in data/.
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
CHART_DIR = PROJECT_DIR / "charts"
DATA_FILE = DATA_DIR / "capstone_it_helpdesk.csv"
CLEAN_FILE = DATA_DIR / "clean_data.csv"
CHART_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

# ── 1. LOAD ───────────────────────────────────────────────────
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print("\nMissing values before cleaning:")
print(df.isnull().sum())
print("\nNumeric description before cleaning:")
print(df.describe())

# ── 2. CLEAN ──────────────────────────────────────────────────
# Standardize column names so they are easier to reference in Python.
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Remove exact duplicate rows. The same ticket should not be counted twice.
before = len(df)
df = df.drop_duplicates()
print(f"\nExact duplicate rows removed: {before - len(df)}")

# Ticket ID is the identifier for each support request. Remove rows with
# a missing ID (none are expected in this dataset) and duplicate IDs.
df = df.dropna(subset=["ticket_id"])
df = df.drop_duplicates(subset=["ticket_id"], keep="first")

# Parse dates after standardizing the column name. errors='coerce' turns
# blanks and invalid text such as TBD/unknown into NaT.
df["opened_date"] = pd.to_datetime(df["opened_date"], format="mixed", errors="coerce")

# A missing or invalid opened date cannot be used for weekday/month analysis.
bad_dates = df["opened_date"].isna().sum()
print("Rows with missing/invalid opened dates:", bad_dates)
df = df.dropna(subset=["opened_date"])

# Convert billed_amount from strings such as "$1,299.00" and "-$45.00"
# to numeric values. Negative amounts are credits for missed service deadlines,
# so preserve them rather than treating them as bad data.
df["billed_amount"] = (
    df["billed_amount"]
    .astype(str)
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
)
df["billed_amount"] = pd.to_numeric(df["billed_amount"], errors="coerce")

# Resolution time is expected to be nonnegative. The describe() output
# shows an extreme 9,999-hour value that is not a realistic ticket duration;
# remove that placeholder. Keep other positive values for analysis.
df["resolution_hours"] = pd.to_numeric(df["resolution_hours"], errors="coerce")
impossible_resolution = df["resolution_hours"].isna() | (df["resolution_hours"] < 0) | (df["resolution_hours"] >= 9999)
print("Impossible/missing resolution values removed:", impossible_resolution.sum())
df = df.loc[~impossible_resolution].copy()

# Standardize category text by trimming extra spaces and fixing capitalization.
df["category"] = df["category"].astype("string").str.strip().str.title()

# Correct the observed misspellings after standardizing case and spaces.
df["category"] = df["category"].replace({
    "Netwrok": "Network",
    "Hard Ware": "Hardware"
})

# Standardize the other text columns too, so groupby results do not split
# the same label across capitalization or whitespace variations.
for col in ["priority", "channel", "client_size"]:
    df[col] = df[col].astype("string").str.strip().str.title()

# Blank channels are retained as "Unknown" rather than deleting tickets.
# This keeps valid ticket records in overall counts while making missing
# channel data visible as its own group.
df["channel"] = df["channel"].fillna("Unknown")

# Satisfaction is a voluntary survey score. Do not invent scores for clients
# who skipped the survey; leave missing values out of satisfaction averages.
df["satisfaction"] = pd.to_numeric(df["satisfaction"], errors="coerce")
invalid_satisfaction = df["satisfaction"].notna() & ~df["satisfaction"].between(1, 5)
df.loc[invalid_satisfaction, "satisfaction"] = pd.NA

print("\nClean shape:", df.shape)
print("\nMissing values after cleaning:")
print(df.isnull().sum())
print("\nCategory values after cleaning:")
print(df["category"].value_counts(dropna=False))

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["weekday"] = df["opened_date"].dt.day_name()
df["weekday_number"] = df["opened_date"].dt.dayofweek
df["month"] = df["opened_date"].dt.month
df["month_name"] = df["opened_date"].dt.month_name()
df["quarter"] = df["opened_date"].dt.quarter
df["year"] = df["opened_date"].dt.year

# The assignment defines service deadlines as 8 hours for High priority
# and 4 hours for Critical priority. No deadline was specified for Low/Medium.
df["deadline_hours"] = df["priority"].map({"High": 8, "Critical": 4})
df["missed_deadline"] = (
    df["deadline_hours"].notna()
    & (df["resolution_hours"] > df["deadline_hours"])
)

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df[["resolution_hours", "billed_amount", "satisfaction"]].describe())

print("\nTickets by category:")
print(df["category"].value_counts())

print("\nAverage resolution hours by priority:")
print(df.groupby("priority")["resolution_hours"].mean().sort_values(ascending=False))

print("\nAverage satisfaction by channel (skipped surveys excluded):")
print(df.groupby("channel")["satisfaction"].mean().sort_values(ascending=False))

print("\nTickets by weekday:")
print(df["weekday"].value_counts())

# Save the cleaned dataset for reuse.
df.to_csv(CLEAN_FILE, index=False)

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Enter your instructor-approved question here.
# Use your own analysis code and write your numeric finding as a comment.
# Example chart pattern (replace the example column/aggregation as needed):
#
# result = df.groupby("category")["resolution_hours"].mean().sort_values()
# ax = result.plot(kind="bar", figsize=(9, 5))
# plt.title("Your descriptive chart title")
# plt.xlabel("Your x-axis measure")
# plt.ylabel("Your y-axis measure (hours)")
# plt.tight_layout()
# plt.savefig(CHART_DIR / "question_1.png", dpi=150, bbox_inches="tight")
# plt.show()
# Finding: [Write your own one-sentence finding using the calculated numbers.]

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Enter your instructor-approved question here.
# Add your own analysis, a labeled chart saved in charts/, and a numeric finding.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Enter your instructor-approved question here.
# Add your own analysis, a labeled chart saved in charts/, and a numeric finding.

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
print(f"\nCapstone cleaning complete. Clean data saved to: {CLEAN_FILE}")
print(f"Charts should be saved to: {CHART_DIR}")
