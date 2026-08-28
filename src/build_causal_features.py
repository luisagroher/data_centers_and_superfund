"""
build_causal_features.py
─────────────────────────────────────────────────────────────────────────────
Reads from  : data/processed/data_center_features.gpkg
Writes to   : data/processed/data_center_causal.parquet
              data/processed/data_center_causal_data_dictionary.csv

Run         : python src/build_causal_features.py

Purpose
───────
Produces a flat, geometry-free, model-ready dataset for causal inference
in the causal analysis notebook. All exclusion flags, treatment variables,
outcome variables, and covariate encodings are defined here.

Hypotheses this dataset supports
─────────────────────────────────
H1  (DoWhy)        : post_eo → near_sf_3mi (primary binary outcome)
H1b (DoWhy)        : post_eo → dist_to_nearest_sf_mi (continuous outcome)
H2  (EconML)       : heterogeneous EO effect by census_region
H3  (KS test)      : distributional shift in dist_to_nearest_sf_mi pre/post EO
H4a (Fisher exact) : post_eo × near_sf_1mi significance test
H4b (Mann-Whitney) : dist_to_nearest_sf_mi pre vs post EO significance test

Primary sample definition
──────────────────────────
- In-pipeline DCs only (status_group in Proposed/Under Construction/Expanding)
- Exclude Northeast (pre-EO N=1)
- Exclude bulk entry spike (days_since_eo < -400, April 2024 event)
- Exclude invalid coordinates
- All rows retained with exclusion flags — use primary_sample == 1 to filter
─────────────────────────────────────────────────────────────────────────────
"""

import pandas as pd
import numpy as np
import geopandas as gpd
from pathlib import Path

# ── PATHS ────────────────────────────────────────────────────────────────────

PROCESSED_DC    = Path("data/processed/data_center_features.gpkg")
OUTPUT_PARQUET  = Path("data/processed/data_center_causal.parquet")
OUTPUT_DICT     = Path("data/processed/data_center_causal_data_dictionary.csv")

# ── CONSTANTS ────────────────────────────────────────────────────────────────

BULK_ENTRY_CUTOFF    = -400          # days_since_eo threshold
EXCLUDE_REGIONS      = ["Northeast"] # insufficient pre-EO N
PRIMARY_STATUS_GROUP = ["Proposed", "Under Construction", "Expanding"]
REFERENCE_REGION     = "South"       # dropped category in one-hot encoding

# Columns to drop — geometry, source URLs, 100% missing, redundant
COLS_TO_DROP = [
    "geometry",
    "info_source_1", "info_source_2", "info_source_3", "info_source_4",
    "info_source_5", "info_source_6", "info_source_7", "info_source_8",
    "information_source",
    "project_cost",
    "facility_size_sqft",
    "number_of_generators",
    "number_of_buildings",
    "dedicated_power_plant",
    "community_group_website_1",
    "community_group_website_2",
    "petition_url",
    "other_info",
]


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — READ + DROP GEOMETRY
# ─────────────────────────────────────────────────────────────────────────────

def read_and_flatten(path: Path) -> pd.DataFrame:
    """
    Reads dc_features.gpkg, drops geometry and irrelevant columns,
    returns a flat pandas DataFrame.
    """
    print("\n── Step 1: Read + Flatten ────────────────────────────")

    gdf = gpd.read_file(path)
    print(f"  Loaded: {len(gdf):,} rows × {len(gdf.columns)} cols")

    # Drop columns
    cols_present = [c for c in COLS_TO_DROP if c in gdf.columns]
    df = gdf.drop(columns=cols_present)
    print(f"  Dropped {len(cols_present)} columns "
          f"(geometry, source URLs, 100% missing)")
    print(f"  Remaining: {len(df.columns)} cols")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — EXCLUSION FLAGS
# ─────────────────────────────────────────────────────────────────────────────

def add_exclusion_flags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds binary exclusion flags and primary_sample indicator.
    All rows are retained — use primary_sample == 1 to filter
    to the primary causal analysis dataset.

    Exclusion criteria:
    - excl_northeast    : census_region == Northeast (pre-EO N=1)
    - excl_bulk_entry   : days_since_eo < -400 (April 2024 data entry event)
    - excl_not_pipeline : status_group not in PRIMARY_STATUS_GROUP (Proposed/Under Construction/Expanding)
    - excl_invalid_coords: invalid_coords == True
    """
    print("\n── Step 2: Exclusion Flags ───────────────────────────")

    df = df.copy()

    df["excl_northeast"]    = (
        df["census_region"].isin(EXCLUDE_REGIONS)
    ).astype(int)

    df["excl_bulk_entry"]   = (
        df["days_since_eo"] < BULK_ENTRY_CUTOFF
    ).astype(int)

    df["excl_not_pipeline"] = (
        ~df["status_group"].isin(PRIMARY_STATUS_GROUP)
    ).astype(int)

    df["excl_invalid_coords"] = (
        df["invalid_coords"] == True
    ).astype(int)

    # Primary sample — 1 if included in primary causal analysis
    df["primary_sample"] = (
        (df["excl_northeast"]     == 0) &
        (df["excl_bulk_entry"]    == 0) &
        (df["excl_not_pipeline"]  == 0) &
        (df["excl_invalid_coords"]== 0)
    ).astype(int)

    # Diagnostics
    print(f"  excl_northeast:     {df['excl_northeast'].sum():,}")
    print(f"  excl_bulk_entry:    {df['excl_bulk_entry'].sum():,}")
    print(f"  excl_not_pipeline:  {df['excl_not_pipeline'].sum():,}")
    print(f"  excl_invalid_coords:{df['excl_invalid_coords'].sum():,}")
    print(f"  primary_sample:     {df['primary_sample'].sum():,} rows included")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — TREATMENT + OUTCOME VARIABLES
# ─────────────────────────────────────────────────────────────────────────────

def add_treatment_outcomes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds clearly named treatment and outcome columns.
    Renames existing columns for clarity in modeling context.

    Treatment : post_eo → treatment (binary 0/1)
    Outcomes  : near_sf_Xmi → outcome_near_sf_Xmi (binary)
                dist_to_nearest_sf_mi → outcome_dist_mi (continuous)
    """
    print("\n── Step 3: Treatment + Outcome Variables ─────────────")

    df = df.copy()

    # Treatment
    df["treatment"] = df["post_eo"].astype(int)
    print(f"  Treatment (post_eo=1): {df['treatment'].sum():,}")
    print(f"  Control  (post_eo=0): {(df['treatment']==0).sum():,}")

    # Binary outcomes
    threshold_map = {
        "near_sf_0_5mi": "outcome_near_sf_0_5mi",
        "near_sf_1mi"  : "outcome_near_sf_1mi",
        "near_sf_3mi"  : "outcome_near_sf_3mi",
        "near_sf_5mi"  : "outcome_near_sf_5mi",
    }
    for src, dst in threshold_map.items():
        if src in df.columns:
            df[dst] = df[src].astype(int)
            print(f"  {dst}: {df[dst].sum():,} DCs ({df[dst].mean()*100:.1f}%)")

    # Continuous outcome
    df["outcome_dist_mi"] = df["dist_to_nearest_sf_mi"]
    print(f"  outcome_dist_mi: median={df['outcome_dist_mi'].median():.2f} mi")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — COVARIATE ENCODING
# ─────────────────────────────────────────────────────────────────────────────

def encode_covariates(df: pd.DataFrame) -> pd.DataFrame:
    """
    One-hot encodes census_region with South as reference category.
    Produces region_Midwest, region_Northeast, region_West dummies.

    Reference category: South (largest, best-powered region)
    """
    print("\n── Step 4: Covariate Encoding ────────────────────────")

    df = df.copy()

    # One-hot encode census_region
    region_dummies = pd.get_dummies(
        df["census_region"],
        prefix="region",
        dtype=int,
    )

    # Drop reference category (South)
    ref_col = f"region_{REFERENCE_REGION}"
    if ref_col in region_dummies.columns:
        region_dummies = region_dummies.drop(columns=[ref_col])
        print(f"  Reference region (dropped): {REFERENCE_REGION}")

    df = pd.concat([df, region_dummies], axis=1)
    print(f"  Region dummies added: {list(region_dummies.columns)}")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

def validate(df: pd.DataFrame) -> None:
    """
    Prints primary sample summary for verification before writing.
    """
    print("\n── Step 5: Primary Sample Validation ────────────────")

    primary = df[df["primary_sample"] == 1]

    print(f"  Primary sample N: {len(primary):,}")
    print(f"  Treatment=1 (post-EO): {primary['treatment'].sum():,}")
    print(f"  Treatment=0 (pre-EO):  {(primary['treatment']==0).sum():,}")

    print(f"\n  Outcome rates (primary sample):")
    for col in ["outcome_near_sf_0_5mi", "outcome_near_sf_1mi",
                "outcome_near_sf_3mi",   "outcome_near_sf_5mi"]:
        if col in primary.columns:
            rate = primary[col].mean() * 100
            n    = primary[col].sum()
            print(f"    {col}: {n:,} ({rate:.1f}%)")

    print(f"\n  outcome_dist_mi (primary sample):")
    print(f"    median: {primary['outcome_dist_mi'].median():.2f} mi")
    print(f"    mean:   {primary['outcome_dist_mi'].mean():.2f} mi")

    print(f"\n  Region breakdown (primary sample):")
    print(f"    {primary['census_region'].value_counts().to_dict()}")

    print(f"\n  Treatment × outcome_near_sf_3mi (primary sample):")
    print(pd.crosstab(
        primary["treatment"],
        primary["outcome_near_sf_3mi"],
        margins=True
    ))


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — DATA DICTIONARY
# ─────────────────────────────────────────────────────────────────────────────

def build_data_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Builds a data dictionary CSV documenting every column in the
    causal dataset — dtype, description, values, and role.
    """
    print("\n── Step 6: Data Dictionary ───────────────────────────")

    # Role and description mapping
    col_meta = {
        # Identifiers
        "facility_name"           : ("identifier", "Data center facility name", "string"),
        "address"                 : ("identifier", "Street address", "string"),
        "city"                    : ("identifier", "City", "string"),
        "state"                   : ("identifier", "State abbreviation", "2-letter string"),
        "zip"                     : ("identifier", "ZIP code", "string"),
        "county"                  : ("identifier", "County name", "string"),
        "lat"                     : ("identifier", "Latitude (WGS84)", "float"),
        "long"                    : ("identifier", "Longitude (WGS84)", "float"),

        # Treatment
        "post_eo"                 : ("treatment_raw", "Created after Jul 2025 EO", "True/False"),
        "treatment"               : ("treatment", "EO treatment indicator (post_eo as int)", "0/1"),
        "days_since_eo"           : ("covariate", "Days since EO (negative = pre-EO)", "continuous float"),
        "date_created"            : ("covariate", "Date DC first recorded in FracTracker", "datetime"),
        "date_updated"            : ("reference", "Date DC record last updated", "datetime"),

        # Primary outcome
        "outcome_near_sf_3mi"     : ("primary_outcome", "Within 3 miles of Final NPL SF site", "0/1"),

        # Secondary outcomes
        "outcome_near_sf_0_5mi"   : ("secondary_outcome", "Within 0.5 miles of Final NPL SF site", "0/1"),
        "outcome_near_sf_1mi"     : ("secondary_outcome", "Within 1 mile of Final NPL SF site", "0/1"),
        "outcome_near_sf_5mi"     : ("secondary_outcome", "Within 5 miles of Final NPL SF site", "0/1"),
        "outcome_dist_mi"         : ("secondary_outcome", "Distance to nearest Final NPL SF site (miles)", "continuous float"),

        # Raw proximity features
        "dist_to_nearest_sf_m"    : ("reference", "Distance to nearest SF boundary (meters)", "continuous float"),
        "dist_to_nearest_sf_mi"   : ("reference", "Distance to nearest SF boundary (miles)", "continuous float"),
        "nearest_sf_name"         : ("reference", "Name of nearest Final NPL SF site", "string"),
        "nearest_sf_npl_status"   : ("reference", "NPL status of nearest SF site", "F/D/N/P/R"),
        "nearest_sf_gis_area_acres": ("reference", "Area of nearest SF site (acres)", "continuous float"),
        "near_sf_0_5mi"           : ("reference", "Raw binary flag — within 0.5 miles", "0/1"),
        "near_sf_1mi"             : ("reference", "Raw binary flag — within 1 mile", "0/1"),
        "near_sf_3mi"             : ("reference", "Raw binary flag — within 3 miles", "0/1"),
        "near_sf_5mi"             : ("reference", "Raw binary flag — within 5 miles", "0/1"),
        "n_sf_within_0_5mi"       : ("covariate", "Count of SF sites within 0.5 miles", "continuous float"),
        "n_sf_within_1mi"         : ("covariate", "Count of SF sites within 1 mile", "continuous float"),
        "n_sf_within_3mi"         : ("covariate", "Count of SF sites within 3 miles", "continuous float"),
        "n_sf_within_5mi"         : ("covariate", "Count of SF sites within 5 miles", "continuous float"),

        # Covariates
        "census_region"           : ("covariate", "US Census region", "Northeast/South/Midwest/West"),
        "location_confidence"     : ("reference", "Raw location confidence level", "High/Medium/Low"),
        "location_confidence_flag": ("covariate", "High confidence coordinates (1=High)", "0/1"),
        "source_count"            : ("covariate", "Number of info sources for DC record", "0-8 int"),
        "mw"                      : ("optional_covariate", "Facility power capacity (MW)", "continuous float — 70% missing"),
        "property_size_acres"     : ("optional_covariate", "Property size (acres)", "continuous float — 32% missing in pipeline"),
        "sizerank"                : ("optional_covariate", "Size rank within dataset", "continuous float"),

        # Region dummies
        "region_Midwest"          : ("covariate", "Region dummy: Midwest (ref=South)", "0/1"),
        "region_Northeast"        : ("covariate", "Region dummy: Northeast (ref=South)", "0/1"),
        "region_West"             : ("covariate", "Region dummy: West (ref=South)", "0/1"),

        # Status
        "status"                  : ("moderator_raw", "Raw DC status from FracTracker", "string"),
        "status_group"            : ("moderator", "Collapsed status group", "Proposed/Under Construction/Operational/Expanding/Inactive"),

        # Exclusion flags
        "excl_northeast"          : ("exclusion_flag", "Excluded: Northeast region (pre-EO N=1)", "0/1"),
        "excl_bulk_entry"         : ("exclusion_flag", "Excluded: April 2024 bulk entry spike (days_since_eo < -400)", "0/1"),
        "excl_not_pipeline"       : ("exclusion_flag", "Excluded: status_group not in Proposed/Under Construction/Expanding", "0/1"),
        "excl_invalid_coords"     : ("exclusion_flag", "Excluded: invalid coordinates", "0/1"),
        "primary_sample"          : ("sample_flag", "Included in primary causal analysis (all excl flags = 0)", "0/1"),

        # Other DC metadata
        "purpose"                 : ("reference", "DC purpose/type", "string"),
        "operator_name"           : ("reference", "DC operator", "string"),
        "tenant"                  : ("reference", "DC tenant", "string"),
        "power_source"            : ("reference", "Primary power source", "string"),
        "cooling_source"          : ("reference", "Primary cooling source", "string"),
        "cooling_type"            : ("reference", "Cooling system type", "string"),
        "expected_date_online"    : ("reference", "Expected operational date", "string"),
        "community_pushback"      : ("reference", "Community opposition noted", "string"),
        "advocacy_information"    : ("reference", "Advocacy group information", "string"),
        "resistance_status"       : ("reference", "Status of community resistance", "string"),
        "nda"                     : ("reference", "NDA in place", "string"),
        "invalid_coords"          : ("reference", "Invalid coordinate flag from preprocess", "bool"),
    }

    rows = []
    for col in df.columns:
        if col in col_meta:
            role, desc, values = col_meta[col]
        else:
            role, desc, values = ("other", "", "")

        rows.append({
            "column"     : col,
            "dtype"      : str(df[col].dtype),
            "role"       : role,
            "description": desc,
            "values"     : values,
            "n_missing"  : df[col].isnull().sum(),
            "pct_missing": round(df[col].isnull().mean() * 100, 1),
        })

    data_dict = pd.DataFrame(rows)
    print(f"  Data dictionary: {len(data_dict)} columns documented")
    return data_dict


# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 — WRITE OUTPUTS
# ─────────────────────────────────────────────────────────────────────────────

def write_outputs(df: pd.DataFrame, data_dict: pd.DataFrame) -> None:
    """Write causal dataset as parquet and data dictionary as CSV."""
    print("\n── Step 7: Write Outputs ─────────────────────────────")

    OUTPUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)

    df.to_parquet(OUTPUT_PARQUET, index=False)
    data_dict.to_csv(OUTPUT_DICT, index=False)

    print(f"  ✓ Written: {OUTPUT_PARQUET}")
    print(f"    {len(df):,} rows × {len(df.columns)} cols")
    print(f"    Primary sample: {df['primary_sample'].sum():,} rows")

    print(f"  ✓ Written: {OUTPUT_DICT}")
    print(f"    {len(data_dict)} columns documented")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 55)
    print("  build_causal_features.py — processed → causal")
    print(f"  Primary status group: {PRIMARY_STATUS_GROUP}")
    print(f"  Excluded regions:     {EXCLUDE_REGIONS}")
    print(f"  Bulk entry cutoff:    days_since_eo < {BULK_ENTRY_CUTOFF}")
    print(f"  Reference region:     {REFERENCE_REGION}")
    print("=" * 55)

    df           = read_and_flatten(PROCESSED_DC)
    df           = add_exclusion_flags(df)
    df           = add_treatment_outcomes(df)
    df           = encode_covariates(df)
    validate(df)
    data_dict    = build_data_dictionary(df)
    write_outputs(df, data_dict)

    print("\n" + "=" * 55)
    print("  Done. Next: dvc add data/processed/ && git commit")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    main()