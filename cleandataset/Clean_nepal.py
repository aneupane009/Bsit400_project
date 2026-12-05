"""
Clean the World Bank dataset for the BSIT400 project: keep Nepal only,
keep only the columns the project needs, derive the modelling variables.

Usage:  python clean_nepal.py
Needs:  pip install pandas openpyxl
"""
import pandas as pd

INPUT_FILE  = r"C:\Users\ankit\Downloads\WorldBank.xlsx"
OUTPUT_XLSX = "Nepal_clean.xlsx"
OUTPUT_CSV  = "Nepal_clean.csv"

# 1. Load ---------------------------------------------------------------
df = pd.read_excel(INPUT_FILE)
print("Raw data:", df.shape)

# 2. Keep Nepal only ----------------------------------------------------
nepal = df[df["Country Name"].str.strip().str.lower() == "nepal"].copy()
print("Nepal rows:", len(nepal))

# 3. Keep only the columns the project uses ------------------------------
#    (birth rate, death rate, internet, infant mortality, life expectancy,
#     density, unemployment are not part of D(P, G) -> dropped)
nepal = nepal[[
    "Country Name", "Year",
    "GDP (USD)",
    "GDP per capita (USD)",
    "Electric power consumption (kWh per capita)",
]]

# 4. Rename to short, code-friendly names --------------------------------
nepal = nepal.rename(columns={
    "Country Name": "Country",
    "GDP (USD)": "GDP_USD",
    "GDP per capita (USD)": "GDP_pc_USD",
    "Electric power consumption (kWh per capita)": "Elec_kWh_pc",
})

# 5. Remove duplicates and rows missing the key variables ---------------
nepal = nepal.drop_duplicates(subset="Year")
nepal = nepal.dropna(subset=["GDP_USD", "GDP_pc_USD", "Elec_kWh_pc"])
nepal = nepal[(nepal["GDP_pc_USD"] > 0) & (nepal["Elec_kWh_pc"] > 0)]

# 6. Derive the project variables ---------------------------------------
# The file has no Population column, so recover it:
#   GDP per capita = GDP / Population  ->  Population = GDP / GDP per capita
population = nepal["GDP_USD"] / nepal["GDP_pc_USD"]

nepal["P_millions"]  = population / 1e6            # x1  (millions)
nepal["G_thousands"] = nepal["GDP_pc_USD"] / 1e3   # x2  (thousands of USD)
# kWh per capita * population = total kWh;  1 TWh = 1e9 kWh
nepal["D_TWh"] = nepal["Elec_kWh_pc"] * population / 1e9   # y  (TWh)

# 7. Final tidy table ----------------------------------------------------
clean = (nepal[["Country", "Year", "P_millions", "G_thousands",
                "D_TWh", "Elec_kWh_pc", "GDP_pc_USD"]]
         .sort_values("Year")
         .reset_index(drop=True)
         .round(6))

print(clean.to_string())
print(f"\nYears kept: {clean['Year'].min()}-{clean['Year'].max()} ({len(clean)} rows)")

clean.to_excel(OUTPUT_XLSX, index=False)
clean.to_csv(OUTPUT_CSV, index=False)
print(f"Saved {OUTPUT_XLSX} and {OUTPUT_CSV}")