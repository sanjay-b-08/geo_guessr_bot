from datasets import load_dataset, load_dataset_builder
import matplotlib.pyplot as plt
import geopandas as gp

# Identify Dataset (On Huggingface, the dataset is called Reubencf/streetview-global)
dataset_name = "Reubencf/streetview-global"

# Path to country boundary Shapefile
shapefile_path = "../data/raw/country_boundaries_50m/ne_50m_admin_0_countries.shp"

# Load dataset info
data_builder = load_dataset_builder(dataset_name)
dataset = load_dataset(dataset_name, split="train")

# Load country boundaries
countries = gp.read_file(shapefile_path)

# Display the dataset description
#print("\nDATASET DESCRIPTION:")
#print(data_builder.info.description)

# Display the dataset features
#print("\nDATASET FEATURES:")
#for feature, data_type in data_builder.info.features.items():
#    print(f"{feature}: {data_type}")

# Get basic dataset information
#print("\nNUMBER OF IMAGES:")
#print(len(dataset))

# Remove the image column so we can inspect metadata
metadata = dataset.remove_columns("image")

# Display the first five records
#print("\nFIRST FIVE RECORDS:")
#print(metadata.select(range(5)).to_pandas().to_string(index=False))

# Count images by region
#print("\nIMAGES PER REGION:")
#print(metadata.to_pandas()["region"].value_counts().to_string())

# Display basic information
# print("\nCOUNTRY BOUNDARY DATA:")
# print("Number of features:", len(countries))

# print("\nAvailable columns:")
# print(countries.columns.tolist())

# print("\nFirst five countries:")
# print(countries[["ADMIN", "ISO_A3"]].head())

# Visualizing the data
latitudes = metadata["latitude"]
longitudes = metadata["longitude"]

valid_coordinates = [
    -90 <= lat <= 90 and -180 <= lon <= 180
    for lat, lon in zip(latitudes, longitudes)
]

#print("Total images:", len(metadata))
#print("Valid coordinates:", sum(valid_coordinates))
#print("Invalid coordinates:", len(metadata) - sum(valid_coordinates))

plt.figure(figsize = (12,6))
plt.scatter(longitudes, latitudes, s=2, alpha = 0.5)

plt.title("Geographic Distribution of Street View Images")
plt.xlabel("Longitudes")
plt.ylabel("Latitudes")

plt.xlim(-180, 180)
plt.ylim(-90, 90)
plt.grid(True)

# plt.show()

# Both datasets sharing same coordinate system
countries = countries.to_crs("EPSG:4326")

image_data = metadata.to_pandas()

# Turn every image's latitude and longitude into a geographic point
image_points = gp.GeoDataFrame(
    image_data[["id", "latitude", "longitude"]],
    geometry=gp.points_from_xy(
        image_data["longitude"],
        image_data["latitude"]
    ),
    crs="EPSG:4326"
)

# Match each image point to the country polygon containing it
matched = gp.sjoin(
    image_points, # geometric points
    countries[["ADMIN", "ISO_A3", "geometry"]], # country polygons
    how="left", # keep all image points, even if not matched
    predicate="within" # check if point is within polygon
)

# Add original region labels to our matched dataset
original_metadata = metadata.to_pandas()

matched = matched.merge(
    original_metadata[["id", "region"]],
    on="id",
    how="left"
)

# Extract the text before " - "
prefix = matched["region"].str.split(" - ", n=1).str[0]

# Standardize country abbreviations
aliases = {
    "USA": "United States of America",
    "UAE": "United Arab Emirates",
    "UK": "United Kingdom"
}

prefix = prefix.replace(aliases)

# Create a lookup from country names to ISO codes
country_codes = (
    countries.drop_duplicates("ADMIN")
    .set_index("ADMIN")["ISO_A3"]
)

# Identify unmatched images whose region prefix is a recognized country
fallback_admin = prefix.where(
    matched["ADMIN"].isna()
).map(
    lambda name: name if name in country_codes.index else None
)

fallback_mask = matched["ADMIN"].isna() & fallback_admin.notna()

# Fill in the missing country labels
matched.loc[fallback_mask, "ADMIN"] = fallback_admin[fallback_mask]

matched.loc[fallback_mask, "ISO_A3"] = (
    fallback_admin[fallback_mask].map(country_codes)
)

# Report the results
#print("\nUPDATED COUNTRY LABELING RESULTS:")
#print("Total images:", len(matched))
#print("Recovered using region labels:", fallback_mask.sum())
#print("Successfully labeled:", matched["ADMIN"].notna().sum())
#print("Still unmatched:", matched["ADMIN"].isna().sum())


# Display the results
# print("\nCOUNTRY LABELING RESULTS:")
# print(matched[["id", "latitude", "longitude", "ADMIN", "ISO_A3"]].head(10))

# print("\nTotal image points:", len(image_points))
# print("Successfully matched:", matched["ADMIN"].notna().sum())
# print("Unmatched:", matched["ADMIN"].isna().sum())


#print("\nUNMATCHED REGION LABEL ANALYSIS:")
#print("Total unmatched:", len(unmatched))
#print("With country-city format:", has_country_prefix.sum())
#print("Without country-city format:", (~has_country_prefix).sum())

#print("\nCOUNTRY-CITY LABELS:")
#print(
#    unmatched.loc[has_country_prefix, "region"]
#    .value_counts()
#    .to_string()
#)

#print("\nOTHER REGION LABELS:")
#print(
#    unmatched.loc[~has_country_prefix, "region"]
#    .value_counts()
#    .to_string()
#)

# Inspect the remaining unmatched region labels
unmatched = matched[matched["ADMIN"].isna()].copy()

#print("\nREMAINING UNMATCHED REGIONS:")
#print(unmatched["region"].value_counts())

#print("\nSAMPLE UNMATCHED RECORDS:")
#print(unmatched[["id", "latitude", "longitude", "region"]].head(15))

# Find the nearest country to each unmatched image

# Keep only the unmatched images
unmatched_points = matched.loc[
    matched["ADMIN"].isna(),
    ["id", "latitude", "longitude", "region", "geometry"]
].copy()

# Convert both datasets to a projected coordinate system
unmatched_projected = unmatched_points.to_crs("EPSG:3857")
countries_projected = countries[["ADMIN", "geometry"]].to_crs("EPSG:3857")

# Find the nearest country for each point
nearest = gp.sjoin_nearest(
    unmatched_projected,
    countries_projected,
    how="left",
    distance_col="distance_m"
)

# Display the closest countries and distances
#print("\nNEAREST COUNTRY RESULTS:")
#print(
#    nearest[["region", "ADMIN", "distance_m"]]
#    .head(20)
#)

# See how many points are within different distances
#print("\nDISTANCE BREAKDOWN:")
#for distance in [1000, 5000, 10000, 25000, 50000]:
#    count = (nearest["distance_m"] <= distance).sum()
#    print(f"Within {distance:,} meters: {count}")

# Group unmatched images by their nearest country
#print("\nNEAREST COUNTRY COUNTS:")

#print(
#    nearest.groupby("ADMIN")
#    .agg(
#        image_count=("id", "count"),
#        min_distance=("distance_m", "min"),
#        avg_distance=("distance_m", "mean"),
#        max_distance=("distance_m", "max")
#    )
#    .sort_values("image_count", ascending=False)
#    .round(1)
#)

# Examine nearest-country assignments by original region
#print("\nREGION AND NEAREST COUNTRY:")
#print(
#    nearest.groupby(["region", "ADMIN"])
#    .size()
#    .sort_values(ascending=False)
#)

# Recover unmatched images using nearest-country information

# Use a 5 km distance threshold
recovery_mask = (
    matched["ADMIN"].isna()
    & (nearest["distance_m"] <= 5000)
)

# Get the nearest country names
recovered_countries = nearest.loc[recovery_mask, "ADMIN"].copy()

# Map territories to their sovereign country
territory_aliases = {
    "Hong Kong S.A.R.": "China",
    "Macao S.A.R": "China"
}

recovered_countries = recovered_countries.replace(territory_aliases)

# Apply recovered country names
matched.loc[recovery_mask, "ADMIN"] = recovered_countries

# Recreate ISO code lookup
country_codes = (
    countries.drop_duplicates("ADMIN")
    .set_index("ADMIN")["ISO_A3"]
)

# Add ISO codes for recovered labels
matched.loc[recovery_mask, "ISO_A3"] = (
    recovered_countries.map(country_codes)
)

# Report updated results
#print("\nFINAL COUNTRY LABELING RESULTS:")
#print("Total images:", len(matched))
#print("Recovered using nearest country:", recovery_mask.sum())
#print("Successfully labeled:", matched["ADMIN"].notna().sum())
#print("Still unmatched:", matched["ADMIN"].isna().sum())

# Count images per country
country_counts = (
    matched[matched["ADMIN"].notna()]
    .groupby("ADMIN")
    .size()
    .sort_values(ascending=False)
)

#print("\nIMAGES PER COUNTRY:")
#print(country_counts)

#print("\nDATASET STATISTICS:")
#print("Number of countries:", len(country_counts))
#print("Most represented country:", country_counts.index[0])
#print("Images in most represented country:", country_counts.iloc[0])
#print("Average images per country:", round(country_counts.mean(), 1))
#print("Median images per country:", country_counts.median())

# Count countries by dataset size
#print("\nCOUNTRIES BY IMAGE COUNT:")
#print("500+ images:", (country_counts >= 500).sum())
#print("250–499 images:", ((country_counts >= 250) & (country_counts < 500)).sum())
#print("100–249 images:", ((country_counts >= 100) & (country_counts < 250)).sum())
#print("50–99 images:", ((country_counts >= 50) & (country_counts < 100)).sum())
#print("Under 50 images:", (country_counts < 50).sum())

# Track where each country label came from
matched["label_source"] = "unmatched"

# Images originally matched using coordinates
matched.loc[
    matched["ADMIN"].notna(),
    "label_source"
] = "coordinate"

# Images recovered using region labels
matched.loc[
    fallback_mask,
    "label_source"
] = "region"

# Images recovered using nearest-country matching
matched.loc[
    recovery_mask,
    "label_source"
] = "nearest"

# print("\nLABEL SOURCE BREAKDOWN:")
# print(matched["label_source"].value_counts())

# Select countries with at least 100 images
country_counts = (
    matched[matched["ADMIN"].notna()]
    .groupby("ADMIN")
    .size()
    .sort_values(ascending=False)
)

candidate_countries = country_counts[country_counts >= 100]

# print("\nV1 CANDIDATE COUNTRIES:")
# print(candidate_countries)

# print("\nTOTAL IMAGES IN CANDIDATE COUNTRIES:")
# print(candidate_countries.sum())

# Compare label sources across our candidate countries
candidate_quality = (
    matched[matched["ADMIN"].isin(candidate_countries.index)]
    .groupby(["ADMIN", "label_source"])
    .size()
    .unstack(fill_value=0)
)

# print("\nLABEL QUALITY BY CANDIDATE COUNTRY:")
# print(candidate_quality)

# Create our strict V1 dataset
v1_data = matched[
    (matched["ADMIN"].isin(candidate_countries.index))
    & (matched["label_source"] == "coordinate")
].copy()

# Calculate the number of images per country
v1_counts = (
    v1_data.groupby("ADMIN")
    .size()
    .sort_values(ascending=False)
)

print("\nSTRICT V1 DATASET:")
print("Total images:", len(v1_data))
print("Number of countries:", v1_data["ADMIN"].nunique())

print("\nIMAGES PER COUNTRY:")
print(v1_counts)

print("\nSMALLEST COUNTRY CLASS:")
print(v1_counts.idxmin(), "-", v1_counts.min(), "images")