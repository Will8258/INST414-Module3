"""
Housing Market Similarity Analysis
====================================
Compares target properties against RentCast API data using
Normalized Euclidean Distance to assess fair market pricing.

RentCast API docs: https://developers.rentcast.io/reference/introduction

Dependencies:
    pip install requests pandas numpy scipy tabulate
"""

import math
import time
import requests
import pandas as pd
import numpy as np
from scipy.spatial.distance import cdist
from tabulate import tabulate


# ─────────────────────────────────────────────────────────────────────────────
# 1. RENTCAST API CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

RENTCAST_API_KEY  = "078cdcc3083c440bba28fdbe0970d530"
RENTCAST_BASE_URL = "https://api.rentcast.io/v1"

HEADERS = {
    "Accept":    "application/json",
    "X-Api-Key": RENTCAST_API_KEY,
}

# Pause between API calls to respect rate limits (free plan: 50 req/month)
REQUEST_DELAY_SECONDS = 1.0


# ─────────────────────────────────────────────────────────────────────────────
# 2. DATA COLLECTION
# ─────────────────────────────────────────────────────────────────────────────

def fetch_sale_listings(
    zip_code: str,
    property_type: str = "Single Family",
    limit: int = 50,
    offset: int = 0,
    status: str = "Active",
) -> list[dict]:
    """
    Fetch active for-sale listings from the RentCast /listings/sale endpoint.

    Parameters
    ----------
    zip_code : str
        ZIP code to search within.
    property_type : str
        RentCast property type filter. Common values:
        'Single Family', 'Condo', 'Townhouse', 'Multi Family'.
    limit : int
        Max records per page (RentCast maximum: 500).
    offset : int
        Pagination offset.
    status : str
        Listing status filter: 'Active' | 'Inactive' | 'Pending'.

    Returns
    -------
    list[dict]
        Raw listing records from the API.
    """
    url = f"{RENTCAST_BASE_URL}/listings/sale"
    params = {
        "zipCode":      zip_code,
        "propertyType": property_type,
        "status":       status,
        "limit":        limit,
        "offset":       offset,
    }
    response = requests.get(url, headers=HEADERS, params=params)
    response.raise_for_status()
    return response.json()   # RentCast returns a list directly


def parse_listing(record: dict, zip_code: str) -> dict | None:
    """
    Extract and normalize relevant fields from a single RentCast listing record.

    RentCast sale listing response fields used:
        id, formattedAddress, zipCode, price, bedrooms, bathrooms,
        squareFootage, latitude, longitude, propertyType, listingType,
        daysOnMarket, listedDate, status

    Parameters
    ----------
    record : dict
        Raw listing record.
    zip_code : str
        ZIP code tag (used when record's zipCode is missing).

    Returns
    -------
    dict | None
        Cleaned record, or None if critical numeric fields are absent.
    """
    try:
        price = float(record.get("price") or 0)
        beds  = float(record.get("bedrooms") or 0)
        baths = float(record.get("bathrooms") or 0)
        sqft  = float(record.get("squareFootage") or 0)

        # Skip records missing price or size — they cannot be used in distance
        if price <= 0 or sqft <= 0:
            return None

        return {
            "id":              record.get("id", ""),
            "address":         record.get("formattedAddress", "N/A"),
            "zip_code":        record.get("zipCode") or zip_code,
            "price":           price,
            "bedrooms":        beds,
            "bathrooms":       baths,
            "sqft":            sqft,
            "latitude":        float(record.get("latitude") or 0),
            "longitude":       float(record.get("longitude") or 0),
            "property_type":   record.get("propertyType", ""),
            "listing_type":    record.get("listingType", ""),
            "days_on_market":  record.get("daysOnMarket"),
            "status":          record.get("status", ""),
        }
    except (TypeError, ValueError):
        return None


def collect_listings(
    zip_codes: list[str],
    property_type: str = "Single Family",
    pages_per_zip: int = 1,
    page_size: int = 50,
) -> pd.DataFrame:
    """
    Fetch and combine sale listings from all target ZIP codes.

    Parameters
    ----------
    zip_codes : list[str]
        ZIP codes to query.
    property_type : str
        Property type filter passed to the API.
    pages_per_zip : int
        How many pages to fetch per ZIP code (use >1 for larger data pulls).
    page_size : int
        Records per page (max 500 per RentCast docs).

    Returns
    -------
    pd.DataFrame
        Combined, deduplicated DataFrame of all usable listings.
    """
    all_records: list[dict] = []

    for z in zip_codes:
        print(f"  Fetching ZIP {z}...")
        for page in range(pages_per_zip):
            offset = page * page_size
            try:
                raw = fetch_sale_listings(
                    zip_code=z,
                    property_type=property_type,
                    limit=page_size,
                    offset=offset,
                )
                parsed = [parse_listing(r, z) for r in raw]
                clean  = [p for p in parsed if p is not None]
                all_records.extend(clean)
                print(f"    page {page + 1}: {len(raw)} raw → {len(clean)} usable")

                # Stop paginating if the API returned fewer records than requested
                if len(raw) < page_size:
                    break

                time.sleep(REQUEST_DELAY_SECONDS)

            except requests.HTTPError as e:
                print(f"    WARNING: HTTP {e.response.status_code} for ZIP {z} — skipping")
                break

    if not all_records:
        raise RuntimeError("No usable listing records were retrieved.")

    df = pd.DataFrame(all_records)

    # Deduplicate on property id
    df = df.drop_duplicates(subset="id").reset_index(drop=True)
    print(f"\nTotal unique usable listings: {len(df)}")
    return df


def fetch_avm_value(
    address: str,
    property_type: str,
    bedrooms: int,
    bathrooms: float,
    sqft: int,
    comp_count: int = 10,
) -> dict:
    """
    Call the RentCast /avm/value endpoint to retrieve an automated valuation
    and up to comp_count comparable sales for a subject property.

    RentCast AVM response fields:
        price, priceRangeLow, priceRangeHigh, subjectProperty, comparables

    Parameters
    ----------
    address : str
        Full street address of the subject property.
    property_type : str
        e.g. 'Single Family'
    bedrooms : int
    bathrooms : float
    sqft : int
    comp_count : int
        Number of comparable sales to return (max 25).

    Returns
    -------
    dict
        Full AVM response including estimated value and comparables.
    """
    url = f"{RENTCAST_BASE_URL}/avm/value"
    params = {
        "address":      address,
        "propertyType": property_type,
        "bedrooms":     bedrooms,
        "bathrooms":    bathrooms,
        "squareFootage": sqft,
        "compCount":    comp_count,
    }
    response = requests.get(url, headers=HEADERS, params=params)
    response.raise_for_status()
    return response.json()


# ─────────────────────────────────────────────────────────────────────────────
# 3. SIMILARITY METRIC: NORMALIZED EUCLIDEAN DISTANCE
# ─────────────────────────────────────────────────────────────────────────────

FEATURE_COLS = ["price", "bedrooms", "bathrooms", "sqft", "geo_distance_km"]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Compute the great-circle distance in kilometres between two coordinates.

    This gives a more accurate geographic proximity measure than ZIP-code
    ordinal ranks, and is used when lat/lon data is available.
    """
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi  = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def add_geo_distance(
    df: pd.DataFrame,
    query_lat: float,
    query_lon: float,
) -> pd.DataFrame:
    """
    Add a 'geo_distance_km' column: Haversine distance from the query property.

    Falls back to ZIP-code ordinal rank (multiplied by 2 km) when coordinates
    are zero or missing.

    Parameters
    ----------
    df : pd.DataFrame
        Listings DataFrame with 'latitude', 'longitude', 'zip_code' columns.
    query_lat, query_lon : float
        Coordinates of the query property.
    """
    df = df.copy()

    def _dist(row: pd.Series) -> float:
        if row["latitude"] != 0 and row["longitude"] != 0:
            return haversine_km(query_lat, query_lon, row["latitude"], row["longitude"])
        return 2.0   # default fallback when coords are unavailable

    df["geo_distance_km"] = df.apply(_dist, axis=1)
    return df


def z_score_normalize(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """
    Apply z-score normalization to the specified columns in-place (on a copy).

    Columns where all values are identical (std == 0) are set to 0 to avoid
    division-by-zero errors.
    """
    df = df.copy()
    for col in cols:
        std = df[col].std()
        df[col] = (df[col] - df[col].mean()) / std if std > 0 else 0.0
    return df


def find_top_k_similar(
    query: dict,
    df: pd.DataFrame,
    k: int = 10,
) -> pd.DataFrame:
    """
    Return the k listings most similar to the query using Normalized Euclidean
    Distance across FEATURE_COLS.

    Algorithm:
        1. Append a 'geo_distance_km' column (Haversine; 0 for the query itself).
        2. Combine the query vector with the pool into one DataFrame.
        3. Z-score normalize all feature columns together (shared scale).
        4. Compute Euclidean distances from the query vector to all pool vectors.
        5. Return the k rows with the smallest distances.

    Parameters
    ----------
    query : dict
        Must contain: price, bedrooms, bathrooms, sqft, latitude, longitude.
    df : pd.DataFrame
        Candidate listing pool (raw, unnormalized).
    k : int
        Number of neighbours to return.

    Returns
    -------
    pd.DataFrame
        Top-k rows, sorted ascending by 'distance_score' (rank starts at 1).
    """
    # 1. Geographic distance column for pool
    df_work = add_geo_distance(df, query["latitude"], query["longitude"])

    # 2. Build single-row query DataFrame
    query_row = pd.DataFrame([{
        "price":           query["price"],
        "bedrooms":        float(query["bedrooms"]),
        "bathrooms":       float(query["bathrooms"]),
        "sqft":            float(query["sqft"]),
        "geo_distance_km": 0.0,   # query is at distance 0 from itself
    }])

    # 3. Combine and normalize
    combined = pd.concat(
        [query_row, df_work[FEATURE_COLS]],
        ignore_index=True,
    )
    combined_norm = z_score_normalize(combined, FEATURE_COLS)

    query_vec = combined_norm.iloc[[0]][FEATURE_COLS].values    # shape (1, n)
    pool_vecs = combined_norm.iloc[1:][FEATURE_COLS].values     # shape (N, n)

    # 4. Euclidean distance
    distances = cdist(query_vec, pool_vecs, metric="euclidean").flatten()

    # 5. Attach, sort, return top-k
    result = df_work.copy().reset_index(drop=True)
    result["distance_score"] = np.round(distances, 4)
    result = (
        result.sort_values("distance_score")
        .head(k)
        .reset_index(drop=True)
    )
    result.index = result.index + 1   # 1-based rank
    return result


# ─────────────────────────────────────────────────────────────────────────────
# 4. FAIRNESS ASSESSMENT
# ─────────────────────────────────────────────────────────────────────────────

def assess_price_fairness(
    query: dict,
    neighbours: pd.DataFrame,
    tolerance: float = 0.05,
) -> dict:
    """
    Compare the query property's list price against the mean of its neighbours
    and render a market-fairness verdict.

    Parameters
    ----------
    query : dict
        Must contain 'price'.
    neighbours : pd.DataFrame
        Top-k comps from find_top_k_similar().
    tolerance : float
        Acceptable ± deviation from neighbour average before flagging
        Above/Below Market (default 5 %).

    Returns
    -------
    dict
        Keys: list_price, avg_neighbour, price_per_sqft, delta_pct, verdict.
    """
    avg_neighbour  = neighbours["price"].mean()
    list_price     = query["price"]
    price_per_sqft = list_price / query["sqft"] if query["sqft"] > 0 else 0
    delta          = (list_price - avg_neighbour) / avg_neighbour

    if abs(delta) <= tolerance:
        verdict = "Fair"
    elif delta > tolerance:
        verdict = "Above Market"
    else:
        verdict = "Below Market"

    return {
        "list_price":      list_price,
        "avg_neighbour":   round(avg_neighbour, 2),
        "price_per_sqft":  round(price_per_sqft, 2),
        "delta_pct":       round(delta * 100, 2),
        "verdict":         verdict,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 5. REPORTING
# ─────────────────────────────────────────────────────────────────────────────

def print_report(
    label: str,
    query: dict,
    neighbours: pd.DataFrame,
    fairness: dict,
    avm: dict | None = None,
) -> None:
    """
    Print a formatted console report for one query property.

    Optionally includes the RentCast AVM estimated value alongside the
    neighbour-average if the avm dict is provided.
    """
    divider = "=" * 76

    print(f"\n{divider}")
    print(f"  {label}")
    print(divider)
    print(
        f"  ZIP: {query['zip_code']}  |  "
        f"Type: {query.get('property_type', 'Single Family')}  |  "
        f"Beds: {query['bedrooms']}  |  "
        f"Baths: {query['bathrooms']}  |  "
        f"Sqft: {query['sqft']:,}  |  "
        f"List Price: ${query['price']:,.0f}"
    )
    if avm:
        print(
            f"  RentCast AVM Estimate: ${avm.get('price', 0):,.0f}  "
            f"(range ${avm.get('priceRangeLow', 0):,.0f} – "
            f"${avm.get('priceRangeHigh', 0):,.0f})"
        )
    print(divider)

    display = neighbours[
        ["address", "zip_code", "bedrooms", "bathrooms", "sqft", "price",
         "geo_distance_km", "distance_score"]
    ].copy()
    display.columns = [
        "Address", "ZIP", "Beds", "Baths", "Sq Ft",
        "List Price", "Dist (km)", "Score"
    ]
    display["List Price"] = display["List Price"].apply(lambda x: f"${x:,.0f}")
    display["Sq Ft"]      = display["Sq Ft"].apply(lambda x: f"{x:,.0f}")
    display["Dist (km)"]  = display["Dist (km)"].apply(lambda x: f"{x:.1f}")

    print(tabulate(display, headers="keys", tablefmt="rounded_outline",
                   numalign="right"))

    print(f"\n  Neighbour avg : ${fairness['avg_neighbour']:,.0f}")
    print(f"  Price / sqft  : ${fairness['price_per_sqft']:.2f}")
    print(f"  Δ vs market   : {fairness['delta_pct']:+.1f}%")
    print(f"  Verdict       : {fairness['verdict']}")
    print(divider)


# ─────────────────────────────────────────────────────────────────────────────
# 6. MAIN
# ─────────────────────────────────────────────────────────────────────────────

# ZIP codes to gather comps from (Prince George's County, MD)
TARGET_ZIPS = ["20601", "20602", "20603", "20772", "20773", "20774"]

# Query properties — fill in a real street address to enable AVM lookups
QUERY_PROPERTIES = [
    {
        "label":         "Query Property A — Mid-range (ZIP 20601)",
        "address":       "123 Example St, Waldorf, MD 20601",  # replace with real address
        "zip_code":      "20601",
        "property_type": "Single Family",
        "bedrooms":      3,
        "bathrooms":     2.0,
        "sqft":          1850,
        "price":         420_000,
        "latitude":      38.6318,   # approximate centroid for ZIP 20601
        "longitude":     -76.9097,
    },
    {
        "label":         "Query Property B — Upper-mid (ZIP 20772)",
        "address":       "456 Sample Rd, Upper Marlboro, MD 20772",  # replace with real address
        "zip_code":      "20772",
        "property_type": "Single Family",
        "bedrooms":      4,
        "bathrooms":     3.0,
        "sqft":          2400,
        "price":         615_000,
        "latitude":      38.8265,   # approximate centroid for ZIP 20772
        "longitude":     -76.7494,
    },
]


def main() -> None:
    # ── Step 1: Pull listings from RentCast ───────────────────────────────────
    print("Fetching sale listings from RentCast API...")
    df_all = collect_listings(TARGET_ZIPS, property_type="Single Family")

    # ── Step 2: Analyse each query property ───────────────────────────────────
    for query in QUERY_PROPERTIES:
        label = query["label"]

        # Nearest-neighbour similarity ranking
        neighbours = find_top_k_similar(query=query, df=df_all, k=10)
        fairness   = assess_price_fairness(query=query, neighbours=neighbours)

        # Optional: RentCast AVM estimate for the subject property
        # Costs 1 API call per property — comment out if on the free plan
        avm_result = None
        try:
            print(f"\nFetching AVM estimate for: {query['address']}")
            avm_result = fetch_avm_value(
                address      = query["address"],
                property_type= query["property_type"],
                bedrooms     = query["bedrooms"],
                bathrooms    = query["bathrooms"],
                sqft         = query["sqft"],
                comp_count   = 10,
            )
            time.sleep(REQUEST_DELAY_SECONDS)
        except requests.HTTPError as e:
            print(f"  AVM lookup failed ({e.response.status_code}) — skipping")

        print_report(label, query, neighbours, fairness, avm=avm_result)


if __name__ == "__main__":
    main()