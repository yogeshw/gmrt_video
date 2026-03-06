#!/usr/bin/env python3
"""
Map GMRT IP addresses to countries and render a world map
with those countries colored black.
Uses ip-api.com batch API (free, no registration required).
"""

import csv
import time
import json
import requests
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── 1. Load IP addresses ──────────────────────────────────────────────────────
with open("gmrtipaddresses.csv") as f:
    reader = csv.reader(f)
    next(reader)  # skip header
    ips = [row[0].strip() for row in reader if row and row[0].strip()]

print(f"Loaded {len(ips)} IP addresses.")

# ── 2. Geolocate via ip-api.com batch endpoint (100 IPs / request, free) ──────
BATCH_URL = "http://ip-api.com/batch"
BATCH_SIZE = 100
FIELDS = "query,countryCode,country"
CACHE_FILE = "gmrt_ip_country_cache.json"
country_map = {}   # ip -> {"countryCode": ..., "country": ...}

import os
if os.path.exists(CACHE_FILE):
    with open(CACHE_FILE) as f:
        country_map = json.load(f)
    print(f"Loaded {len(country_map)} cached IP lookups from {CACHE_FILE}")
else:
    for i in range(0, len(ips), BATCH_SIZE):
        batch = ips[i : i + BATCH_SIZE]
        payload = [{"query": ip, "fields": FIELDS} for ip in batch]
        try:
            resp = requests.post(BATCH_URL, json=payload, timeout=30)
            resp.raise_for_status()
            for record in resp.json():
                q = record.get("query", "")
                if record.get("countryCode") and record["countryCode"] != "":
                    country_map[q] = {
                        "countryCode": record["countryCode"],
                        "country": record.get("country", ""),
                    }
        except Exception as e:
            print(f"  Warning: batch {i//BATCH_SIZE + 1} failed: {e}")
        # ip-api.com allows 45 batch reqs/min on the free tier; stay safe
        if i + BATCH_SIZE < len(ips):
            time.sleep(1.5)
        if (i // BATCH_SIZE + 1) % 10 == 0:
            print(f"  Processed {i + BATCH_SIZE}/{len(ips)} IPs …")
    with open(CACHE_FILE, "w") as f:
        json.dump(country_map, f)
    print(f"Saved cache → {CACHE_FILE}")

print(f"Resolved {len(country_map)} IPs to countries.")

# ── 3. Count IPs per country ──────────────────────────────────────────────────
from collections import Counter
code_counts = Counter(v["countryCode"] for v in country_map.values())
countries_hit = set(code_counts.keys())
print(f"Unique countries: {len(countries_hit)}")
for code, cnt in sorted(code_counts.items(), key=lambda x: -x[1])[:20]:
    name = next((v["country"] for v in country_map.values() if v["countryCode"] == code), code)
    print(f"  {code:3s}  {name:<35s}  {cnt:5d}")

# ── 4. Draw world map ─────────────────────────────────────────────────────────
import io, zipfile
NE_URL = ("https://naciscdn.org/naturalearth/110m/cultural/"
          "ne_110m_admin_0_countries.zip")
print("Downloading Natural Earth countries shapefile …")
r = requests.get(NE_URL, timeout=60)
r.raise_for_status()
with zipfile.ZipFile(io.BytesIO(r.content)) as z:
    z.extractall("/tmp/ne_countries")
world = gpd.read_file("/tmp/ne_countries/ne_110m_admin_0_countries.shp")

# Match on ISO A3 → we need to map ISO-2 → ISO-3
import pycountry
def iso2_to_iso3(code2):
    try:
        return pycountry.countries.get(alpha_2=code2).alpha_3
    except Exception:
        return None

hit_iso3 = set()
for code2 in countries_hit:
    iso3 = iso2_to_iso3(code2)
    if iso3:
        hit_iso3.add(iso3)
    else:
        print(f"  Could not map ISO-2 '{code2}' to ISO-3")

world["gmrt_hit"] = world["ISO_A3"].isin(hit_iso3) | world["ADM0_A3"].isin(hit_iso3)

fig, ax = plt.subplots(figsize=(18, 9))
fig.patch.set_facecolor("white")

# All countries light grey background
world[~world["gmrt_hit"]].plot(ax=ax, color="#d0d0d0", edgecolor="#aaaaaa", linewidth=0.3)
# Hit countries black
world[world["gmrt_hit"]].plot(ax=ax, color="black", edgecolor="#555555", linewidth=0.3)

ax.set_axis_off()
ax.set_title(
    f"Countries of origin for {len(ips)} GMRT user IP addresses\n"
    f"({len(countries_hit)} countries, {len(country_map)} IPs resolved)",
    fontsize=14, pad=12,
)

black_patch = mpatches.Patch(color="black", label="Countries with GMRT users")
grey_patch  = mpatches.Patch(color="#d0d0d0", label="No GMRT users detected")
ax.legend(handles=[black_patch, grey_patch], loc="lower left", fontsize=10)

plt.tight_layout()
outfile = "gmrt_ip_worldmap.png"
plt.savefig(outfile, dpi=150, bbox_inches="tight")
print(f"Saved → {outfile}")
