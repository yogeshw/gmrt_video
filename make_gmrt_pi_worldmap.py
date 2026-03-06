#!/usr/bin/env python3
"""
Color countries of GMRT proposal PIs black on a world map.
Input: pi_countries (one country name per line)
"""

import io, zipfile, requests
import pycountry
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── 1. Read country names ─────────────────────────────────────────────────────
with open("pi_countries") as f:
    raw = [ln.strip() for ln in f if ln.strip()]

# Deduplicate (file has both "India" and "INDIA")
names = sorted({n.upper() for n in raw})

# ── 2. Resolve to ISO-3 codes ─────────────────────────────────────────────────
# Manual overrides for names pycountry can't fuzzy-match
OVERRIDES = {
    "TURKEY": "TUR",
    "PUERTO RICO": "PRI",
}

hit_iso3 = set()
for name in names:
    if name in OVERRIDES:
        hit_iso3.add(OVERRIDES[name])
        continue
    try:
        c = pycountry.countries.get(name=name) or pycountry.countries.search_fuzzy(name)[0]
        hit_iso3.add(c.alpha_3)
    except LookupError:
        print(f"  Warning: could not resolve '{name}'")

print(f"Resolved {len(hit_iso3)} ISO-3 codes from {len(names)} unique country names.")

# ── 3. Download Natural Earth 110m countries shapefile ────────────────────────
NE_URL = ("https://naciscdn.org/naturalearth/110m/cultural/"
          "ne_110m_admin_0_countries.zip")
import os
if not os.path.exists("/tmp/ne_countries/ne_110m_admin_0_countries.shp"):
    print("Downloading Natural Earth countries shapefile …")
    r = requests.get(NE_URL, timeout=60)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        z.extractall("/tmp/ne_countries")
world = gpd.read_file("/tmp/ne_countries/ne_110m_admin_0_countries.shp")

world["gmrt_hit"] = world["ISO_A3"].isin(hit_iso3) | world["ADM0_A3"].isin(hit_iso3)
print(f"Matched {world['gmrt_hit'].sum()} polygons in the shapefile.")

# ── 4. Draw world map ─────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(18, 9))
fig.patch.set_facecolor("white")

world[~world["gmrt_hit"]].plot(ax=ax, color="#d0d0d0", edgecolor="#aaaaaa", linewidth=0.3)
world[world["gmrt_hit"]].plot(ax=ax, color="black",   edgecolor="#555555", linewidth=0.3)

ax.set_axis_off()
ax.set_title(
    f"Countries of GMRT proposal PIs  ({len(hit_iso3)} countries)",
    fontsize=14, pad=12,
)

black_patch = mpatches.Patch(color="black",   label="Countries with GMRT proposal PIs")
grey_patch  = mpatches.Patch(color="#d0d0d0", label="No GMRT proposals")
ax.legend(handles=[black_patch, grey_patch], loc="lower left", fontsize=10)

plt.tight_layout()
outfile = "gmrt_pi_countries_worldmap.png"
plt.savefig(outfile, dpi=150, bbox_inches="tight")
print(f"Saved → {outfile}")
