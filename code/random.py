
import geopandas as gpd
import pandas as pd
from shapely import wkt
import contextily as ctx
import matplotlib.pyplot as plt

# Load CSV
site_df = pd.read_csv("/home/anna/Documents/researchproject/data/ECOdata/Sample_points/site_locations.csv")
site_df["geometry"] = site_df["geometry"].apply(wkt.loads)

# Create GeoDataFrame
site_gdf = gpd.GeoDataFrame(site_df, geometry="geometry", crs="EPSG:4326")

# Filter sites starting with 'TU' and exclude those containing '_new'
site_gdf = site_gdf[
    site_gdf["site"].str.startswith("TU") & 
    ~site_gdf["site"].str.contains("_new")
]

# Convert to Web Mercator projection for contextily
site_gdf = site_gdf.to_crs(epsg=3857)

# Plot
fig, ax = plt.subplots(figsize=(10, 10))
site_gdf.plot(ax=ax, color="darkorange", markersize=50, edgecolor="black", linewidth=0.5)

# Add labels
for x, y, label in zip(site_gdf.geometry.x, site_gdf.geometry.y, site_gdf["site"]):
    number_label = label.replace("TU", "").split("_")[0]
    ax.text(x + 90, y, number_label, fontsize=15, ha="left", va="bottom")

# Add basemap
#ctx.add_basemap(ax, source=ctx.providers.CartoDB.Positron)

# Add satellite imagery basemap from Esri
ctx.add_basemap(ax, source=ctx.providers.Esri.WorldImagery)
ax.set_title("Sites in Fazenda Turmalina in Brazil")
ax.set_axis_off()
plt.tight_layout()


from matplotlib_scalebar.scalebar import ScaleBar
import matplotlib.patheffects as patheffects


# After plotting your sites and adding basemap:

# Add scale bar (assuming projection in meters, EPSG:3857)
scalebar = ScaleBar(1, location='upper left',
                   box_alpha=0, frameon=False,
                   color='white', scale_loc='bottom', length_fraction=0.25)
ax.add_artist(scalebar)
# Add north arrow
ax.annotate('N', xy=(0.95, 0.95), xytext=(0.95, 0.85),
            arrowprops=dict(facecolor='black', width=6, headwidth=18),
            ha='center', va='center', fontsize=14, xycoords=ax.transAxes,
            path_effects=[patheffects.withStroke(linewidth=3, foreground="white")])

#plt.savefig("Fazenda_Turmalina_sites_map_with_scalebar_northarrow.png", dpi=300, bbox_inches='tight')


plt.show()



import geopandas as gpd
import pandas as pd
from shapely import wkt
import contextily as ctx
import matplotlib.pyplot as plt
from matplotlib_scalebar.scalebar import ScaleBar
import matplotlib.patheffects as patheffects

# Load CSV
site_df = pd.read_csv("/home/anna/Documents/researchproject/data/ECOdata/Sample_points/site_locations.csv")
site_df["geometry"] = site_df["geometry"].apply(wkt.loads)

# Create GeoDataFrame
site_gdf = gpd.GeoDataFrame(site_df, geometry="geometry", crs="EPSG:4326")

# Filter sites starting with 'TU' and exclude those containing '_new'
site_gdf = site_gdf[
    site_gdf["site"].str.startswith("TU") & 
    ~site_gdf["site"].str.contains("_new")
]

# Convert to Web Mercator projection for contextily
site_gdf = site_gdf.to_crs(epsg=3857)

# Plot
fig, ax = plt.subplots(figsize=(10, 10))
site_gdf.plot(ax=ax, color="darkorange", markersize=50, edgecolor="black", linewidth=0.5, marker="x")

# Add labels
for x, y, label in zip(site_gdf.geometry.x, site_gdf.geometry.y, site_gdf["site"]):
    number_label = label.replace("TU", "").split("_")[0]
    ax.text(x + 90, y, number_label, fontsize=15, ha="left", va="bottom",
            path_effects=[patheffects.withStroke(linewidth=3, foreground="white")])

# Add satellite imagery basemap from Esri
ctx.add_basemap(ax, source=ctx.providers.Esri.WorldImagery)

ax.set_title("Sites in Fazenda Turmalina in Brazil")
ax.set_axis_off()
plt.tight_layout()

# Custom white scale bar with black label and white outline
scalebar = ScaleBar(1, location='upper left',
                   box_alpha=0, frameon=False,
                   color='white', scale_loc='bottom', length_fraction=0.25)
ax.add_artist(scalebar)

# Add north arrow with white outline for better visibility
ax.annotate('N', xy=(0.90, 0.15), xytext=(0.90, 0.3),
            arrowprops=dict(facecolor='black', width=6, headwidth=18),
            ha='center', va='center', fontsize=14, xycoords=ax.transAxes,
            path_effects=[patheffects.withStroke(linewidth=3, foreground="white")])

plt.show()