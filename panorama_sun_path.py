# Description: Plot sun path(s) for specific location and mountain panorama
#              (hill-shading DEM as triangle mesh)

import time
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import style
from matplotlib.colors import TwoSlopeNorm
from matplotlib.colors import LinearSegmentedColormap
import rioxarray as rxr
from pyproj import CRS, Transformer
from scipy import interpolate
import trimesh

import auxiliary as aux

style.use("classic")

###############################################################################
# Settings
###############################################################################

# Observer location (latitude, longitude, optional: orthometric height)
observer = {
    # "latitude": 46.748481, "longitude": 7.628870, "name": "Thun",
    "latitude": 46.625401, "longitude": 8.031735, "name": "Grindelwald",
    # "latitude": 46.568342, "longitude": 7.908662, "name": "Lauterbrunnen",
    # "latitude": 46.019643, "longitude": 7.746936, "name": "Zermatt",
    # "latitude": 46.810041, "longitude": 8.709832, "name": "Seewlialp",
    # "latitude": -41.305540, "longitude": 174.790615, "name": "Wellington",
    # "latitude": -44.670682, "longitude": 167.919982, "name": "Milford Sound",
    # "latitude": -44.675678, "longitude": 169.137177, "name": "Wanaka",
    # "latitude": -49.281103, "longitude": -72.959666, "name": "Fitz Roy",
    # "latitude": 35.364362, "longitude": 74.585619, "name": "Nanga Parbat",
    # "latitude": 63.020172, "longitude": -151.449021, "name": "Denali",
    # "elevation_ortho": 1050.0, # orthometric height [m]
    "elevation_ortho": None
    }

# Days for sun path computation
days = [
    "2026-06-21",
    "2026-09-21",
    "2026-12-21",
]

# DEM and OpenTopography API settings
api_key = (Path.home() / ".open_topography").read_text().strip()
# create a file '.open_topography' in your home directory containing only the
# OpenTopography API key or define the key here with api_key = "..."

# create login at 'https://opentopography.org' and get API key
dem_type = "COP30" # or "COP30", "COP90" -> adjust radius_cons accordingly!

# Illumination source for hill-shading
light_azim = np.deg2rad(90.0) # from E (90.0), W (270.0)
light_elev = np.deg2rad(45.0) # 45.0, 20.0

# Miscellaneous
obs_above_grid = 10.0 # Observer height above grid [m]
# radius_cons = 30.0 # Radius for considered terrain[km]
radius_cons = 50.0 # [km]
# radius_cons = 100.0 # [km]

###############################################################################
# Download DEM and load required tile
###############################################################################

# Earth arithmetic mean radius
crs = CRS.from_epsg(4326) # WGS84
a = crs.ellipsoid.semi_major_metre  # type: ignore # equatorial radius
b = crs.ellipsoid.semi_minor_metre  # type: ignore # polar radius
radius_earth = ((2 * a + b) / 3) / 1000.0 # [km]

# Compute required DEM extent
lat_add = (360.0 / (2.0 * np.pi * radius_earth) * radius_cons) * 1.02 # [deg]
lon_add = (360.0 / (2.0 * np.pi * radius_earth
                    * float(np.cos(np.deg2rad(observer["latitude"]))))
                    * radius_cons) * 1.02 # [deg]

# Download DEM tile from OpenTopography API
extent = {
    "south": observer["latitude"] - lat_add,
    "north": observer["latitude"] + lat_add,
    "west": observer["longitude"] - lon_add,
    "east": observer["longitude"] + lon_add
}
file_dem = aux.download_dem(dem_type, extent, api_key)

# Load DEM
da = rxr.open_rasterio(file_dem, masked=True).squeeze() # type: ignore
elevation = da.values.astype(np.float64) # type: ignore
# orthometric height (EGM96 geoid)
lon = da["x"].values.astype(np.float64)
lat = da["y"].values.astype(np.float64)
crs = da.rio.crs
print(f"DEM size: {elevation.shape}")

###############################################################################
# Compute mountain panorama from DEM
###############################################################################

t_beg_tot = time.perf_counter()

# Check provided elevation respectively infer observer elevation from DEM
f_ip = interpolate.RegularGridInterpolator((lat, lon), elevation,
                                            method="linear",
                                            bounds_error=True)
elevation_ip = float(f_ip((observer["latitude"], observer["longitude"])))
print("Orthometric height at observer location:")
print(f"- Terrain surface: {elevation_ip:.1f} m (interpolated from DEM)")
if observer["elevation_ortho"] is not None:
    print(f"- Observer: {observer['elevation_ortho']:.1f} m (provided)")
    if (observer["elevation_ortho"] <  (elevation_ip + 2.0)):
        raise ValueError("Provided observer elevation is too low")
else:
    observer["elevation_ortho"] = elevation_ip + obs_above_grid
    print(f"- Observer: {observer["elevation_ortho"]:.1f} m"
          f" (inferred with offset)")

# Convert orthometric to ellipsoidal height
lon_2d, lat_2d = np.meshgrid(lon, lat)
undulation = aux.geoid_undulation(lat_2d.ravel(), lon_2d.ravel())
elevation += undulation.reshape(elevation.shape)
undulation_obs = float(aux.geoid_undulation(
    np.array([observer["latitude"]]),
    np.array([observer["longitude"]])
    )[0])
observer["elevation_ellips"] = observer["elevation_ortho"] + undulation_obs

# Transform from geodetic to local ENU coordinates
t_beg = time.perf_counter()
pipeline = f"""
    +proj=pipeline
    +step +proj=cart +ellps=WGS84
    +step +proj=topocentric +ellps=WGS84 +lat_0={observer["latitude"]} \
        +lon_0={observer["longitude"]} +h_0={observer["elevation_ellips"]}
"""
transformer = Transformer.from_pipeline(pipeline)
x_enu, y_enu, z_enu = transformer.transform(lon_2d, lat_2d, elevation)
t_end = time.perf_counter()
print(f"Coordinate transformation (geodetic -> ENU): {(t_end - t_beg):.2f} s")

norm = TwoSlopeNorm(vmin=-1000.0, vcenter=0.0, vmax=3400.0)

# # Check: Plot z-coordinate of raster DEM in ENU coordinates
# plt.figure()
# plt.pcolormesh(x_enu, y_enu, z_enu, shading="auto",
#                cmap=plt.get_cmap("RdBu_r"), norm=norm)
# plt.colorbar()
# plt.scatter(0.0, 0.0, s=80, color="black", marker="*")
# plt.axis((x_enu.min(), x_enu.max(), y_enu.min(), y_enu.max()))
# plt.show()

# Compute triangle mesh within radius of DEM raster
distance = np.sqrt(x_enu**2 + y_enu**2)
mask_raster = (distance <= radius_cons * 1000.0)
vertices, faces = aux.triangle_vertices_faces(x_enu, y_enu, z_enu, mask_raster)
print(f"Number of triangles: {faces.shape[0]}")

# # Check: Plot selection within radius
# plt.figure()
# plt.pcolormesh(mask_raster)
# plt.show()

# Mask for back-face culling (mask contains visible triangles)
mask_bfc = aux.back_face_culling(vertices, faces)
ratio = mask_bfc.sum() / mask_bfc.size
print(f"Ratio of remaining triangles (back-face culling): {ratio:.1%}")

# # Check: Plot triangle mesh and bin extents
# vertices_radius = np.sqrt(vertices[:, 0]**2 + vertices[:, 1]**2
#                           + vertices[:, 2]**2)
# vertices_azim = np.arctan2(vertices[:, 0], vertices[:, 1])
# vertices_azim[vertices_azim < 0.0] += 2.0 * np.pi # [0.0, < 2.0 * np.pi]
# vertices_elev = np.arcsin(vertices[:, 2] / vertices_radius)
# plt.figure(figsize=(20, 6))
# ax = plt.axes()
# diff_azim = (vertices_azim[faces].max(axis=1)
#              - vertices_azim[faces].min(axis=1))
# mask_bound = (diff_azim < np.pi) # mask triangles crossing the 0/360 boundary
# triangles = tri.Triangulation(np.rad2deg(vertices_azim),
#                               np.rad2deg(vertices_elev),
#                               faces[mask_bound & mask_bfc, :])
# plt.triplot(triangles, lw=0.5, color="black")
# plt.axis((0.0, 360.0, 0.0, np.rad2deg(vertices_elev.max()) * 1.5))
# plt.xlabel("Azimuth angle [deg]")
# plt.ylabel("Elevation angle [deg]")
# plt.show()

# -----------------------------------------------------------------------------
# Find intersected triangles from observer rays
# -----------------------------------------------------------------------------

mesh = trimesh.Trimesh(
    vertices=vertices,
    # faces=faces,
    faces=faces[mask_bfc, :],
    process=False
)

# Determine azimuth range (based on hemisphere)
if observer["latitude"] > 0.0:
    azim_range = [0.0, 360.0]
else:
    azim_range = [-180.0, +180.0]

# Compute ray directions
img_res = 0.1 # [deg]
img_azim = np.linspace(
    np.deg2rad(azim_range[0]), np.deg2rad(azim_range[1]),
    int(360 / img_res) + 1)[:-1] + np.deg2rad(img_res / 2.0)
img_elev = np.linspace(np.deg2rad(-10.0), np.pi / 2.0,
                       int(100 / img_res) + 1)[:-1] \
    + np.deg2rad(img_res / 2.0)
img_azim_2d, img_elev_2d = np.meshgrid(img_azim, img_elev)
x = np.cos(img_elev_2d) * np.sin(img_azim_2d)
y = np.cos(img_elev_2d) * np.cos(img_azim_2d)
z = np.sin(img_elev_2d)
ray_directions = np.stack((x.ravel(), y.ravel(), z.ravel()), axis=-1)
del x, y, z
ray_origins = np.zeros_like(ray_directions)

# Query ray-triangle intersections (and build BVH if not already built)
t_beg = time.perf_counter()
idx_tri = mesh.ray.intersects_first(
    ray_origins=ray_origins,
    ray_directions=ray_directions
)
t_end = time.perf_counter()
print(f"Ray queries (and BVH building): {(t_end - t_beg):.2f} s")

# # Check: Plot index of intersected triangles
# temp = idx_tri.reshape(img_azim_2d.shape).astype(np.float32)
# temp[temp == -1] = np.nan
# plt.figure(figsize=(20, 6))
# plt.pcolormesh(np.rad2deg(img_azim_2d), np.rad2deg(img_elev_2d), temp,
#                shading="auto")
# azim_max = np.isfinite(temp).sum(axis=0).max() * img_res
# plt.axis((0.0, 360.0, 0.0, azim_max * 1.5))
# plt.xlabel("Azimuth angle [deg]")
# plt.ylabel("Elevation angle [deg]")
# plt.show()

# Get horizon line
t_beg = time.perf_counter()
mask_hit = (idx_tri != -1)
mask_hit_2d = mask_hit.reshape(img_azim_2d.shape)
rev_idx = np.argmax(mask_hit_2d[::-1, :], axis=0)
last_idx = mask_hit_2d.shape[0] - 1 - rev_idx # type: ignore
horizon_line = img_azim[last_idx]
t_end = time.perf_counter()
print(f"Horizon line computation: {(t_end - t_beg):.2f} s")

# Compute adjacent faces for each vertex
num_vertices = vertices.shape[0]
faces_of_vertices = aux.vertex_adjacent_faces(faces, num_vertices, max_adj=6)

# Compute terrain normals at vertices
t_beg = time.perf_counter()
idx_tri_hit = np.unique(idx_tri[mask_hit]) # for faces[mask_bfc, :]
vertices_idx = faces[mask_bfc, :][idx_tri_hit, :]
vertices_idx = np.unique(vertices_idx)
idx_tri_adj = faces_of_vertices[vertices_idx, :] # for faces[:, :]
idx_tri_adj = np.unique(idx_tri_adj[idx_tri_adj != -1]) # sorted
tri_normals = aux.compute_triangle_normals(vertices, faces[idx_tri_adj, :])
vertices_normals = np.empty((vertices_idx.size, 3))
mapping = np.full(faces.shape[0], -1)
mapping[idx_tri_adj] = np.arange(idx_tri_adj.size)
for i, idx in enumerate(vertices_idx):
    idx_tri_sel = faces_of_vertices[idx, :]
    idx_tri_sel = idx_tri_sel[idx_tri_sel != -1] # would apply to faces
    vertices_normals[i, :] = tri_normals[mapping[idx_tri_sel], :].mean(axis=0)
norms = np.linalg.norm(vertices_normals, axis=1, keepdims=True)
vertices_normals /= norms # unit vectors
t_end = time.perf_counter()
print(f"Computation of terrain normals at vertices: {(t_end - t_beg):.2f} s")

# # Check: Plot visible triangles and adjacent vertices
# plt.figure()
# triangles = tri.Triangulation(vertices[:, 0], vertices[:, 1],
#                               faces[idx_tri_adj, :])
# plt.triplot(triangles, lw=0.5, color="black")
# triangles = tri.Triangulation(vertices[:, 0], vertices[:, 1],
#                               faces[mask_bfc, :][idx_tri_hit, :])
# plt.triplot(triangles, lw=1.5, color="black")
# plt.scatter(vertices[vertices_idx, 0], vertices[vertices_idx, 1],
#             s=25, c=np.rad2deg(np.arccos(vertices_normals[:, 2])),
#             cmap=plt.get_cmap("YlGnBu"),
#             vmin=0.0, vmax=75.0, zorder=3)
# cbar = plt.colorbar()
# cbar.set_label("Slope angle of vertices [deg]", rotation=90, labelpad=16)
# plt.scatter(0.0, 0.0, s=80, color="red", marker="*", zorder=4)
# plt.show()

# -----------------------------------------------------------------------------
# Use constant triangle normals
# -----------------------------------------------------------------------------
# idx_tri_hit_uniq = np.unique(idx_tri[mask_hit])
# mapping = np.full(faces[mask_bfc, :].shape[0], -1)
# mapping[idx_tri_hit_uniq] = np.arange(idx_tri_hit_uniq.size)
# faces_sel_new = faces[mask_bfc, :][idx_tri_hit_uniq, :]
# tri_normals = aux.compute_triangle_normals(
#     vertices, faces_sel_new) # unit vectors
# tri_normals = tri_normals[mapping[idx_tri[mask_hit]], :]
# -----------------------------------------------------------------------------
# Interpolate triangle normal at ray-triangle intersection point
# -----------------------------------------------------------------------------
tri_normals = aux.interpolate_triangle_normals(
    faces, mask_bfc, idx_tri, vertices, vertices_idx,
    img_elev_2d, img_azim_2d, vertices_normals) # unit vectors
# -----------------------------------------------------------------------------

# Compute illumination (hill-shading)
light_source = np.array([
    np.cos(light_elev) * np.sin(light_azim),
    np.cos(light_elev) * np.cos(light_azim),
    np.sin(light_elev)
])
intensity = np.dot(tri_normals, light_source)
intensity = np.clip(intensity, 0.0, 1.0)
ambient = 0.25
intensity = ambient + (1.0 - ambient) * np.clip(intensity, 0.0, 1.0)

t_end_tot = time.perf_counter()
print(f"Total processing time: {(t_end_tot - t_beg_tot):.2f} s")

###############################################################################
# Plot panorama with hill-shading
###############################################################################

fig = plt.figure(figsize=(20, 6))
ax = plt.axes()
# -----------------------------------------------------------------------------
gradient = np.linspace(0, 1, 256).reshape(-1, 1)
cmap = LinearSegmentedColormap.from_list(
    "sky",
    ["white", "skyblue"]
)
ax.imshow(gradient, aspect="auto", cmap=cmap, origin="lower",
          extent=(0, 1, 0, 1), transform=ax.transAxes, zorder=0)
# -----------------------------------------------------------------------------
data_plot = np.full(img_azim_2d.size, np.nan, dtype=np.float32)
data_plot[mask_hit] = intensity
data_plot = data_plot.reshape(img_azim_2d.shape)
aux.interpolate_holes(data_plot) # temporal fix (issue likely caused by not
# using robust ray traversal in Embree)
plt.pcolormesh(np.rad2deg(img_azim_2d), np.rad2deg(img_elev_2d), data_plot,
               shading="auto", cmap=plt.get_cmap("gray"), vmin=-0.25,
               vmax=1.25, zorder=2)
# -----------------------------------------------------------------------------
plt.plot(np.rad2deg(img_azim), np.rad2deg(horizon_line) - 10.0, lw=2.5,
         color="black")
# -----------------------------------------------------------------------------
sun_paths = aux.solar_paths_for_days(observer, days=days, freq="5min")
for label, df in sun_paths.items():
    ax.plot(df["azimuth"], df["elevation"], lw=2, zorder=1,
            label=datetime.strptime(label, "%Y-%m-%d").strftime("%-d %B"))
plt.legend(loc="upper right", fontsize=12, frameon=False)
# -----------------------------------------------------------------------------
lon_obs = observer["longitude"]
lon_format = f"{abs(lon_obs):.04f}° {"E" if lon_obs >= 0 else "W"}"
lat_obs = observer["latitude"]
lat_format = f"{abs(lat_obs):.04f}° {"N" if lat_obs >= 0 else "S"}"
txt = f"{lon_format}   {lat_format}   {observer["elevation_ortho"]:.1f} m"
plt.title("  " + txt, fontsize=12, loc="left")
plt.title(f"DEM: {dem_type}", fontsize=12, loc="right")
# -----------------------------------------------------------------------------
plt.xticks(range(-180, 390, 30))
max_elev_sp = np.array([sun_paths[i]["elevation"].values.max()
                        for i in days]).max()
plt.ylim([-9.0, max_elev_sp * 1.05])
plt.xlim(azim_range)
plt.xlabel("Azimuth angle (clockwise from North) [°]", fontsize=12)
plt.ylabel("Elevation angle [°]", labelpad=9, fontsize=12)
# plt.show()
Path("plots").mkdir(parents=True, exist_ok=True)
file_plot = f"plots/{observer['name'].replace(" ", "_")}_{dem_type}.png"
plt.savefig(file_plot, dpi=300, bbox_inches="tight")
plt.close()

