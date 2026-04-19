# Description: Auxiliary functions

import time
import functools
import os
import tarfile
from pathlib import Path

import numpy as np
import numba as nb
import pandas as pd
from skyfield.api import wgs84, Loader
import requests
import rioxarray
from scipy import interpolate
from scipy import ndimage
import requests
from tqdm import tqdm

###############################################################################
# Miscellaneous
###############################################################################

def measure_time(func):
    """
    Decorator to measure the execution time of a method.
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        time_start = time.perf_counter()
        result = func(*args, **kwargs)
        time_end = time.perf_counter()
        print(f"{func.__name__}: {time_end - time_start:.2f} s")
        return result
    return wrapper


def fmt_lat(lat):
    return f"{'N' if lat >= 0 else 'S'}{abs(lat):.4f}"


def fmt_lon(lon):
    return f"{'E' if lon >= 0 else 'W'}{abs(lon):.4f}"


def download_dem(dem_type, extent, api_key):
    """
    Download digital elevation model (DEM) data via the OpenTopography API.

    Parameters
    ----------
    dem_type : str
        DEM type to download. Supported values are "COP30" and "COP90".
    extent : dict
        DEM extent with keys "south", "north", "west", and "east" [deg].
    api_key : str
        API key for OpenTopography.

    Returns
    -------
    file_dem : str
        Path to the output DEM file (GeoTIFF format).
    """

    # Parameters for opentopography API
    params = {
        "demtype": dem_type,
        "south": extent["south"],
        "north": extent["north"],
        "west": extent["west"],
        "east": extent["east"],
        "outputFormat": "GTiff",
        "API_Key": api_key,
    }

    # Create DEM file name
    file_dem = "data/dem/" + (
        f"{dem_type}_"
        f"{fmt_lat(extent['south'])}-{fmt_lat(extent['north'])}_"
        f"{fmt_lon(extent['west'])}-{fmt_lon(extent['east'])}.tif"
    )

    # Download as stream with progress bar
    if os.path.isfile(file_dem):
        return file_dem
    url = "https://portal.opentopography.org/API/globaldem"
    Path(os.path.dirname(file_dem)).mkdir(parents=True, exist_ok=True)
    with requests.get(url, params=params, stream=True) as r:
        r.raise_for_status()
        total_size = int(r.headers.get("content-length", 0))
        chunk_size = 8192
        with open(file_dem, "wb") as f, tqdm(
            total=total_size,
            unit="B",
            unit_scale=True,
            desc="Downloading DEM",
        ) as progress_bar:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    progress_bar.update(len(chunk))

    return file_dem


@measure_time
def geoid_undulation(lat_ip, lon_ip):
    """
    Calculate the geoid undulation (EGM96 geoid model) for one-dimensional
    arrays of latitude and longitude values.

    Parameters
    ----------
    lat_ip : float array (num_coords,)
        Latitude for which to compute geoid undulation [deg].
    lon_ip : float array (num_coords,)
        Longitude for which to compute geoid undulation [deg].

    Returns
    -------
    undulation : float array
        Geoid undulation value for the input coordinates [m].
    """

    # Download and unpack EGM96 geoid model
    file_geoid = "data/geoids/egm96-5.pgm"
    if not os.path.isfile(file_geoid):
        print("Download EGM96 geoid model:")
        Path("data").mkdir(parents=True, exist_ok=True)
        url_geoid = "https://sourceforge.net/projects/geographiclib/" \
            + "files/geoids-distrib/egm96-5.tar.bz2"
        file_tar = "data/" + os.path.basename(url_geoid)
        response = requests.get(url_geoid)
        with open(file_tar, "wb") as file:
            file.write(response.content)
        with tarfile.open(file_tar, "r") as tar:
            tar.extractall(path="data")
        os.remove(file_tar)

    # Load geoid model and compute undulation for input coordinates
    ds = rioxarray.open_rasterio(file_geoid)[0]
    lon = ds["x"].values
    lat = ds["y"].values
    scale = float(ds.attrs["Scale"])
    offset = float(ds.attrs["Offset"])
    data = ds.values.squeeze() * scale + offset # type: ignore
    ds.close()
    lon_cyc = np.append(lon, 360.0) # make data cyclic along longitude
    data_cyc = np.hstack((data, data[:, 0:1]))
    lon_ip_dr = lon_ip.copy()
    lon_ip_dr[lon_ip_dr < 0.0] += 360.0
    f_ip = interpolate.RegularGridInterpolator((lat, lon_cyc), data_cyc,
                                            method="linear",
                                            bounds_error=True)
    pts_ip = np.vstack((lat_ip, lon_ip_dr)).transpose()
    undulation = f_ip(pts_ip)

    return undulation


def solar_paths_for_days(observer, days, freq="5min"):
    """
    Compute solar path for different days for a given observer location using
    the Skyfield library.

    Parameters
    ----------
    observer : dict
        Observer location with keys 'latitude', 'longitude', and
        'elevation_ellips'. The coordinates refer to a WGS84 ellipsoid.
    days : list of str
        List of days (format: "YYYY-MM-DD").
    freq : str, optional
        Temporal frequency at which solar path is computed.

    Returns
    -------
    out : dict
        Sun paths for each day (accessible via "YYYY-MM-DD" key). The azimuth
        range is [0.0, 360.0] for a location on the northern hemisphere and
        [-180.0, +180.0] for a location on the southern hemisphere.
    """

    load = Loader("data")
    ts = load.timescale()
    eph = load("de421.bsp")
    earth = eph["earth"]
    sun = eph["sun"]

    observer_sf = earth + wgs84.latlon(
        latitude_degrees=observer["latitude"],
        longitude_degrees=observer["longitude"],
        elevation_m=observer["elevation_ellips"],
    )

    out = {}
    for day in days:

        t0 = pd.Timestamp(day)
        t1 = t0 + pd.Timedelta(days=1)

        # Compute local time shift with respect to UTC
        frac_hour = 24.0 / 360.0 * observer["longitude"]
        sign = "+" if frac_hour >= 0 else "-"
        hours = int(abs(frac_hour))
        minutes = int(np.round((abs(frac_hour) - hours) * 60.0))
        tz = f"{sign}{hours:02d}:{minutes:02d}"

        # Compute sun path for different time steps
        times = pd.date_range(t0, t1, inclusive="left", freq=freq, tz=tz)
        t_sf = ts.from_datetimes(times.to_pydatetime())
        apparent = observer_sf.at(t_sf).observe(sun).apparent()
        elev, azim, _ = apparent.altaz()
        elev = elev.degrees
        azim = azim.degrees
        if observer["latitude"] < 0.0:
            azim[azim > 180.0] -= 360.0 # range [-180.0, +180.0]
        mask = elev > 0.0
        out[str(t0.date())] = pd.DataFrame(
            {"azimuth": azim[mask], "elevation": elev[mask]},
            index=times[mask],
        )

    return out


def interpolate_holes(data):
    """
    Fixes holes in the terrain by interpolating grey-shading from valid
    neighbour values.

    Parameters
    ----------
    data : float array (num_elev, num_azim)
        Data with grey-shading for terrain. Sky pixels (and potential holes
        in the terrain) are NaN.
    """
    label, num_features = ndimage.label(np.isnan(data)) # type: ignore
    if num_features > 1:
        print(f"Warning: Hole(s) in terrain detected -> interpolate")
        _, counts = np.unique(label, return_counts=True)
        # 0: background (terrain), 1 and higher: NaN-regions
        label_fill = (np.argsort(counts[1:]) + 1)[:-1]
        for label_sel in label_fill:
            indices = np.where(label == label_sel)
            print("Pixel size of hole:", indices[0].size)
            for idx_0, idx_1 in zip(*indices):
                values_ip = data[slice(idx_0 - 1, idx_0 + 2),
                                 slice(idx_1 - 1, idx_1 + 2)]
                if np.isfinite(values_ip).sum() < 5:
                    raise ValueError("Hole is too large for interpolation")
                data[idx_0, idx_1] = np.nanmean(values_ip)


###############################################################################
# Function accelerated with Numba
###############################################################################

# @measure_time
# @nb.njit(parallel=True)
# def triangle_faces(len_y, len_x):
#     """
#     Compute triangle faces from a raster DEM (len_y, len_x).

#     Parameters
#     ----------
#     len_y : int
#         Number of rows in the raster DEM.
#     len_x : int
#         Number of columns in the raster DEM.

#     Returns
#     -------
#     faces : uint32 array (num_faces, 3)
#         Triangle faces as vertex indices.
#     """
#     num_cells = (len_y - 1) * (len_x - 1)
#     faces = np.empty((2 * num_cells, 3), dtype=np.uint32)
#     for i in nb.prange(len_y - 1):
#         for j in range(len_x - 1):
#             v_00 = i * len_x + j
#             v_01 = i * len_x + (j + 1)
#             v_10 = (i + 1) * len_x + j
#             v_11 = (i + 1) * len_x + (j + 1)
#             idx = 2 * (i * (len_x - 1) + j)
#             faces[idx, 0] = v_00
#             faces[idx, 1] = v_10
#             faces[idx, 2] = v_11
#             idx += 1
#             faces[idx, 0] = v_00
#             faces[idx, 1] = v_11
#             faces[idx, 2] = v_01

#     return faces


@measure_time
@nb.njit(
    "Tuple((float64[:, :], uint32[:, :]))"
    "(float64[:, :], float64[:, :], float64[:, :], bool[:, :])",
    cache=True
    )
def triangle_vertices_faces(x, y, z, mask):
    """
    Build triangle mesh (vertices and faces) from raster coordinates (x, y, z).
    The boolean mask indicates which vertices are considered. A triangle is
    built if all three of its vertices are True in the boolean mask.

    Parameters
    ----------
    x : float array (len_y, len_x)
        x-coordinates of the raster DEM.
    y : float array (len_y, len_x)
        y-coordinates of the raster DEM.
    z : float array (len_y, len_x)
        z-coordinates of the raster DEM.
    mask : bool array (len_y, len_x)
        Mask with raster DEM points to be considered for the triangle mesh.

    Returns
    -------
    vertices : float array (num_vertices, 3)
        Triangle vertices.
    faces : uint32 array (num_faces, 3)
        Triangle faces as vertex indices.
    """
    len_y, len_x = mask.shape
    num_vertices = mask.sum()

    # Count kept faces
    num_faces = 0
    for i in range(len_y - 1):
        for j in range(len_x - 1):
            m_00 = mask[i, j]
            m_01 = mask[i, j + 1]
            m_10 = mask[i + 1, j]
            m_11 = mask[i + 1, j + 1]
            if m_00 and m_10 and m_11:
                num_faces += 1
            if m_00 and m_11 and m_01:
                num_faces += 1

    # Allocate output arrays
    vertices = np.empty((num_vertices, 3), dtype=x.dtype)
    faces = np.empty((num_faces, 3), dtype=np.uint32)

    # Fill vertices
    idx_o2n = np.full(len_y * len_x, -1, dtype=np.int64) # old to new index
    k = 0
    for i in range(len_y):
        row_offset = i * len_x
        for j in range(len_x):
            old_idx = row_offset + j
            if mask[i, j]:
                vertices[k, 0] = x[i, j]
                vertices[k, 1] = y[i, j]
                vertices[k, 2] = z[i, j]
                idx_o2n[old_idx] = k
                k += 1

    # Fill faces
    k = 0
    for i in range(len_y - 1):
        row_0 = i * len_x
        row_1 = (i + 1) * len_x
        for j in range(len_x - 1):
            v_00 = row_0 + j
            v_01 = row_0 + (j + 1)
            v_10 = row_1 + j
            v_11 = row_1 + (j + 1)
            m_00 = mask[i, j]
            m_01 = mask[i, j + 1]
            m_10 = mask[i + 1, j]
            m_11 = mask[i + 1, j + 1]
            if m_00 and m_10 and m_11:
                faces[k, 0] = idx_o2n[v_00]
                faces[k, 1] = idx_o2n[v_10]
                faces[k, 2] = idx_o2n[v_11]
                k += 1
            if m_00 and m_11 and m_01:
                faces[k, 0] = idx_o2n[v_00]
                faces[k, 1] = idx_o2n[v_11]
                faces[k, 2] = idx_o2n[v_01]
                k += 1

    return vertices, faces


@measure_time
@nb.njit("bool[:](float64[:, :], uint32[:, :])", cache=True, parallel=True)
def back_face_culling(vertices, faces):
    """
    Check visibility of triangles with back-face culling.

    Parameters
    ----------
    vertices : float array (num_vertices, 3)
        Triangle vertices.
    faces : uint32 array (num_faces, 3)
        Triangle faces as vertex indices.

    Returns
    -------
    mask_back : bool array (num_faces,)
        Boolean mask indicating which faces are visible.
    """
    num_faces = faces.shape[0]
    mask_back = np.empty(num_faces, dtype=np.bool_)

    for i in nb.prange(num_faces):
        i_0 = faces[i, 0]
        i_1 = faces[i, 1]
        i_2 = faces[i, 2]

        # Coordinates of triangle vertices
        x_0, y_0, z_0 = vertices[i_0, 0], vertices[i_0, 1], vertices[i_0, 2]
        x_1, y_1, z_1 = vertices[i_1, 0], vertices[i_1, 1], vertices[i_1, 2]
        x_2, y_2, z_2 = vertices[i_2, 0], vertices[i_2, 1], vertices[i_2, 2]

        # Compute two triangle edges
        e_1_x = x_1 - x_0
        e_1_y = y_1 - y_0
        e_1_z = z_1 - z_0
        e_2_x = x_2 - x_0
        e_2_y = y_2 - y_0
        e_2_z = z_2 - z_0

        # Upward triangle normal: tri_normal = cross(edge_1, edge_2)
        nx = e_1_y * e_2_z - e_1_z * e_2_y
        ny = e_1_z * e_2_x - e_1_x * e_2_z
        nz = e_1_x * e_2_y - e_1_y * e_2_x

        # Compute visibility: dot_product(tri_normal, v0) < 0
        mask_back[i] = (nx * x_0 + ny * y_0 + nz * z_0) < 0.0

    return mask_back


@measure_time
@nb.njit("float64[:, :](float64[:, :], uint32[:, :])", cache=True)
def compute_triangle_normals(vertices, faces):
    """
    Compute normal vectors for each triangle.

    Parameters
    ----------
    vertices : float array (num_vertices, 3)
        Triangle vertices.
    faces : uint32 array (num_faces, 3)
        Triangle faces as vertex indices.

    Returns
    -------
    tri_normals : float array (num_faces, 3)
        Normal vectors (unit vector) of the triangles.
    """
    num_faces = faces.shape[0]
    tri_normals = np.empty((num_faces, 3), dtype=vertices.dtype)
    for i in range(num_faces):
        vertices_tri = vertices[faces[i, :], :]
        edge_1 = vertices_tri[1, :] - vertices_tri[0, :]
        edge_2 = vertices_tri[2, :] - vertices_tri[0, :]
        normal = np.cross(edge_1, edge_2)
        normal /= np.linalg.norm(normal)
        tri_normals[i, :] = normal
    return tri_normals


@measure_time
@nb.njit("int32[:, :](uint32[:, :], int64, int64)", cache=True)
def vertex_adjacent_faces(faces, num_vertices, max_adj=6):
    """
    Compute normal vectors for each triangle.

    Parameters
    ----------
    faces : uint32 array (num_faces, 3)
        Triangle faces as vertex indices.
    num_vertices : int
        Number of vertices.
    max_adj : int
        Maximum number of adjacent faces per vertex.

    Returns
    -------
    faces_of_vertices : float array (num_vertices, 3)
        Indices of adjacent faces for each vertex. If a vertex has less than
        max_adj adjacent faces, the remaining entries are set to -1.
    """
    num_faces = faces.shape[0]
    faces_of_vertices = -np.ones((num_vertices, max_adj), dtype=np.int32)
    counts = np.zeros(num_vertices, dtype=np.int32)
    # -> for very large meshes, np.int32 might overflow (faces is uint32)
    for f in range(num_faces):
        for k in range(3):
            v = faces[f, k]
            c = counts[v]
            if c >= max_adj:
                raise ValueError("A vertex has more than max_adj adjacent"
                                 + " faces.")
            faces_of_vertices[v, c] = f
            counts[v] = c + 1

    return faces_of_vertices


# @nb.njit(
#     "Tuple((bool, float64, float64, float64, float64))"
#     "(float64[:], float64[:, :], float64)",
#     cache=True,
#     )
# def ray_triangle_intersect(direction, vertices_tri, eps=1e-8):
#     """
#     Check ray-triangle intersection using the Moeller-Trumbore algorithm.
#     Return a tuple with hit (bool) and distance (float). The origin of the
#     ray is fixed at the origin of the coordinate system (0.0, 0.0., 0.0).

#     Parameters
#     ----------
#     direction : float array (3,)
#         Ray direction (unit vector).
#     vertices_tri : float array (3, 3)
#         Triangle vertices with first dimension containing the tree vertices
#         and second dimension the x, y, z coordinates.
#     eps : float
#         Numerical tolerance.

#     Returns
#     -------
#     hit : bool
#         Whether the ray intersects the triangle.
#     t : float
#         Ray parameter of intersection. If direction is normalized, this is
#         the distance from the origin.
#     u : float
#         Barycentric coordinate of the intersection point with respect to
#         vertex 1.
#     v : float
#         Barycentric coordinate of the intersection point with respect to
#         vertex 2.
#     w : float
#         Barycentric coordinate of the intersection point with respect to
#         vertex 0.
#     """

#     # Direction
#     d_x, d_y, d_z = direction

#     # Vertices
#     v0_x, v0_y, v0_z = vertices_tri[0, :]
#     v1_x, v1_y, v1_z = vertices_tri[1, :]
#     v2_x, v2_y, v2_z = vertices_tri[2, :]

#     # Edge 1 (v1 - v0)
#     e1_x = v1_x - v0_x
#     e1_y = v1_y - v0_y
#     e1_z = v1_z - v0_z

#     # Edge 2 (v2 - v0)
#     e2_x = v2_x - v0_x
#     e2_y = v2_y - v0_y
#     e2_z = v2_z - v0_z

#     # Vector p (cross product of direction and edge 2)
#     p_x = d_y * e2_z - d_z * e2_y
#     p_y = d_z * e2_x - d_x * e2_z
#     p_z = d_x * e2_y - d_y * e2_x

#     # Dot product of edge 1 and p
#     det = e1_x * p_x + e1_y * p_y + e1_z * p_z

#     if -eps < det < eps:
#         return False, -1.0, np.nan, np.nan, np.nan

#     inv_det = 1.0 / det

#     # Vector s (s = -v0, since ray origin is fixed at (0,0,0))
#     s_x = -v0_x
#     s_y = -v0_y
#     s_z = -v0_z

#     # Dot product of s and p times 'inv_det'
#     u = (s_x * p_x + s_y * p_y + s_z * p_z) * inv_det
#     if u < -eps or u > 1.0 + eps:
#         return False, -1.0, np.nan, np.nan, np.nan

#     # Vector q (cross product of s and edge 1)
#     q_x = s_y * e1_z - s_z * e1_y
#     q_y = s_z * e1_x - s_x * e1_z
#     q_z = s_x * e1_y - s_y * e1_x

#     # Dot product of direction and q times 'inv_det'
#     v = (d_x * q_x + d_y * q_y + d_z * q_z) * inv_det
#     if v < -eps or (u + v) > 1.0 + eps:
#         return False, -1.0, np.nan, np.nan, np.nan

#     # Dot product of edge 2 and q times 'inv_det'
#     t = (e2_x * q_x + e2_y * q_y + e2_z * q_z) * inv_det
#     if t < eps:
#         return False, -1.0, np.nan, np.nan, np.nan

#     # Clamp barycentric coordinates for interpolation
#     if u < 0.0:
#         u = 0.0
#     elif u > 1.0:
#         u = 1.0
#     if v < 0.0:
#         v = 0.0
#     elif v > 1.0:
#         v = 1.0
#     w = 1.0 - u - v

#     return True, t, u, v, w


@nb.njit("Tuple((float64, float64))(float64[:], float64[:, :])", cache=True)
def ray_triangle_barycentric_coords(direction, vertices_tri):
    """
    Compute barycentric coordinates of the ray-triangle intersection point
    using the Moeller-Trumbore algorithm. The origin of the ray is fixed at
    the origin of the coordinate system (0.0, 0.0., 0.0). The coordinates
    u and v can lie slightly outside of the valid range [0.0, 1.0] due to a
    different algorithms / data type used for the ray-triangle intersection
    computation.

    Parameters
    ----------
    direction : float array (3,)
        Ray direction (unit vector).
    vertices_tri : float array (3, 3)
        Triangle vertices with first dimension containing the tree vertices
        and second dimension the x, y, z coordinates.

    Returns
    -------
    u : float
        Barycentric coordinate of the intersection point with respect to
        vertex 1.
    v : float
        Barycentric coordinate of the intersection point with respect to
        vertex 2.
    """

    # Direction
    d_x, d_y, d_z = direction

    # Vertices
    v0_x, v0_y, v0_z = vertices_tri[0, :]
    v1_x, v1_y, v1_z = vertices_tri[1, :]
    v2_x, v2_y, v2_z = vertices_tri[2, :]

    # Edge 1 (v1 - v0)
    e1_x = v1_x - v0_x
    e1_y = v1_y - v0_y
    e1_z = v1_z - v0_z

    # Edge 2 (v2 - v0)
    e2_x = v2_x - v0_x
    e2_y = v2_y - v0_y
    e2_z = v2_z - v0_z

    # Vector p (cross product of direction and edge 2)
    p_x = d_y * e2_z - d_z * e2_y
    p_y = d_z * e2_x - d_x * e2_z
    p_z = d_x * e2_y - d_y * e2_x

    # Dot product of edge 1 and p
    det = e1_x * p_x + e1_y * p_y + e1_z * p_z

    inv_det = 1.0 / det

    # Vector s (s = -v0, since ray origin is fixed at (0,0,0))
    s_x = -v0_x
    s_y = -v0_y
    s_z = -v0_z

    # Dot product of s and p times 'inv_det'
    u = (s_x * p_x + s_y * p_y + s_z * p_z) * inv_det

    # Vector q (cross product of s and edge 1)
    q_x = s_y * e1_z - s_z * e1_y
    q_y = s_z * e1_x - s_x * e1_z
    q_z = s_x * e1_y - s_y * e1_x

    # Dot product of direction and q times 'inv_det'
    v = (d_x * q_x + d_y * q_y + d_z * q_z) * inv_det

    return u, v


@measure_time
@nb.njit(
    "float64[:, :]"
    "(uint32[:, :], bool[:], int32[:], float64[:, :], uint32[:], "
    "float64[:, :], float64[:, :], float64[:, :])",
    parallel=True,
    cache=True
    )
def interpolate_triangle_normals(
    faces, mask_bfc, idx_tri, vertices, vertices_idx,
    img_elev_2d, img_azim_2d, vertices_normals):
    """
    Interpolate triangle normals at ray-triangle intersection points from
    triangle mesh normals at the vertices.

    Parameters
    ----------
    faces : uint32 array (num_faces, 3)
        Triangle faces as vertex indices.
    mask_bfc : bool array (num_faces,)
        Boolean mask indicating which faces are visible.
    idx_tri : int32 array (num_rays,)
        triangle indices for each ray. If a ray does not hit any triangle,
        the value is -1.
    vertices : float array (num_vertices, 3)
        Triangle vertices.
    vertices_idx : uint32 array (num_vertices_normals,)
        Indices of vertices for which normals are available.
    img_elev_2d : float array (num_elev, num_azim)
        Elevation angles of rays in radians.
    img_azim_2d : float array (num_elev, num_azim)
        Azimuth angles of rays in radians.
    vertices_normals : float array (num_vertices_normals, 3)
        Normal vectors (unit vectors) at the vertices.

    Returns
    -------
    tri_normals_ip : float array (num_hit, 3)
        Interpolated triangle normals at intersection points.
    """

    faces_sel = faces[mask_bfc, :]
    mask_hit = (idx_tri != -1)
    idx_tri_sel = idx_tri[mask_hit]
    num_vertices = vertices.shape[0]

    tri_normals_ip = np.empty((mask_hit.sum(), 3), dtype=np.float64)
    mapping = np.full(num_vertices, -1)
    mapping[vertices_idx] = np.arange(vertices_idx.size)
    idx_tri = np.ascontiguousarray(idx_tri)
    idx_i, idx_j = np.where(idx_tri.reshape(img_azim_2d.shape) != -1)
    for i in nb.prange(0, mask_hit.sum()):

        # Get barycentric coordinates of ray-triangle intersection
        idx_vertices = faces_sel[idx_tri_sel[i], :]
        idx = mapping[idx_vertices]
        # ---------------------------------------------------------------------
        # Constant triangle normal
        # ---------------------------------------------------------------------
        # tri_normal = vertices_normals[idx[0], :] \
        #     + vertices_normals[idx[1], :] \
        #     + vertices_normals[idx[2], :]
        # ---------------------------------------------------------------------
        # Interpolate triangle normal at ray-triangle intersection point
        # ---------------------------------------------------------------------
        x = np.cos(img_elev_2d[idx_i[i], idx_j[i]]) \
            * np.sin(img_azim_2d[idx_i[i], idx_j[i]])
        y = np.cos(img_elev_2d[idx_i[i], idx_j[i]]) \
            * np.cos(img_azim_2d[idx_i[i], idx_j[i]])
        z = np.sin(img_elev_2d[idx_i[i], idx_j[i]])
        direction = np.array([x, y, z], dtype=np.float64)
        triangle_sel = vertices[idx_vertices, :]
        u, v = ray_triangle_barycentric_coords(direction, triangle_sel)
        if u < 0.0:
            u = 0.0
        elif u > 1.0:
            u = 1.0
        if v < 0.0:
            v = 0.0
        elif v > 1.0:
            v = 1.0
        w = 1.0 - u - v
        # ------------------------------------------
        tri_normal = w * vertices_normals[idx[0], :] \
            + u * vertices_normals[idx[1], :] \
            + v * vertices_normals[idx[2], :]
        # ---------------------------------------------------------------------
        tri_normals_ip[i, :] = tri_normal / np.sqrt((tri_normal**2).sum())

    return tri_normals_ip
