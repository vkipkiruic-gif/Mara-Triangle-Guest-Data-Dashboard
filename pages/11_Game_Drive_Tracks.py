import io
import math
import os
import re
import struct
import tempfile
import urllib.request
import zipfile

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.collections import LineCollection
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from PIL import Image

try:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, RGBColor
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False


# ==============================================================================
# 1. PURE-PYTHON ESRI SHAPEFILE (.SHP + .DBF + .PRJ) READER (ZERO GDAL NEEDED)
# ==============================================================================
def _utm_to_wgs84(easting: float, northing: float, zone: int = 36, southern: bool = True):
    a = 6378137.0
    f = 1 / 298.257223563
    k0 = 0.9996
    e2 = f * (2 - f)
    ep2 = e2 / (1 - e2)

    x = easting - 500000.0
    y = northing - (10000000.0 if southern else 0.0)

    M = y / k0
    mu = M / (a * (1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256))
    e1 = (1 - math.sqrt(1 - e2)) / (1 + math.sqrt(1 - e2))

    J1 = 3 * e1 / 2 - 27 * e1**3 / 32
    J2 = 21 * e1**2 / 16 - 55 * e1**4 / 32
    J3 = 151 * e1**3 / 96
    J4 = 1097 * e1**4 / 512

    fp = mu + J1 * math.sin(2 * mu) + J2 * math.sin(4 * mu) + J3 * math.sin(6 * mu) + J4 * math.sin(8 * mu)

    sin_fp = math.sin(fp)
    cos_fp = math.cos(fp)
    tan_fp = math.tan(fp)

    C1 = ep2 * cos_fp**2
    T1 = tan_fp**2
    R1 = a * (1 - e2) / ((1 - e2 * sin_fp**2) ** 1.5)
    N1 = a / math.sqrt(1 - e2 * sin_fp**2)
    D = x / (N1 * k0)

    lat_rad = fp - (N1 * tan_fp / R1) * (
        D**2 / 2
        - (5 + 3 * T1 + 10 * C1 - 4 * C1**2 - 9 * ep2) * D**4 / 24
        + (61 + 90 * T1 + 298 * C1 + 45 * T1**2 - 252 * ep2 - 3 * C1**2) * D**6 / 720
    )
    lon0 = math.radians((zone - 1) * 6 - 180 + 3)
    lon_rad = lon0 + (
        D
        - (1 + 2 * T1 + C1) * D**3 / 6
        + (5 - 2 * C1 + 28 * T1 - 3 * C1**2 + 8 * ep2 + 24 * T1**2) * D**5 / 120
    ) / cos_fp

    return math.degrees(lon_rad), math.degrees(lat_rad)


def _web_mercator_to_wgs84(x: float, y: float):
    lon = (x / 20037508.342789244) * 180.0
    lat = math.degrees(2.0 * math.atan(math.exp((y / 20037508.342789244) * math.pi)) - math.pi / 2.0)
    return lon, lat


def _detect_crs_info(prj_text: str):
    if not prj_text:
        return None
    up = prj_text.upper()
    if any(k in up for k in ["3857", "900913", "PSEUDO_MERCATOR", "AUXILIARY_SPHERE", "POPULAR_VISUALISATION"]):
        return ("WEBMERCATOR", None)
    if "UTM" in up or "TRANSVERSE_MERCATOR" in up:
        zone = 36
        m_zone = re.search(r"ZONE[_\s]*(\d{1,2})", up)
        if m_zone:
            zone = int(m_zone.group(1))
        else:
            m_hem = re.search(r"\b(\d{1,2})[SN]\b", up)
            if m_hem:
                zone = int(m_hem.group(1))
        southern = (
            ("SOUTH" in up)
            or bool(re.search(rf"{zone}S\b", up))
            or ("FALSE_NORTHING,10000000" in up.replace(" ", "").replace(chr(34), ""))
        )
        return ("UTM", (zone, southern))
    if "GEOGCS" in up and "PROJCS" not in up:
        return ("WGS84", None)
    return None


def _read_dbf_records(dbf_path: str) -> list[dict]:
    if not os.path.exists(dbf_path):
        return []
    with open(dbf_path, "rb") as f:
        header = f.read(32)
        if len(header) < 32:
            return []
        num_records = struct.unpack("<I", header[4:8])[0]
        header_len = struct.unpack("<H", header[8:10])[0]
        record_len = struct.unpack("<H", header[10:12])[0]

        fields = []
        while f.tell() < header_len - 1:
            desc = f.read(32)
            if not desc or desc[0] == 0x0D:
                break
            name = desc[:11].split(bytes([0]))[0].decode("utf-8", errors="ignore").strip()
            ftype = chr(desc[11])
            flen = desc[16]
            fields.append((name, ftype, flen))

        f.seek(header_len)
        records = []
        for _ in range(num_records):
            rec_bytes = f.read(record_len)
            if len(rec_bytes) < record_len:
                break
            if rec_bytes[0:1] == b"*":
                continue
            pos = 1
            row = {}
            for name, ftype, flen in fields:
                raw_val = rec_bytes[pos:pos + flen].decode("utf-8", errors="ignore").strip()
                pos += flen
                row[name] = raw_val
            records.append(row)
        return records


def load_shapefile_zip(uploaded_zip, fallback_name: str) -> list[dict]:
    with tempfile.TemporaryDirectory() as tmpdir:
        zip_path = os.path.join(tmpdir, "archive.zip")
        with open(zip_path, "wb") as f:
            f.write(uploaded_zip.getvalue())
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmpdir)

        shp_path = None
        for root, _, files in os.walk(tmpdir):
            for fname in files:
                if fname.lower().endswith(".shp") and not fname.startswith("._"):
                    shp_path = os.path.join(root, fname)
                    break
            if shp_path:
                break

        if not shp_path:
            raise ValueError(f"No .shp file found inside {uploaded_zip.name}.")

        base_path = os.path.splitext(shp_path)[0]
        dbf_path = base_path + ".dbf"
        prj_path = base_path + ".prj"

        prj_text = ""
        if os.path.exists(prj_path):
            with open(prj_path, "r", encoding="utf-8", errors="ignore") as pf:
                prj_text = pf.read()
        crs_info = _detect_crs_info(prj_text)

        records = _read_dbf_records(dbf_path)
        name_field = None
        if records:
            for k in records[0].keys():
                if any(tok in k.lower() for tok in [
                    "name", "conserv", "area", "zone", "sector", "patrol",
                    "river", "lugga", "road", "track", "post", "station", "gate", "base"
                ]):
                    name_field = k
                    break

        def to_lonlat(x, y):
            if abs(x) <= 180.0 and abs(y) <= 90.0:
                return (x, y)
            if crs_info is not None and crs_info[0] == "WEBMERCATOR":
                return _web_mercator_to_wgs84(x, y)
            if crs_info is not None and crs_info[0] == "UTM":
                zone, southern = crs_info[1]
                return _utm_to_wgs84(x, y, zone=zone, southern=southern)
            if 3_200_000 <= abs(x) <= 5_000_000 and abs(y) <= 1_200_000:
                return _web_mercator_to_wgs84(x, y)
            return _utm_to_wgs84(x, y, zone=36, southern=True)

        features = []
        with open(shp_path, "rb") as sf:
            file_hdr = sf.read(100)
            if len(file_hdr) < 100:
                return []
            file_len_bytes = struct.unpack(">I", file_hdr[24:28])[0] * 2

            rec_idx = 0
            while sf.tell() < file_len_bytes:
                rec_hdr = sf.read(8)
                if len(rec_hdr) < 8:
                    break
                content_len = struct.unpack(">I", rec_hdr[4:8])[0] * 2
                content = sf.read(content_len)
                if len(content) < 4:
                    break

                shape_type = struct.unpack("<I", content[0:4])[0]
                attrs = records[rec_idx] if rec_idx < len(records) else {}
                rec_idx += 1

                feat_name = fallback_name
                if name_field and attrs.get(name_field):
                    cand = str(attrs[name_field]).strip()
                    if cand and cand.lower() not in ("none", "nan", "null"):
                        feat_name = cand

                if shape_type in (1, 11, 21) and len(content) >= 20:
                    x, y = struct.unpack("<dd", content[4:20])
                    lon, lat = to_lonlat(x, y)
                    features.append({"geom_type": "Point", "parts": [[(lon, lat)]], "name": feat_name, "attrs": attrs})

                elif shape_type in (8, 18, 28) and len(content) >= 40:
                    num_pts = struct.unpack("<I", content[36:40])[0]
                    pts = []
                    for i in range(num_pts):
                        off = 40 + i * 16
                        if off + 16 <= len(content):
                            x, y = struct.unpack("<dd", content[off:off + 16])
                            pts.append(to_lonlat(x, y))
                    if pts:
                        features.append({"geom_type": "Point", "parts": [pts], "name": feat_name, "attrs": attrs})

                elif shape_type in (3, 13, 23, 5, 15, 25) and len(content) >= 44:
                    gtype = "Polyline" if shape_type in (3, 13, 23) else "Polygon"
                    num_parts, num_pts = struct.unpack("<II", content[36:44])
                    parts_idx = list(struct.unpack(f"<{num_parts}I", content[44:44 + 4 * num_parts]))
                    pts_start = 44 + 4 * num_parts
                    all_pts = []
                    for i in range(num_pts):
                        off = pts_start + i * 16
                        if off + 16 <= len(content):
                            x, y = struct.unpack("<dd", content[off:off + 16])
                            all_pts.append(to_lonlat(x, y))
                    rings = []
                    for p_i in range(num_parts):
                        s_idx = parts_idx[p_i]
                        e_idx = parts_idx[p_i + 1] if p_i + 1 < num_parts else len(all_pts)
                        seg = all_pts[s_idx:e_idx]
                        if seg:
                            rings.append(seg)
                    if rings:
                        features.append({"geom_type": gtype, "parts": rings, "name": feat_name, "attrs": attrs})

        return features


def get_features_bounds(features: list[dict], clip_near_box=None):
    xs, ys = [], []
    for feat in features:
        f_xs, f_ys = [], []
        for ring in feat["parts"]:
            for lon, lat in ring:
                if -180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0:
                    f_xs.append(lon)
                    f_ys.append(lat)
        if not f_xs:
            continue
        f_min_x, f_max_x = min(f_xs), max(f_xs)
        f_min_y, f_max_y = min(f_ys), max(f_ys)
        if clip_near_box is not None:
            pad = 0.45
            if (
                f_max_x < clip_near_box[0] - pad
                or f_min_x > clip_near_box[2] + pad
                or f_max_y < clip_near_box[1] - pad
                or f_min_y > clip_near_box[3] + pad
            ):
                continue
        xs.extend([f_min_x, f_max_x])
        ys.extend([f_min_y, f_max_y])
    if not xs:
        return None
    return (min(xs), min(ys), max(xs), max(ys))


def get_feature_centroid(feat: dict):
    xs, ys = [], []
    for ring in feat["parts"]:
        for lon, lat in ring:
            xs.append(lon)
            ys.append(lat)
    if not xs:
        return None
    return (sum(xs) / len(xs), sum(ys) / len(ys))


# ==============================================================================
# 2. BASEMAP TILE STITCHER & CARTOGRAPHIC ELEMENTS (NORTH ARROW, SCALE BAR, LOGO)
# ==============================================================================
BASEMAP_PROVIDERS = {
    "Esri World Topographic (Bright Relief & Labels)": [
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
        "https://basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}.png",
    ],
    "CartoDB Voyager (Ultra-Light Pastel Terrain)": [
        "https://basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}.png",
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
    ],
    "Esri World Imagery (Satellite)": [
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
    ],
}


@st.cache_data(show_spinner=False, ttl=86400)
def _fetch_single_tile_bytes(url: str):
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; MaraConservationGIS/1.0)",
        "Accept": "image/png,image/jpeg,image/*,*/*;q=0.8",
    }
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=8) as resp:
        return resp.read()


def fetch_basemap_tiles(
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    zoom: int = 11,
    provider_label: str = "Esri World Topographic (Bright Relief & Labels)",
):
    def deg2num(lat_deg, lon_deg, z):
        lat_rad = math.radians(max(min(lat_deg, 85.0511), -85.0511))
        n = 2.0 ** z
        xtile = int((lon_deg + 180.0) / 360.0 * n)
        ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
        return xtile, ytile

    def num2deg(xtile, ytile, z):
        n = 2.0 ** z
        lon_deg = xtile / n * 360.0 - 180.0
        lat_rad = math.atan(math.sinh(math.pi * (1 - 2 * ytile / n)))
        lat_deg = math.degrees(lat_rad)
        return lat_deg, lon_deg

    x_min, y_max = deg2num(min_lat, min_lon, zoom)
    x_max, y_min = deg2num(max_lat, max_lon, zoom)

    while (x_max - x_min + 1) * (y_max - y_min + 1) > 49 and zoom > 7:
        zoom -= 1
        x_min, y_max = deg2num(min_lat, min_lon, zoom)
        x_max, y_min = deg2num(max_lat, max_lon, zoom)

    cols = max(x_max - x_min + 1, 1)
    rows = max(y_max - y_min + 1, 1)
    canvas = Image.new("RGB", (cols * 256, rows * 256), (250, 249, 246))

    url_templates = BASEMAP_PROVIDERS.get(
        provider_label, BASEMAP_PROVIDERS["Esri World Topographic (Bright Relief & Labels)"]
    )
    for x in range(x_min, x_max + 1):
        for y in range(y_min, y_max + 1):
            for tmpl in url_templates:
                url = tmpl.format(z=zoom, x=x, y=y)
                try:
                    raw_bytes = _fetch_single_tile_bytes(url)
                    tile_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                    canvas.paste(tile_img, ((x - x_min) * 256, (y - y_min) * 256))
                    break
                except Exception:
                    continue

    north_lat, west_lon = num2deg(x_min, y_min, zoom)
    south_lat, east_lon = num2deg(x_max + 1, y_max + 1, zoom)
    return canvas, (west_lon, east_lon, south_lat, north_lat)


def draw_north_arrow(ax, x_frac=0.91, y_frac=0.11):
    """Draws a crisp cartographic North Arrow matching Figures 10–14."""
    ax_inset = ax.inset_axes([x_frac - 0.035, y_frac - 0.055, 0.07, 0.11], transform=ax.transAxes)
    ax_inset.set_xlim(-1.2, 1.2)
    ax_inset.set_ylim(-1.2, 1.35)
    ax_inset.set_aspect("equal")
    ax_inset.axis("off")

    left_half = mpatches.Polygon([[0, 0.95], [-0.45, -0.75], [0, -0.35]], closed=True, facecolor="#111111", edgecolor="#111111", lw=1.0, zorder=3)
    right_half = mpatches.Polygon([[0, 0.95], [0.45, -0.75], [0, -0.35]], closed=True, facecolor="white", edgecolor="#111111", lw=1.0, zorder=3)
    ax_inset.add_patch(left_half)
    ax_inset.add_patch(right_half)
    ax_inset.text(0, 1.02, "N", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color="#111111", zorder=4)


def draw_scale_bar(ax, min_lon, max_lon, min_lat, max_lat):
    mid_lat = (min_lat + max_lat) / 2.0
    km_per_deg_lon = 111.32 * math.cos(math.radians(mid_lat))
    map_width_km = (max_lon - min_lon) * km_per_deg_lon

    target_km = map_width_km * 0.22
    nice_steps = [2, 5, 10, 15, 20, 25, 30, 50]
    scale_km = min(nice_steps, key=lambda s: abs(s - target_km))
    bar_deg = scale_km / max(km_per_deg_lon, 1e-6)

    x0 = min_lon + (max_lon - min_lon) * 0.28
    y0 = min_lat + (max_lat - min_lat) * 0.055
    h = (max_lat - min_lat) * 0.011

    half = bar_deg / 2.0
    ax.add_patch(mpatches.Rectangle((x0, y0), half, h, facecolor="#111111", edgecolor="#111111", linewidth=0.9, zorder=19))
    ax.add_patch(mpatches.Rectangle((x0 + half, y0), half, h, facecolor="white", edgecolor="#111111", linewidth=0.9, zorder=19))

    ax.text(x0, y0 + h * 1.45, "0", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#111111", zorder=20)
    ax.text(x0 + half, y0 + h * 1.45, f"{scale_km / 2:g}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#111111", zorder=20)
    ax.text(x0 + bar_deg, y0 + h * 1.45, f"{scale_km:g} km", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#111111", zorder=20)


def _find_repo_logo_bytes():
    candidates = [
        "mara_conservancy_logo.png", "mara_conservancy_logo.jpg",
        "logo.png", "logo.jpg",
        "assets/mara_conservancy_logo.png", "assets/logo.png",
        "images/mara_conservancy_logo.png", "images/logo.png",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                with open(path, "rb") as f:
                    return f.read()
            except Exception:
                pass
    return None


def add_top_right_logo(ax, logo_bytes, logo_scale_pct: int = 60):
    effective_bytes = logo_bytes if logo_bytes else _find_repo_logo_bytes()
    if not effective_bytes:
        return
    pil_rgba = Image.open(io.BytesIO(effective_bytes)).convert("RGBA")
    alpha_bbox = pil_rgba.getchannel("A").getbbox()
    if alpha_bbox:
        pil_rgba = pil_rgba.crop(alpha_bbox)

    bg = Image.new("RGBA", pil_rgba.size, (255, 255, 255, 255))
    pil_logo = Image.alpha_composite(bg, pil_rgba).convert("RGB")

    gray = pil_logo.convert("L")
    mask = gray.point(lambda p: 255 if p < 232 else 0)
    bbox = mask.getbbox()
    if bbox:
        pad_trim = 4
        x0 = max(bbox[0] - pad_trim, 0)
        y0 = max(bbox[1] - pad_trim, 0)
        x1 = min(bbox[2] + pad_trim, pil_logo.width)
        y1 = min(bbox[3] + pad_trim, pil_logo.height)
        pil_logo = pil_logo.crop((x0, y0, x1, y1))

    factor = max(logo_scale_pct, 20) / 100.0
    target_h = max(int(76 * factor), 24)
    scale = target_h / max(float(pil_logo.height), 1.0)
    target_w = min(max(int(pil_logo.width * scale), 28), 180)
    pil_resized = pil_logo.resize((target_w, target_h), Image.LANCZOS)

    oi = OffsetImage(np.asarray(pil_resized), zoom=0.45)
    ab = AnnotationBbox(
        oi,
        (0.992, 0.992),
        xycoords="axes fraction",
        box_alignment=(1.0, 1.0),
        frameon=True,
        bboxprops=dict(
            facecolor="white",
            edgecolor="#1F4E78",
            linewidth=0.75,
            boxstyle="round,pad=0.08",
            alpha=0.95
        ),
        zorder=99
    )
    ax.add_artist(ab)


# ==============================================================================
# 3. PARSE EARTH-RANGER SUBJECT TRACKS (LINESTRING WKT OR POINT COORDINATES)
# ==============================================================================
def _haversine_km_vec(lon1, lat1, lon2, lat2):
    r = 6371.0
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arctan2(np.sqrt(a), np.sqrt(np.maximum(1.0 - a, 0.0)))


def parse_camp_tracks_file(
    uploaded_file,
    sheet_name=0,
    exclude_junk: bool = True,
    max_speed_kmhr: float = 120.0,
) -> dict:
    """
    Parses an EarthRanger `subject_tracks` CSV or Excel sheet into fast vectorized
    2-point segments `np.ndarray` of shape `(N, 2, 2)` for `LineCollection` rendering,
    along with total distance (km), vehicle/subject list, and bounding box.
    """
    if uploaded_file.name.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(uploaded_file, sheet_name=sheet_name)
    else:
        df = pd.read_csv(uploaded_file)

    df.columns = [str(c).strip() for c in df.columns]
    raw_rows = len(df)

    # Filter junk_status if present
    if exclude_junk and "junk_status" in df.columns:
        junk_bool = df["junk_status"].astype(str).str.strip().str.lower().isin(["true", "1", "yes"])
        df = df[~junk_bool].copy()

    # Filter unrealistic GPS speed spikes if speed_kmhr is present
    if max_speed_kmhr and max_speed_kmhr > 0 and "speed_kmhr" in df.columns:
        spd = pd.to_numeric(df["speed_kmhr"], errors="coerce").fillna(0.0)
        df = df[spd <= max_speed_kmhr].copy()

    # Extract vehicle/subject names
    subj_col = next((c for c in df.columns if c in ("subject__name", "subject_name", "vehicle", "name")), None)
    vehicles = (
        sorted(df[subj_col].dropna().astype(str).str.strip().unique().tolist())
        if subj_col and len(df) > 0
        else []
    )

    segments_list = []
    total_km = 0.0

    # Case A: EarthRanger WKT `geometry` column (`LINESTRING (lon1 lat1, lon2 lat2, ...)`)
    if "geometry" in df.columns:
        geom_s = df["geometry"].dropna().astype(str)
        # Fast regex vector extraction for standard 2-vertex LINESTRING segments
        extracted = geom_s.str.extract(
            r"LINESTRING\s*\(\s*([-\d.]+)\s+([-\d.]+)\s*,\s*([-\d.]+)\s+([-\d.]+)\s*\)"
        )
        valid_2pt = extracted.dropna().astype(float)

        if len(valid_2pt) > 0:
            lon1 = valid_2pt[0].to_numpy()
            lat1 = valid_2pt[1].to_numpy()
            lon2 = valid_2pt[2].to_numpy()
            lat2 = valid_2pt[3].to_numpy()

            # Drop absurd GPS jumps (> 15 km in a single segment)
            seg_km = _haversine_km_vec(lon1, lat1, lon2, lat2)
            keep_mask = seg_km <= 15.0
            lon1, lat1, lon2, lat2, seg_km = (
                lon1[keep_mask],
                lat1[keep_mask],
                lon2[keep_mask],
                lat2[keep_mask],
                seg_km[keep_mask],
            )

            pts1 = np.column_stack([lon1, lat1])
            pts2 = np.column_stack([lon2, lat2])
            segments_arr = np.stack([pts1, pts2], axis=1)  # shape (N, 2, 2)
            segments_list.append(segments_arr)

            if "dist_meters" in df.columns:
                matched_idx = valid_2pt.index[keep_mask]
                total_km = float(pd.to_numeric(df.loc[matched_idx, "dist_meters"], errors="coerce").fillna(0.0).sum()) / 1000.0
            else:
                total_km = float(seg_km.sum())

        # Handle any multi-vertex (>2 pts) LINESTRING rows if present
        unmatched = geom_s.loc[~geom_s.index.isin(valid_2pt.index)]
        for wkt in unmatched:
            m = re.search(r"LINESTRING\s*\(([^)]+)\)", wkt)
            if not m:
                continue
            pairs = [p.strip().split() for p in m.group(1).split(",") if len(p.strip().split()) >= 2]
            if len(pairs) >= 2:
                coords = np.array([[float(p[0]), float(p[1])] for p in pairs])
                seg_pairs = np.stack([coords[:-1], coords[1:]], axis=1)
                segments_list.append(seg_pairs)

    # Case B: Point Latitude / Longitude table sorted by timestamp & subject
    else:
        lat_col = next((c for c in df.columns if "lat" in c.lower()), None)
        lon_col = next((c for c in df.columns if "lon" in c.lower()), None)
        if not lat_col or not lon_col:
            raise ValueError(
                f"File '{uploaded_file.name}' must contain either a WKT 'geometry' column or 'Latitude'/'Longitude' columns."
            )
        time_col = next((c for c in df.columns if any(k in c.lower() for k in ["segment_start", "recorded_at", "timestamp", "time", "date"])), None)
        work = df.copy()
        work["_lat"] = pd.to_numeric(work[lat_col], errors="coerce")
        work["_lon"] = pd.to_numeric(work[lon_col], errors="coerce")
        work = work.dropna(subset=["_lat", "_lon"])
        if time_col:
            work = work.sort_values(by=time_col)

        groups = work.groupby(subj_col) if subj_col else [("All", work)]
        for _, grp in groups:
            if len(grp) < 2:
                continue
            lons = grp["_lon"].to_numpy()
            lats = grp["_lat"].to_numpy()
            seg_km = _haversine_km_vec(lons[:-1], lats[:-1], lons[1:], lats[1:])
            keep = seg_km <= 15.0
            pts1 = np.column_stack([lons[:-1][keep], lats[:-1][keep]])
            pts2 = np.column_stack([lons[1:][keep], lats[1:][keep]])
            if len(pts1) > 0:
                segments_list.append(np.stack([pts1, pts2], axis=1))
                total_km += float(seg_km[keep].sum())

    if segments_list:
        all_segments = np.concatenate(segments_list, axis=0)
        min_lon = float(np.min(all_segments[:, :, 0]))
        max_lon = float(np.max(all_segments[:, :, 0]))
        min_lat = float(np.min(all_segments[:, :, 1]))
        max_lat = float(np.max(all_segments[:, :, 1]))
        bounds = (min_lon, min_lat, max_lon, max_lat)
    else:
        all_segments = np.empty((0, 2, 2), dtype=float)
        bounds = None

    return {
        "segments": all_segments,
        "segment_count": int(len(all_segments)),
        "raw_rows": int(raw_rows),
        "total_km": round(total_km, 2),
        "vehicles": vehicles,
        "bounds": bounds,
    }


# ==============================================================================
# 4. RENDER INDEPENDENT GAME DRIVE TRACKS MAP (FIGURES 10–14 STYLE)
# ==============================================================================
CONSERVANCY_PALETTE = ["#D62728", "#1E8449", "#2874A6", "#8E44AD", "#16A085"]


def render_single_camp_tracks_map(
    camp_name: str,
    report_period: str,
    track_data: dict,
    track_color: str = "#7B3294",
    track_linewidth: float = 0.85,
    track_alpha: float = 0.78,
    frame_to_boundary: bool = True,
    basemap_provider: str = "Esri World Topographic (Bright Relief & Labels)",
    conservancies: list = None,
    rivers_features: list = None,
    rivers_label: str = "Luggas",
    roads_features: list = None,
    roads_label: str = "Main Roads",
    ranger_features: list = None,
    ranger_posts_label: str = "Ranger Bases",
    label_ranger_posts: bool = True,
    logo_bytes=None,
    zoom_level: int = 11,
    logo_scale_pct: int = 60,
    area_fill_alpha: float = 0.0,
) -> bytes:
    """
    Renders an independent Game Drive Tracks map for one camp (matching Figures 10–14):
      Title: `<CAMP NAME> GAME DRIVES TRACKS, <REPORT PERIOD>`
      Includes Mara Triangle Boundary, Main Roads, Luggas, Ranger Bases, Legend,
      Scale Bar, North Arrow, and Top-Right Mara Conservancy Logo.
    """
    conservancies = conservancies or []
    rivers_features = rivers_features or []
    roads_features = roads_features or []
    ranger_features = ranger_features or []

    # Determine framing extent (prefer Mara Triangle / Boundary shapefile so every camp map shares consistent scale)
    boundary_bounds = []
    for _, c_feats, _ in conservancies:
        b = get_features_bounds(c_feats)
        if b is not None:
            boundary_bounds.append(b)

    if frame_to_boundary and boundary_bounds:
        min_lon = min(b[0] for b in boundary_bounds)
        min_lat = min(b[1] for b in boundary_bounds)
        max_lon = max(b[2] for b in boundary_bounds)
        max_lat = max(b[3] for b in boundary_bounds)
    elif track_data.get("bounds") is not None:
        min_lon, min_lat, max_lon, max_lat = track_data["bounds"]
    else:
        min_lon, min_lat, max_lon, max_lat = 34.72, -1.62, 35.10, -1.22

    lon_span = max(max_lon - min_lon, 0.06)
    lat_span = max(max_lat - min_lat, 0.06)
    min_lon -= lon_span * 0.18
    max_lon += lon_span * 0.14
    min_lat -= lat_span * 0.12
    max_lat += lat_span * 0.09

    fig_w, fig_h = 13.5, 9.5
    target_aspect = fig_w / fig_h
    mid_lat_rad = math.radians((min_lat + max_lat) / 2.0)
    cos_lat = max(math.cos(mid_lat_rad), 0.1)

    cur_lon_span = max_lon - min_lon
    cur_lat_span = max_lat - min_lat
    if (cur_lon_span * cos_lat / cur_lat_span) < target_aspect:
        desired_lon = (cur_lat_span * target_aspect) / cos_lat
        extra = desired_lon - cur_lon_span
        min_lon -= extra * 0.55
        max_lon += extra * 0.45
    else:
        desired_lat = (cur_lon_span * cos_lat) / target_aspect
        lat_c = (min_lat + max_lat) / 2.0
        min_lat = lat_c - desired_lat / 2.0
        max_lat = lat_c + desired_lat / 2.0

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=220)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # 1. Basemap
    basemap_img, extent = fetch_basemap_tiles(
        min_lon, min_lat, max_lon, max_lat, zoom=zoom_level, provider_label=basemap_provider
    )
    ax.imshow(basemap_img, extent=extent, aspect="auto", alpha=0.80, zorder=1)
    ax.set_xlim(min_lon, max_lon)
    ax.set_ylim(min_lat, max_lat)
    ax.set_aspect(1.0 / cos_lat, adjustable="box")

    legend_handles = []

    # 2. Luggas / Rivers
    if rivers_features:
        for feat in rivers_features:
            for ring in feat["parts"]:
                ax.plot([p[0] for p in ring], [p[1] for p in ring], color="#4DA6FF", linewidth=1.1, alpha=0.85, zorder=4)
        legend_handles.append(mlines.Line2D([], [], color="#4DA6FF", linewidth=1.6, label=rivers_label))

    # 3. Main Roads
    if roads_features:
        for feat in roads_features:
            for ring in feat["parts"]:
                ax.plot([p[0] for p in ring], [p[1] for p in ring], color="#A0522D", linewidth=1.2, alpha=0.82, zorder=5)
        legend_handles.append(mlines.Line2D([], [], color="#A0522D", linewidth=1.7, label=roads_label))

    # 4. Conservancy / Mara Triangle Boundary
    fill_a = min(max(area_fill_alpha, 0.0), 0.30)
    for idx, (layer_label, c_feats, layer_col) in enumerate(conservancies):
        if not c_feats:
            continue
        lstyle = "-" if idx == 0 else "--"
        for feat in c_feats:
            for ring in feat["parts"]:
                if len(ring) < 3:
                    continue
                if feat["geom_type"] == "Polygon" and fill_a > 0:
                    ax.add_patch(
                        mpatches.Polygon(ring, closed=True, facecolor=layer_col, edgecolor="none", alpha=fill_a, zorder=3)
                    )
                ax.plot([p[0] for p in ring], [p[1] for p in ring], color=layer_col, linewidth=2.0, linestyle=lstyle, alpha=0.95, zorder=6 + idx)
        legend_handles.append(
            mlines.Line2D([], [], color=layer_col, linewidth=2.1, linestyle=lstyle, label=layer_label)
        )

    # 5. Game Drive Tracks (Fast Vectorized LineCollection)
    segments = track_data.get("segments")
    if segments is not None and len(segments) > 0:
        lc = LineCollection(
            segments,
            colors=track_color,
            linewidths=track_linewidth,
            alpha=track_alpha,
            zorder=9,
        )
        ax.add_collection(lc)

    clean_camp_short = re.sub(r"\s*(?:safari\s*)?camp\b", "", camp_name.strip(), flags=re.IGNORECASE).strip()
    if not clean_camp_short:
        clean_camp_short = camp_name.strip()
    legend_handles.insert(
        0,
        mlines.Line2D([], [], color=track_color, linewidth=2.0, label=f"{clean_camp_short} Game Tracks"),
    )

    # 6. Ranger Bases
    if ranger_features:
        rx, ry = [], []
        for feat in ranger_features:
            cen = get_feature_centroid(feat)
            if cen is not None:
                rx.append(cen[0])
                ry.append(cen[1])
                if label_ranger_posts and min_lon <= cen[0] <= max_lon and min_lat <= cen[1] <= max_lat:
                    ax.annotate(
                        str(feat["name"]),
                        xy=(cen[0], cen[1]),
                        xytext=(4, 3),
                        textcoords="offset points",
                        fontsize=7.2,
                        fontweight="bold",
                        color="#222222",
                        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="#B22222", alpha=0.82, lw=0.5),
                        zorder=13,
                    )
        if rx:
            ax.scatter(rx, ry, s=72, marker="^", c="#B22222", edgecolors="white", linewidths=0.9, zorder=12)
        legend_handles.insert(
            1,
            mlines.Line2D([], [], color="white", marker="^", markerfacecolor="#B22222", markeredgecolor="white", markersize=8.5, label=ranger_posts_label),
        )

    # 7. Scale Bar, North Arrow & Legend (Lower-Left matching Figures 10–14)
    draw_scale_bar(ax, min_lon, max_lon, min_lat, max_lat)
    draw_north_arrow(ax, x_frac=0.91, y_frac=0.11)

    leg = ax.legend(
        handles=legend_handles,
        loc="lower left",
        bbox_to_anchor=(0.025, 0.14),
        title="LEGEND",
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.95,
        fontsize=8.6,
        title_fontsize=10.2,
        borderpad=0.8,
        labelspacing=0.55,
    )
    leg.get_title().set_fontweight("bold")
    leg.set_zorder(22)

    # 8. Title (Matching Figures 10–14: `<CAMP NAME> GAME DRIVES TRACKS, <MONTH YEAR>`)
    tot_km = track_data.get("total_km", 0.0)
    n_veh = len(track_data.get("vehicles", []))
    subtitle = f"Total Distance Recorded: {tot_km:,.1f} km" + (f"   |   Vehicles Tracked: {n_veh}" if n_veh > 0 else "")
    ax.set_title(
        f"{camp_name.upper()} GAME DRIVES TRACKS, {report_period.upper()}\n{subtitle}",
        fontsize=12.0,
        fontweight="bold",
        color="#1F4E78",
        pad=12,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor("#222222")
        spine.set_linewidth(1.1)

    add_top_right_logo(ax, logo_bytes, logo_scale_pct=logo_scale_pct)
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def generate_game_drives_word_report(
    report_period: str,
    summary_df: pd.DataFrame,
    camp_maps: list[tuple[str, bytes]],
) -> bytes:
    """Generates a Word (.docx) Game Drive Tracks section with summary table and independent camp maps."""
    doc = Document()

    h = doc.add_heading("GAME DRIVE TRACKS", level=1)
    h.runs[0].font.color.rgb = RGBColor(0x1F, 0x4E, 0x78)

    tot_km = float(summary_df["Total Distance (km)"].sum())
    doc.add_paragraph(
        f"In {report_period}, tourist game drive tracks were monitored across {len(camp_maps)} lodge/camp fleets, "
        f"covering a combined distance of {tot_km:,.1f} km."
    )

    tbl = doc.add_table(rows=1, cols=len(summary_df.columns))
    tbl.style = "Table Grid"
    for i, col_name in enumerate(summary_df.columns):
        tbl.rows[0].cells[i].text = col_name
        for run in tbl.rows[0].cells[i].paragraphs[0].runs:
            run.bold = True

    for _, r in summary_df.iterrows():
        rc = tbl.add_row().cells
        for i, col_name in enumerate(summary_df.columns):
            val = r[col_name]
            rc[i].text = f"{val:,.1f}" if isinstance(val, float) else (f"{val:,}" if isinstance(val, int) else str(val))

    doc.add_paragraph()
    for idx, (camp_name, png_bytes) in enumerate(camp_maps, start=1):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(io.BytesIO(png_bytes), width=Inches(6.3))
        cap = doc.add_paragraph(f"Figure {idx}: {report_period} {camp_name} Game Drive Tracks")
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.runs[0].italic = True

    out = io.BytesIO()
    doc.save(out)
    out.seek(0)
    return out.getvalue()


# ==============================================================================
# 5. STREAMLIT PAGE UI
# ==============================================================================
st.title("🚙 Camp Game Drive Tracks Mapper (Multi-Camp Independent Maps)")
st.markdown(
    "Add each camp or lodge below—type the **Camp Name**, choose its **Track Color**, and upload its "
    "**EarthRanger Track CSV / Excel sheet**—alongside your **Mara Triangle / Conservancy Shapefiles** "
    "to generate an independent map for every camp."
)

# --- Shared Shapefiles & Logo Section ---
with st.expander("🗺️ Step 1: Upload Shared Boundary, Roads, Luggas & Ranger Bases Shapefiles (`.zip`)", expanded=True):
    sc1, sc2 = st.columns(2)
    with sc1:
        conservancy_zips = st.file_uploader(
            "Boundary Shapefiles (`.zip` — Mara Triangle / MMNR / Conservancies)",
            type=["zip"],
            accept_multiple_files=True,
            key="gdt_boundary_zips"
        )
        roads_zip = st.file_uploader(
            "Main Roads Shapefile (`.zip`)",
            type=["zip"],
            key="gdt_roads_zip"
        )
        logo_file = st.file_uploader(
            "Mara Conservancy Logo (PNG / JPG — Top-Right)",
            type=["png", "jpg", "jpeg"],
            key="gdt_logo_uploader"
        )
    with sc2:
        rivers_zips = st.file_uploader(
            "Luggas & Rivers Shapefiles (`.zip`)",
            type=["zip"],
            accept_multiple_files=True,
            key="gdt_rivers_zips"
        )
        ranger_posts_zip = st.file_uploader(
            "Ranger Bases / Posts Shapefile (`.zip`)",
            type=["zip"],
            key="gdt_ranger_zip"
        )

# --- Sidebar Controls ---
with st.sidebar:
    st.subheader("Map & Track Settings")
    report_period = st.text_input("Report Period", value="November 2026", key="gdt_report_period")
    basemap_provider = st.selectbox(
        "Background Map Layer",
        options=list(BASEMAP_PROVIDERS.keys()),
        index=0,
        key="gdt_basemap_provider"
    )
    zoom_level = st.slider("Map Detail (Zoom)", min_value=9, max_value=13, value=11, key="gdt_zoom_level")
    frame_to_boundary = st.checkbox(
        "Frame All Camp Maps to Boundary Shapefile Extent (Consistent Scale)",
        value=True,
        key="gdt_frame_boundary"
    )
    label_ranger_bases = st.checkbox("Label Ranger Bases on Map", value=True, key="gdt_label_bases")
    track_linewidth = st.slider("Track Line Thickness", min_value=0.3, max_value=2.5, value=0.85, step=0.05, key="gdt_line_width")
    track_alpha = st.slider("Track Line Opacity", min_value=0.2, max_value=1.0, value=0.78, step=0.05, key="gdt_line_alpha")
    logo_scale_pct = st.slider("Top-Right Logo Size (%)", min_value=25, max_value=100, value=60, step=5, key="gdt_logo_pct")

    st.divider()
    st.subheader("GPS Track Cleaning")
    exclude_junk = st.checkbox("Exclude EarthRanger `junk_status = True` points", value=True, key="gdt_exclude_junk")
    max_speed_kmhr = st.number_input(
        "Filter GPS Speed Spikes Above (km/h)",
        min_value=0.0,
        max_value=500.0,
        value=120.0,
        step=10.0,
        key="gdt_max_speed"
    )

# --- Step 2: Dynamic Multi-Camp Uploader Section ---
st.subheader("🏕️ Step 2: Add Camps & Upload Each Camp's Tracks (CSV / Excel)")

if "gdt_num_camps" not in st.session_state:
    st.session_state["gdt_num_camps"] = 5

DEFAULT_CAMP_PRESETS = [
    ("Angama Mara Safari Camp", "#7B3294"),
    ("Mara Engai", "#1B9E77"),
    ("Kilima Camp", "#5E3C99"),
    ("Lowis & Leakey", "#E67E73"),
    ("Kichwa Tembo", "#4DAC26"),
    ("Little Governors", "#1F78B4"),
    ("Mara Serena", "#D95F02"),
]

camp_entries = []
for i in range(st.session_state["gdt_num_camps"]):
    preset_name, preset_col = DEFAULT_CAMP_PRESETS[i % len(DEFAULT_CAMP_PRESETS)]
    with st.container(border=True):
        c_name, c_col, c_file = st.columns([2.2, 0.7, 2.5])
        with c_name:
            typed_camp_name = st.text_input(
                f"Camp {i + 1} Name",
                value="",
                placeholder=f"e.g., {preset_name}",
                key=f"gdt_camp_name_{i}",
            )
        with c_col:
            picked_color = st.color_picker(
                "Track Color",
                value=preset_col,
                key=f"gdt_camp_color_{i}",
            )
        with c_file:
            uploaded_track = st.file_uploader(
                f"Camp {i + 1} Tracks (CSV / Excel)",
                type=["csv", "xlsx", "xls"],
                key=f"gdt_camp_file_{i}",
            )

        selected_sheet = 0
        if uploaded_track is not None and uploaded_track.name.lower().endswith((".xlsx", ".xls")):
            try:
                xl = pd.ExcelFile(uploaded_track)
                if len(xl.sheet_names) > 1:
                    selected_sheet = st.selectbox(
                        f"Select Excel Sheet for Camp {i + 1}",
                        options=xl.sheet_names,
                        key=f"gdt_camp_sheet_{i}",
                    )
                else:
                    selected_sheet = xl.sheet_names[0]
            except Exception as e:
                st.warning(f"Could not inspect Excel sheets in {uploaded_track.name}: {e}")

        if uploaded_track is not None:
            effective_name = (
                typed_camp_name.strip()
                if typed_camp_name.strip()
                else os.path.splitext(uploaded_track.name)[0].replace("_", " ").title()
            )
            camp_entries.append({
                "index": i + 1,
                "camp_name": effective_name,
                "color": picked_color,
                "file": uploaded_track,
                "sheet_name": selected_sheet,
            })

b_add, b_rem, _ = st.columns([1.2, 1.3, 3.5])
with b_add:
    if st.button("➕ Add Another Camp", key="gdt_add_camp_btn"):
        st.session_state["gdt_num_camps"] += 1
        st.rerun()
with b_rem:
    if st.session_state["gdt_num_camps"] > 1 and st.button("➖ Remove Last Slot", key="gdt_rem_camp_btn"):
        st.session_state["gdt_num_camps"] -= 1
        st.rerun()

# --- Process Uploaded Camps & Generate Independent Maps ---
if len(camp_entries) > 0:
    st.divider()
    parsed_camps = []
    summary_rows = []

    for entry in camp_entries:
        try:
            tdata = parse_camp_tracks_file(
                entry["file"],
                sheet_name=entry["sheet_name"],
                exclude_junk=exclude_junk,
                max_speed_kmhr=max_speed_kmhr,
            )
            parsed_camps.append({**entry, "track_data": tdata})
            veh_str = ", ".join(tdata["vehicles"][:5]) + (f" (+{len(tdata['vehicles']) - 5} more)" if len(tdata["vehicles"]) > 5 else "")
            summary_rows.append({
                "Camp / Lodge": entry["camp_name"],
                "Source File": entry["file"].name,
                "Vehicles Tracked": len(tdata["vehicles"]),
                "Vehicle IDs": veh_str if veh_str else "N/A",
                "Valid Track Segments": tdata["segment_count"],
                "Total Distance (km)": tdata["total_km"],
            })
        except Exception as err:
            st.error(f"Error reading **{entry['camp_name']}** ({entry['file'].name}): {err}")

    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        k1, k2, k3 = st.columns(3)
        k1.metric("Camps / Lodges Loaded", f"{len(parsed_camps)}")
        k2.metric("Combined Distance Covered", f"{summary_df['Total Distance (km)'].sum():,.1f} km")
        k3.metric("Total Valid Track Segments", f"{summary_df['Valid Track Segments'].sum():,}")

        st.dataframe(summary_df, use_container_width=True, hide_index=True)

    # Load Shared Shapefiles
    conservancies_loaded = []
    if conservancy_zips:
        for idx, zfile in enumerate(conservancy_zips):
            lbl = os.path.splitext(zfile.name)[0].replace("_", " ").strip().title()
            col = CONSERVANCY_PALETTE[idx % len(CONSERVANCY_PALETTE)]
            try:
                feats = load_shapefile_zip(zfile, fallback_name=lbl)
                conservancies_loaded.append((lbl, feats, col))
            except Exception as e:
                st.warning(f"Could not read {zfile.name}: {e}")

    roads_features = []
    if roads_zip is not None:
        try:
            roads_features = load_shapefile_zip(roads_zip, fallback_name="Main Roads")
        except Exception as e:
            st.warning(f"Could not read Roads shapefile: {e}")

    rivers_features = []
    if rivers_zips:
        for rzip in rivers_zips:
            try:
                rivers_features.extend(load_shapefile_zip(rzip, fallback_name="Luggas"))
            except Exception as e:
                st.warning(f"Could not read Rivers shapefile ({rzip.name}): {e}")

    ranger_features = []
    if ranger_posts_zip is not None:
        try:
            ranger_features = load_shapefile_zip(ranger_posts_zip, fallback_name="Ranger Bases")
        except Exception as e:
            st.warning(f"Could not read Ranger Bases shapefile: {e}")

    logo_bytes = None
    if logo_file is not None:
        try:
            raw_logo = logo_file.getvalue()
            Image.open(io.BytesIO(raw_logo)).verify()
            logo_bytes = raw_logo
        except Exception as e:
            st.warning(f"Could not read logo: {e}")

    safe_period = report_period.replace(" ", "_")

    if st.button(f"🗺️ Generate {len(parsed_camps)} Independent Camp Track Map(s)", type="primary", key="gdt_generate_all_btn"):
        generated_maps = []
        prog = st.progress(0, text="Rendering camp track maps...")
        for idx, item in enumerate(parsed_camps):
            cname = item["camp_name"]
            prog.progress(idx / max(len(parsed_camps), 1), text=f"Rendering map for {cname}...")
            png_bytes = render_single_camp_tracks_map(
                camp_name=cname,
                report_period=report_period,
                track_data=item["track_data"],
                track_color=item["color"],
                track_linewidth=track_linewidth,
                track_alpha=track_alpha,
                frame_to_boundary=frame_to_boundary,
                basemap_provider=basemap_provider,
                conservancies=conservancies_loaded,
                rivers_features=rivers_features,
                roads_features=roads_features,
                ranger_features=ranger_features,
                label_ranger_posts=label_ranger_bases,
                logo_bytes=logo_bytes,
                zoom_level=zoom_level,
                logo_scale_pct=logo_scale_pct,
            )
            generated_maps.append((cname, png_bytes))
        prog.progress(1.0, text="All camp maps generated!")
        st.session_state["gdt_generated_maps"] = generated_maps
        st.session_state["gdt_summary_df"] = summary_df
        st.session_state["gdt_saved_period"] = safe_period

    if "gdt_generated_maps" in st.session_state and len(st.session_state["gdt_generated_maps"]) > 0:
        gen_maps = st.session_state["gdt_generated_maps"]
        saved_sum_df = st.session_state["gdt_summary_df"]
        saved_per = st.session_state.get("gdt_saved_period", safe_period)

        # Master ZIP Download
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(f"Game_Drive_Tracks_Summary_{saved_per}.csv", saved_sum_df.to_csv(index=False))
            for cname, png_b in gen_maps:
                safe_c = re.sub(r"[^A-Za-z0-9_-]+", "_", cname).strip("_")
                zf.writestr(f"{safe_c}_Game_Tracks_{saved_per}.png", png_b)
            if HAS_DOCX:
                docx_b = generate_game_drives_word_report(
                    report_period=report_period,
                    summary_df=saved_sum_df,
                    camp_maps=gen_maps,
                )
                zf.writestr(f"Game_Drive_Tracks_Report_{saved_per}.docx", docx_b)
        zip_buf.seek(0)

        st.download_button(
            label=f"📦 Download All {len(gen_maps)} Camp Maps + Summary Table + Word Report (.ZIP)",
            data=zip_buf.getvalue(),
            file_name=f"Mara_Triangle_Game_Drive_Tracks_{saved_per}.zip",
            mime="application/zip",
            key="gdt_dl_all_zip",
        )

        st.divider()
        st.subheader("🖼️ Generated Independent Camp Maps")
        for idx, (cname, png_b) in enumerate(gen_maps):
            safe_c = re.sub(r"[^A-Za-z0-9_-]+", "_", cname).strip("_")
            st.markdown(f"#### {idx + 1}. {cname} — Game Drive Tracks ({report_period})")
            st.image(png_b, caption=f"{cname} Game Drives Tracks, {report_period}", use_container_width=True)
            st.download_button(
                label=f"📥 Download {cname} Map (.PNG)",
                data=png_b,
                file_name=f"{safe_c}_Game_Tracks_{saved_per}.png",
                mime="image/png",
                key=f"gdt_dl_single_{idx}_{safe_c}",
            )
else:
    st.info("👆 Type a **Camp Name** and upload one or more **Camp Track CSV / Excel files** above to generate independent maps.")
