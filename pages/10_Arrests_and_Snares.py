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
# 2. BASEMAP TILE STITCHER & CARTOGRAPHIC ELEMENTS (COMPASS, SCALE BAR, LOGO)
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


def fetch_basemap_tiles(min_lon: float, min_lat: float, max_lon: float, max_lat: float, zoom: int = 11, provider_label: str = "Esri World Topographic (Bright Relief & Labels)"):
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

    url_templates = BASEMAP_PROVIDERS.get(provider_label, BASEMAP_PROVIDERS["Esri World Topographic (Bright Relief & Labels)"])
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


def draw_compass_and_bearing(ax, x_frac=0.055, y_frac=0.895):
    ax_inset = ax.inset_axes([x_frac - 0.045, y_frac - 0.065, 0.09, 0.13], transform=ax.transAxes)
    ax_inset.set_xlim(-1.45, 1.45)
    ax_inset.set_ylim(-1.45, 1.45)
    ax_inset.set_aspect("equal")
    ax_inset.axis("off")

    bg = mpatches.Circle((0, 0), 1.32, facecolor="white", edgecolor="#1F4E78", linewidth=1.3, alpha=0.92, zorder=1)
    ax_inset.add_patch(bg)

    for deg in range(0, 360, 30):
        rad = math.radians(90 - deg)
        r_in = 0.88 if deg % 90 == 0 else 0.96
        r_out = 1.08
        ax_inset.plot(
            [r_in * math.cos(rad), r_out * math.cos(rad)],
            [r_in * math.sin(rad), r_out * math.sin(rad)],
            color="#1F4E78",
            linewidth=1.2 if deg % 90 == 0 else 0.7,
            zorder=2
        )

    north_poly = mpatches.Polygon([[0, 0.85], [-0.20, 0], [0, 0.14]], closed=True, facecolor="#1F4E78", edgecolor="#1F4E78", zorder=3)
    north_poly_r = mpatches.Polygon([[0, 0.85], [0.20, 0], [0, 0.14]], closed=True, facecolor="#4A90E2", edgecolor="#1F4E78", zorder=3)
    south_poly = mpatches.Polygon([[0, -0.85], [-0.20, 0], [0.20, 0]], closed=True, facecolor="white", edgecolor="#1F4E78", linewidth=0.9, zorder=3)
    ax_inset.add_patch(north_poly)
    ax_inset.add_patch(north_poly_r)
    ax_inset.add_patch(south_poly)

    ax_inset.text(0, 1.16, "N (000°)", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1F4E78", zorder=4)
    ax_inset.text(1.14, 0, "090°", ha="left", va="center", fontsize=6.2, fontweight="bold", color="#333333", zorder=4)
    ax_inset.text(0, -1.16, "180°", ha="center", va="top", fontsize=6.2, fontweight="bold", color="#333333", zorder=4)
    ax_inset.text(-1.14, 0, "270°", ha="right", va="center", fontsize=6.2, fontweight="bold", color="#333333", zorder=4)


def draw_scale_bar(ax, min_lon, max_lon, min_lat, max_lat):
    mid_lat = (min_lat + max_lat) / 2.0
    km_per_deg_lon = 111.32 * math.cos(math.radians(mid_lat))
    map_width_km = (max_lon - min_lon) * km_per_deg_lon

    target_km = map_width_km * 0.22
    nice_steps = [1, 2, 5, 10, 15, 20, 25, 30, 50]
    scale_km = min(nice_steps, key=lambda s: abs(s - target_km))
    bar_deg = scale_km / max(km_per_deg_lon, 1e-6)

    x0 = min_lon + (max_lon - min_lon) * 0.035
    y0 = min_lat + (max_lat - min_lat) * 0.055
    h = (max_lat - min_lat) * 0.011

    pad_x = (max_lon - min_lon) * 0.012
    pad_y = (max_lat - min_lat) * 0.014
    box = mpatches.FancyBboxPatch(
        (x0 - pad_x, y0 - pad_y),
        bar_deg + 2 * pad_x,
        h + 2.8 * pad_y,
        boxstyle="round,pad=0.002",
        facecolor="white",
        edgecolor="#444444",
        linewidth=0.8,
        alpha=0.92,
        zorder=18
    )
    ax.add_patch(box)

    half = bar_deg / 2.0
    ax.add_patch(mpatches.Rectangle((x0, y0), half, h, facecolor="#111111", edgecolor="#111111", linewidth=0.8, zorder=19))
    ax.add_patch(mpatches.Rectangle((x0 + half, y0), half, h, facecolor="white", edgecolor="#111111", linewidth=0.8, zorder=19))

    ax.text(x0, y0 + h * 1.45, "0", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#111111", zorder=20)
    ax.text(x0 + half, y0 + h * 1.45, f"{scale_km / 2:g}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#111111", zorder=20)
    ax.text(x0 + bar_deg, y0 + h * 1.45, f"{scale_km:g} km", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#111111", zorder=20)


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
# 3. PARSE ARRESTS & SNARES DATA (EARTH-RANGER EXPORT)
# ==============================================================================
STATION_COLORS = {
    "Ngiro-Are": "#1B9E77",
    "Iseiya": "#2B2D83",
    "Serena": "#D95F02",
    "Other / Unspecified": "#7570B3",
}


def normalize_station_name(row) -> str:
    for col in ["Station", "Reported_By"]:
        val = str(row.get(col, "")).strip()
        if not val or val.lower() in ("nan", "none", "null"):
            continue
        low = val.lower().replace("-", " ").replace("_", " ")
        if "ngiro" in low:
            return "Ngiro-Are"
        if "iseiya" in low:
            return "Iseiya"
        if "serena" in low:
            return "Serena"
        if "training" in low:
            return "Training One"
        return val.title()
    return "Other / Unspecified"


def parse_arrests_and_snares_dataframe(
    df: pd.DataFrame,
    exclude_training: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Parses EarthRanger Export containing `Arrest` (`arrest_rep`) and
    `Snares & Traps` (`snares_traps` / `snare_fr`) rows.
    Returns (arrests_df, snares_df, audit_notes).
    """
    work = df.copy()
    work.columns = [str(c).strip() for c in work.columns]
    audit_notes = []

    if "Latitude" not in work.columns or "Longitude" not in work.columns:
        raise ValueError("Uploaded file must contain 'Latitude' and 'Longitude' columns.")

    work["Lat"] = pd.to_numeric(work["Latitude"], errors="coerce")
    work["Lon"] = pd.to_numeric(work["Longitude"], errors="coerce")
    work["Station_Clean"] = work.apply(normalize_station_name, axis=1)

    if exclude_training:
        train_mask = work["Station_Clean"].str.lower() == "training one"
        n_train = int(train_mask.sum())
        if n_train > 0:
            audit_notes.append(f"Excluded `{n_train}` test/training event(s) logged under `Training One`.")
            work = work[~train_mask].copy()

    # Identify Arrest vs Snares & Traps rows
    rtype = work["Report_Type"].fillna("").astype(str).str.strip().str.lower() if "Report_Type" in work.columns else pd.Series([""] * len(work))
    rinternal = work["Report_Type_Internal_Value"].fillna("").astype(str).str.strip().str.lower() if "Report_Type_Internal_Value" in work.columns else pd.Series([""] * len(work))

    is_arrest = rtype.str.contains("arrest") | rinternal.str.contains("arrest")
    is_snare = rtype.str.contains("snare|trap") | rinternal.str.contains("snare|trap")

    # 1. Arrests DataFrame
    arr = work[is_arrest].copy()
    arr["Arrested_Count"] = pd.to_numeric(arr.get("Number_of_People_Arrested", 1), errors="coerce").fillna(1).astype(int)
    arr["Escaped_Count"] = pd.to_numeric(arr.get("Escaped_(Number)", 0), errors="coerce").fillna(0).astype(int)
    arr["Reason_Clean"] = arr["Reason_for_Arrest"].fillna("Poaching / Trespass").astype(str).str.strip() if "Reason_for_Arrest" in arr.columns else "Poaching / Trespass"
    arr["Sector_Clean"] = arr["Sector"].fillna("").astype(str).str.strip() if "Sector" in arr.columns else ""
    arr["Date_Str"] = arr["Reported_At_(GMT+0:0)"].fillna("").astype(str).str.strip() if "Reported_At_(GMT+0:0)" in arr.columns else ""

    # 2. Snares & Traps DataFrame
    sn = work[is_snare].copy()

    def _compute_snare_qty(r):
        v1 = pd.to_numeric(r.get("Total_number_of_snares/traps"), errors="coerce")
        if pd.notna(v1) and v1 > 0:
            return int(v1)
        v2 = pd.to_numeric(r.get("Number_of_Snares_Found"), errors="coerce")
        if pd.notna(v2) and v2 > 0:
            return int(v2)
        return 1

    sn["Snare_Count"] = sn.apply(_compute_snare_qty, axis=1)

    # Snare Type (Wire snare, Cable snare, Rope snare)
    def _clean_snare_type(r):
        t1 = str(r.get("Type", "")).strip()
        if t1 and t1.lower() not in ("nan", "none", "null"):
            return t1.title()
        t2 = str(r.get("Type_of_Mechanism", "")).strip()
        if t2 and t2.lower() not in ("nan", "none", "null"):
            return t2.title()
        return "Wire Snare"

    sn["Snare_Type"] = sn.apply(_clean_snare_type, axis=1)
    sn["Snare_Status"] = sn["Status"].fillna("Set").astype(str).str.strip().str.title() if "Status" in sn.columns else "Set"
    sn["Species_Caught"] = sn["Species_caught"].fillna("None").astype(str).str.strip() if "Species_caught" in sn.columns else "None"
    sn["Date_Str"] = sn["Reported_At_(GMT+0:0)"].fillna("").astype(str).str.strip() if "Reported_At_(GMT+0:0)" in sn.columns else ""

    blank_sn_mask = (
        pd.to_numeric(sn.get("Total_number_of_snares/traps"), errors="coerce").isna()
        & pd.to_numeric(sn.get("Number_of_Snares_Found"), errors="coerce").isna()
    )
    if int(blank_sn_mask.sum()) > 0:
        audit_notes.append(
            f"`{int(blank_sn_mask.sum())}` snare record(s) had blank count fields and defaulted to `1` snare per field comment."
        )

    return arr.reset_index(drop=True), sn.reset_index(drop=True), audit_notes


def build_station_breakdown_table(arrests_df: pd.DataFrame, snares_df: pd.DataFrame) -> pd.DataFrame:
    """Builds the station comparison table highlighting Ngiro-Are, Iseiya, and Serena."""
    core_stations = ["Ngiro-Are", "Iseiya", "Serena"]
    extra_stations = sorted(
        set(arrests_df["Station_Clean"].unique()).union(set(snares_df["Station_Clean"].unique())) - set(core_stations)
    )
    all_stations = core_stations + extra_stations

    rows = []
    for st_name in all_stations:
        a_sub = arrests_df[arrests_df["Station_Clean"] == st_name]
        s_sub = snares_df[snares_df["Station_Clean"] == st_name]
        rows.append({
            "Station": st_name,
            "Arrest Incidents": int(len(a_sub)),
            "Total Arrests Made": int(a_sub["Arrested_Count"].sum()),
            "Suspects Escaped": int(a_sub["Escaped_Count"].sum()),
            "Snare Incidents": int(len(s_sub)),
            "Total Snares Collected": int(s_sub["Snare_Count"].sum()),
        })

    tbl = pd.DataFrame(rows)
    return tbl


# ==============================================================================
# 4. CARTOGRAPHIC MAP RENDERERS (ARREST LOCATIONS MAP & SNARES LOCATIONS MAP)
# ==============================================================================
CONSERVANCY_PALETTE = ["#D62728", "#1E8449", "#2874A6", "#8E44AD", "#16A085"]


def render_security_event_map(
    map_title: str,
    report_period: str,
    points_df: pd.DataFrame,
    count_col: str,
    event_unit_label: str,
    mode: str,  # "arrests" or "snares"
    color_by_station: bool = True,
    scale_by_count: bool = True,
    basemap_provider: str = "Esri World Topographic (Bright Relief & Labels)",
    conservancies: list = None,
    rivers_features: list = None,
    rivers_label: str = "Luggas / Rivers",
    roads_features: list = None,
    roads_label: str = "Main Roads",
    ranger_features: list = None,
    ranger_posts_label: str = "Ranger Bases",
    label_ranger_posts: bool = True,
    logo_bytes=None,
    zoom_level: int = 10,
    logo_scale_pct: int = 60,
    area_fill_alpha: float = 0.08,
) -> bytes:
    """
    Renders a publication-grade Mara Conservancy security map for either:
      - Arrest Locations (Figure 6 style)
      - Snares & Traps Locations (Figure 9 style)
    with shapefile overlays (Boundary, Roads, Luggas, Ranger Bases), North Arrow, Scale Bar & Logo.
    """
    conservancies = conservancies or []
    rivers_features = rivers_features or []
    roads_features = roads_features or []
    ranger_features = ranger_features or []

    valid_pts = points_df.dropna(subset=["Lat", "Lon"]).copy()

    # Bounding box framed cleanly around Mara Triangle / conservancy boundaries + incident points
    bounds_list = []
    for _, c_feats, _ in conservancies:
        b = get_features_bounds(c_feats)
        if b is not None:
            bounds_list.append(b)
    if len(valid_pts) > 0:
        bounds_list.append((
            float(valid_pts["Lon"].min()),
            float(valid_pts["Lat"].min()),
            float(valid_pts["Lon"].max()),
            float(valid_pts["Lat"].max()),
        ))

    if bounds_list:
        min_lon = min(b[0] for b in bounds_list)
        min_lat = min(b[1] for b in bounds_list)
        max_lon = max(b[2] for b in bounds_list)
        max_lat = max(b[3] for b in bounds_list)
    else:
        min_lon, min_lat, max_lon, max_lat = 34.65, -1.85, 35.15, -1.20

    lon_span = max(max_lon - min_lon, 0.08)
    lat_span = max(max_lat - min_lat, 0.08)
    min_lon -= lon_span * 0.06
    max_lon += lon_span * 0.14
    min_lat -= lat_span * 0.09
    max_lat += lat_span * 0.08

    fig_w, fig_h = 13.5, 9.6
    target_aspect = fig_w / fig_h
    mid_lat_rad = math.radians((min_lat + max_lat) / 2.0)
    cos_lat = max(math.cos(mid_lat_rad), 0.1)

    cur_lon_span = max_lon - min_lon
    cur_lat_span = max_lat - min_lat
    if (cur_lon_span * cos_lat / cur_lat_span) < target_aspect:
        desired_lon = (cur_lat_span * target_aspect) / cos_lat
        extra = desired_lon - cur_lon_span
        min_lon -= extra * 0.15
        max_lon += extra * 0.85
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
    ax.imshow(basemap_img, extent=extent, aspect="auto", alpha=0.84, zorder=1)
    ax.set_xlim(min_lon, max_lon)
    ax.set_ylim(min_lat, max_lat)
    ax.set_aspect(1.0 / cos_lat, adjustable="box")

    legend_handles = []

    # 2. Conservancy / Park Boundaries
    fill_a = min(max(area_fill_alpha, 0.0), 0.35)
    for idx, (layer_label, c_feats, layer_col) in enumerate(conservancies):
        if not c_feats:
            continue
        lstyle = "-" if idx == 0 else "--"
        for feat in c_feats:
            for ring in feat["parts"]:
                if len(ring) < 3:
                    continue
                xs = [p[0] for p in ring]
                ys = [p[1] for p in ring]
                if feat["geom_type"] == "Polygon" and fill_a > 0:
                    ax.add_patch(
                        mpatches.Polygon(ring, closed=True, facecolor=layer_col, edgecolor="none", alpha=fill_a, zorder=3)
                    )
                ax.plot(xs, ys, color=layer_col, linewidth=2.1, linestyle=lstyle, alpha=0.95, zorder=5 + idx)
        legend_handles.append(
            mpatches.Patch(
                facecolor=layer_col if fill_a > 0 else "none",
                edgecolor=layer_col,
                alpha=min(fill_a + 0.25, 0.7) if fill_a > 0 else 1.0,
                linewidth=2.0,
                linestyle=lstyle,
                label=layer_label
            )
        )

    # 3. Luggas / Rivers
    if rivers_features:
        for feat in rivers_features:
            for ring in feat["parts"]:
                ax.plot([p[0] for p in ring], [p[1] for p in ring], color="#3B82F6", linewidth=1.15, alpha=0.82, zorder=6)
        legend_handles.append(mlines.Line2D([], [], color="#3B82F6", linewidth=1.7, label=rivers_label))

    # 4. Main Roads
    if roads_features:
        for feat in roads_features:
            for ring in feat["parts"]:
                ax.plot([p[0] for p in ring], [p[1] for p in ring], color="#D97706", linewidth=1.25, alpha=0.82, zorder=7)
        legend_handles.append(mlines.Line2D([], [], color="#D97706", linewidth=1.8, label=roads_label))

    # 5. Ranger Bases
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
                        fontsize=7.0,
                        fontweight="bold",
                        color="#4A148C",
                        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#7B1FA2", alpha=0.85, lw=0.6),
                        zorder=12
                    )
        if rx:
            ax.scatter(rx, ry, s=75, marker="^", c="#7B1FA2", edgecolors="white", linewidths=1.0, zorder=11)
        legend_handles.append(
            mlines.Line2D([], [], color="white", marker="^", markerfacecolor="#7B1FA2", markeredgecolor="white", markersize=8.5, label=ranger_posts_label)
        )

    # 6. Plot Arrests or Snares Points
    if len(valid_pts) > 0:
        default_col = "#1B9E77" if mode == "arrests" else "#E65100"
        marker_shape = "o" if mode == "arrests" else "s"

        if color_by_station:
            stations_present = [s for s in ["Ngiro-Are", "Iseiya", "Serena"] if s in valid_pts["Station_Clean"].values]
            others = sorted(set(valid_pts["Station_Clean"].unique()) - set(stations_present))
            for st_name in stations_present + others:
                sub = valid_pts[valid_pts["Station_Clean"] == st_name]
                col = STATION_COLORS.get(st_name, default_col)
                sizes = (
                    np.clip(55 + sub[count_col].astype(float) * 24, 65, 360)
                    if scale_by_count
                    else np.full(len(sub), 85.0)
                )
                ax.scatter(
                    sub["Lon"], sub["Lat"],
                    s=sizes, marker=marker_shape, c=col,
                    edgecolors="white", linewidths=1.1, alpha=0.92, zorder=15
                )
                tot_st_val = int(sub[count_col].sum())
                legend_handles.append(
                    mlines.Line2D(
                        [], [],
                        color="white",
                        marker=marker_shape,
                        markerfacecolor=col,
                        markeredgecolor="white",
                        markersize=8.5,
                        label=f"{st_name} ({tot_st_val:,} {event_unit_label})"
                    )
                )
        else:
            sizes = (
                np.clip(55 + valid_pts[count_col].astype(float) * 24, 65, 360)
                if scale_by_count
                else np.full(len(valid_pts), 85.0)
            )
            ax.scatter(
                valid_pts["Lon"], valid_pts["Lat"],
                s=sizes, marker=marker_shape, c=default_col,
                edgecolors="white", linewidths=1.1, alpha=0.92, zorder=15
            )
            tot_val = int(valid_pts[count_col].sum())
            legend_handles.append(
                mlines.Line2D(
                    [], [],
                    color="white",
                    marker=marker_shape,
                    markerfacecolor=default_col,
                    markeredgecolor="white",
                    markersize=8.5,
                    label=f"{event_unit_label.title()} ({tot_val:,})"
                )
            )

    draw_compass_and_bearing(ax, x_frac=0.055, y_frac=0.895)
    draw_scale_bar(ax, min_lon, max_lon, min_lat, max_lat)

    leg = ax.legend(
        handles=legend_handles,
        loc="lower right",
        title="LEGEND",
        frameon=True,
        facecolor="white",
        edgecolor="#1F4E78",
        framealpha=0.95,
        fontsize=8.2,
        title_fontsize=9.0,
    )
    leg.get_title().set_fontweight("bold")
    leg.set_zorder(22)

    tot_events = len(valid_pts)
    tot_units = int(valid_pts[count_col].sum()) if len(valid_pts) > 0 else 0
    ax.set_title(
        f"{map_title.upper()} — {report_period.upper()}\n"
        f"Total {event_unit_label.title()}: {tot_units:,}   |   Recorded Incidents: {tot_events:,}",
        fontsize=11.5,
        fontweight="bold",
        color="#1F4E78",
        pad=12,
    )
    ax.set_xlabel("Longitude (°E)", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Latitude (°S)", fontsize=9.8, fontweight="bold")
    ax.tick_params(axis="both", labelsize=8.8)
    ax.grid(True, linestyle=":", linewidth=0.55, color="#555555", alpha=0.45, zorder=2)

    add_top_right_logo(ax, logo_bytes, logo_scale_pct=logo_scale_pct)
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def render_station_breakdown_charts(station_df: pd.DataFrame, report_period: str) -> bytes:
    """Renders side-by-side Station Breakdown Charts (Arrests per Station & Snares per Station)."""
    focus_df = station_df[station_df["Station"].isin(["Ngiro-Are", "Iseiya", "Serena"])].copy()
    if len(focus_df) == 0:
        focus_df = station_df.copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=220)
    fig.patch.set_facecolor("white")

    cols = [STATION_COLORS.get(s, "#1F4E78") for s in focus_df["Station"]]

    # Panel 1: Arrests Made per Station
    b1 = ax1.bar(focus_df["Station"], focus_df["Total Arrests Made"], color=cols, width=0.5, edgecolor="#1B2631", lw=0.7, zorder=3)
    max1 = max(float(focus_df["Total Arrests Made"].max()), 5.0)
    ax1.set_ylim(0, max1 * 1.24)
    ax1.grid(axis="y", linestyle="--", alpha=0.45, zorder=1)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for bar, (_, r) in zip(b1, focus_df.iterrows()):
        v = int(r["Total Arrests Made"])
        inc = int(r["Arrest Incidents"])
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + max1 * 0.025,
            f"{v:,} arrested\n({inc} incidents)",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1F4E78"
        )
    ax1.set_title(f"{report_period} — Arrests Per Station", fontsize=10.8, fontweight="bold", color="#1F4E78", pad=10)
    ax1.set_ylabel("Number of People Arrested", fontsize=9.2, fontweight="bold")

    # Panel 2: Snares Collected per Station
    b2 = ax2.bar(focus_df["Station"], focus_df["Total Snares Collected"], color=cols, width=0.5, edgecolor="#1B2631", lw=0.7, zorder=3)
    max2 = max(float(focus_df["Total Snares Collected"].max()), 5.0)
    ax2.set_ylim(0, max2 * 1.24)
    ax2.grid(axis="y", linestyle="--", alpha=0.45, zorder=1)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for bar, (_, r) in zip(b2, focus_df.iterrows()):
        v = int(r["Total Snares Collected"])
        inc = int(r["Snare Incidents"])
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + max2 * 0.025,
            f"{v:,} snares\n({inc} incidents)",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1F4E78"
        )
    ax2.set_title(f"{report_period} — Snares Collected Per Station", fontsize=10.8, fontweight="bold", color="#1F4E78", pad=10)
    ax2.set_ylabel("Number of Snares Collected", fontsize=9.2, fontweight="bold")

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def generate_security_word_report(
    report_period: str,
    station_df: pd.DataFrame,
    arrests_df: pd.DataFrame,
    snares_df: pd.DataFrame,
    arrests_map_png: bytes,
    snares_map_png: bytes,
    station_charts_png: bytes,
) -> bytes:
    """Generates a Word (.docx) Illegal Human Activity section matching the Monthly Report."""
    doc = Document()

    h = doc.add_heading("Illegal Human Activity (Arrests & Snares)", level=1)
    h.runs[0].font.color.rgb = RGBColor(0x1F, 0x4E, 0x78)

    tot_arr = int(arrests_df["Arrested_Count"].sum())
    tot_esc = int(arrests_df["Escaped_Count"].sum())
    tot_sn = int(snares_df["Snare_Count"].sum())

    def _st_val(st_name, col):
        sub = station_df[station_df["Station"] == st_name]
        return int(sub[col].iloc[0]) if len(sub) > 0 else 0

    p1 = doc.add_paragraph(
        f"There was a total of {tot_arr:,} people arrested in {report_period} (with {tot_esc:,} suspects escaping). "
        f"Iseiya Team arrested {_st_val('Iseiya', 'Total Arrests Made'):,} poachers, "
        f"Ngiro-Are Team arrested {_st_val('Ngiro-Are', 'Total Arrests Made'):,} poachers, "
        f"and Serena Station recorded {_st_val('Serena', 'Total Arrests Made'):,} arrests."
    )

    pic1 = doc.add_paragraph()
    pic1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pic1.add_run().add_picture(io.BytesIO(arrests_map_png), width=Inches(6.2))
    c1 = doc.add_paragraph(f"Figure: {report_period} Arrest Locations Map")
    c1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    c1.runs[0].italic = True

    p2 = doc.add_paragraph(
        f"The total number of snares collected in {report_period} was {tot_sn:,}. "
        f"Ngiro-Are Team collected {_st_val('Ngiro-Are', 'Total Snares Collected'):,} snares, "
        f"Iseiya Team collected {_st_val('Iseiya', 'Total Snares Collected'):,} snares, "
        f"and Serena Station collected {_st_val('Serena', 'Total Snares Collected'):,} snares."
    )

    pic2 = doc.add_paragraph()
    pic2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pic2.add_run().add_picture(io.BytesIO(snares_map_png), width=Inches(6.2))
    c2 = doc.add_paragraph(f"Figure: {report_period} Snares & Traps Locations Map")
    c2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    c2.runs[0].italic = True

    h2 = doc.add_heading("Station-by-Station Breakdown (Ngiro-Are, Iseiya & Serena)", level=2)
    h2.runs[0].font.color.rgb = RGBColor(0x1F, 0x4E, 0x78)

    tbl = doc.add_table(rows=1, cols=6)
    tbl.style = "Table Grid"
    headers = list(station_df.columns)
    for i, col_name in enumerate(headers):
        tbl.rows[0].cells[i].text = col_name
        for run in tbl.rows[0].cells[i].paragraphs[0].runs:
            run.bold = True

    for _, r in station_df.iterrows():
        rc = tbl.add_row().cells
        for i, col_name in enumerate(headers):
            val = r[col_name]
            rc[i].text = f"{val:,}" if isinstance(val, (int, np.integer)) else str(val)

    tot_rc = tbl.add_row().cells
    tot_rc[0].text = "TOTAL"
    tot_rc[1].text = f"{int(station_df['Arrest Incidents'].sum()):,}"
    tot_rc[2].text = f"{int(station_df['Total Arrests Made'].sum()):,}"
    tot_rc[3].text = f"{int(station_df['Suspects Escaped'].sum()):,}"
    tot_rc[4].text = f"{int(station_df['Snare Incidents'].sum()):,}"
    tot_rc[5].text = f"{int(station_df['Total Snares Collected'].sum()):,}"
    for cell in tot_rc:
        for run in cell.paragraphs[0].runs:
            run.bold = True

    doc.add_paragraph()
    pic3 = doc.add_paragraph()
    pic3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pic3.add_run().add_picture(io.BytesIO(station_charts_png), width=Inches(6.2))

    out = io.BytesIO()
    doc.save(out)
    out.seek(0)
    return out.getvalue()


# ==============================================================================
# 5. STREAMLIT PAGE UI
# ==============================================================================
st.title("🚨 Arrests, Snares & Traps Mapping & Station Breakdown")
st.markdown(
    "Upload your EarthRanger **Arrests & Snares Export** along with your **Mara Triangle / Conservancy Shapefiles** "
    "to generate **Arrest Locations Maps**, **Snares & Traps Maps**, and the **Ngiro-Are, Iseiya & Serena Station Breakdown**."
)

col1, col2 = st.columns(2)
with col1:
    events_file = st.file_uploader(
        "1️⃣ Upload Arrests & Snares Export (`Event Export YYYY-MM-DD.csv` / `.xlsx`)",
        type=["csv", "xlsx", "xls"],
        key="arrest_snare_events_uploader"
    )
    conservancy_zips = st.file_uploader(
        "2️⃣ Upload Boundary Shapefiles (`.zip` — Mara Triangle / MMNR / Conservancies)",
        type=["zip"],
        accept_multiple_files=True,
        key="arrest_snare_boundary_zips"
    )
    logo_file = st.file_uploader(
        "3️⃣ Upload Mara Conservancy Logo (PNG / JPG — Top-Right)",
        type=["png", "jpg", "jpeg"],
        key="arrest_snare_logo_uploader"
    )

with col2:
    roads_zip = st.file_uploader(
        "4️⃣ Upload Main Roads Shapefile (`.zip`)",
        type=["zip"],
        key="arrest_snare_roads_zip"
    )
    rivers_zips = st.file_uploader(
        "5️⃣ Upload Luggas & Rivers Shapefiles (`.zip`)",
        type=["zip"],
        accept_multiple_files=True,
        key="arrest_snare_rivers_zips"
    )
    ranger_posts_zip = st.file_uploader(
        "6️⃣ Upload Ranger Bases / Stations Shapefile (`.zip`)",
        type=["zip"],
        key="arrest_snare_ranger_zip"
    )

with st.sidebar:
    st.subheader("Map & Report Options")
    report_period = st.text_input("Report Period", value="November 2026", key="as_report_period")
    basemap_provider = st.selectbox(
        "Background Map Layer",
        options=list(BASEMAP_PROVIDERS.keys()),
        index=0,
        key="as_basemap_provider"
    )
    zoom_level = st.slider("Map Detail (Zoom)", min_value=9, max_value=13, value=10, key="as_zoom_level")
    exclude_training = st.checkbox(
        "Exclude 'Training One' Test Events (Recommended)",
        value=True,
        key="as_exclude_training"
    )
    color_by_station = st.checkbox(
        "Color Map Points by Station (Ngiro-Are, Iseiya, Serena)",
        value=True,
        key="as_color_by_station"
    )
    scale_by_count = st.checkbox(
        "Scale Marker Size by Number Arrested / Snares Found",
        value=True,
        key="as_scale_by_count"
    )
    label_ranger_bases = st.checkbox("Label Ranger Bases on Map", value=True, key="as_label_bases")
    logo_scale_pct = st.slider("Top-Right Logo Size (%)", min_value=25, max_value=100, value=60, step=5, key="as_logo_pct")

if events_file is not None:
    if events_file.name.lower().endswith((".xlsx", ".xls")):
        raw_df = pd.read_excel(events_file)
    else:
        raw_df = pd.read_csv(events_file)

    try:
        arrests_df, snares_df, audit_notes = parse_arrests_and_snares_dataframe(
            raw_df, exclude_training=exclude_training
        )
    except ValueError as err:
        st.error(str(err))
        st.stop()

    if audit_notes:
        with st.expander(f"ℹ️ Data Quality & Cleaning Notes ({len(audit_notes)})", expanded=False):
            for note in audit_notes:
                st.markdown(f"- {note}")

    station_df = build_station_breakdown_table(arrests_df, snares_df)

    # Top KPI Metrics
    tot_arrests = int(arrests_df["Arrested_Count"].sum())
    tot_escaped = int(arrests_df["Escaped_Count"].sum())
    tot_snares = int(snares_df["Snare_Count"].sum())

    def _get_st_metric(st_name, col):
        sub = station_df[station_df["Station"] == st_name]
        return int(sub[col].iloc[0]) if len(sub) > 0 else 0

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Arrests Made", f"{tot_arrests:,}", delta=f"{len(arrests_df)} incidents | {tot_escaped} escaped")
    k2.metric("Total Snares Collected", f"{tot_snares:,}", delta=f"{len(snares_df)} incidents")
    k3.metric(
        "Ngiro-Are Station",
        f"{_get_st_metric('Ngiro-Are', 'Total Arrests Made')} Arrests",
        delta=f"{_get_st_metric('Ngiro-Are', 'Total Snares Collected')} snares"
    )
    k4.metric(
        "Iseiya Station",
        f"{_get_st_metric('Iseiya', 'Total Arrests Made')} Arrests",
        delta=f"{_get_st_metric('Iseiya', 'Total Snares Collected')} snares"
    )
    k5.metric(
        "Serena Station",
        f"{_get_st_metric('Serena', 'Total Arrests Made')} Arrests",
        delta=f"{_get_st_metric('Serena', 'Total Snares Collected')} snares"
    )

    st.divider()

    # Station-by-Station Breakdown Table & Bar Charts
    st.subheader("📊 Station Breakdown: Ngiro-Are, Iseiya & Serena")
    st.dataframe(station_df, use_container_width=True, hide_index=True)

    station_charts_png = render_station_breakdown_charts(station_df, report_period=report_period)
    st.image(station_charts_png, caption=f"{report_period} Arrests & Snares Breakdown by Station", use_container_width=True)

    # Load Shapefiles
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

    st.divider()
    safe_period = report_period.replace(" ", "_")

    if st.button("🗺️ Generate Arrests & Snares Maps", type="primary", key="btn_gen_arrest_snare_maps"):
        with st.spinner("Rendering Arrest Locations Map & Snares Locations Map..."):
            arrests_map_png = render_security_event_map(
                map_title="ARREST LOCATIONS MAP",
                report_period=report_period,
                points_df=arrests_df,
                count_col="Arrested_Count",
                event_unit_label="arrests",
                mode="arrests",
                color_by_station=color_by_station,
                scale_by_count=scale_by_count,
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
            snares_map_png = render_security_event_map(
                map_title="SNARES & TRAPS LOCATIONS MAP",
                report_period=report_period,
                points_df=snares_df,
                count_col="Snare_Count",
                event_unit_label="snares",
                mode="snares",
                color_by_station=color_by_station,
                scale_by_count=scale_by_count,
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
            st.session_state["as_arrests_map_png"] = arrests_map_png
            st.session_state["as_snares_map_png"] = snares_map_png
            st.session_state["as_saved_period"] = safe_period

    if "as_arrests_map_png" in st.session_state and "as_snares_map_png" in st.session_state:
        a_png = st.session_state["as_arrests_map_png"]
        s_png = st.session_state["as_snares_map_png"]
        s_per = st.session_state.get("as_saved_period", safe_period)

        mcol1, mcol2 = st.columns(2)
        with mcol1:
            st.image(a_png, caption=f"{report_period} Arrest Locations Map", use_container_width=True)
            st.download_button(
                "📥 Download Arrest Locations Map (.PNG)",
                data=a_png,
                file_name=f"Arrest_Locations_Map_{s_per}.png",
                mime="image/png",
                key="dl_arrest_map_png"
            )
        with mcol2:
            st.image(s_png, caption=f"{report_period} Snares & Traps Locations Map", use_container_width=True)
            st.download_button(
                "📥 Download Snares Locations Map (.PNG)",
                data=s_png,
                file_name=f"Snares_Locations_Map_{s_per}.png",
                mime="image/png",
                key="dl_snares_map_png"
            )

        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(f"Arrest_Locations_Map_{s_per}.png", a_png)
            zf.writestr(f"Snares_Locations_Map_{s_per}.png", s_png)
            zf.writestr(f"Station_Breakdown_Charts_{s_per}.png", station_charts_png)
            zf.writestr(f"Station_Arrests_Snares_Summary_{s_per}.csv", station_df.to_csv(index=False))
            zf.writestr(f"Arrest_Incidents_Cleaned_{s_per}.csv", arrests_df.to_csv(index=False))
            zf.writestr(f"Snares_Incidents_Cleaned_{s_per}.csv", snares_df.to_csv(index=False))
            if HAS_DOCX:
                docx_bytes = generate_security_word_report(
                    report_period=report_period,
                    station_df=station_df,
                    arrests_df=arrests_df,
                    snares_df=snares_df,
                    arrests_map_png=a_png,
                    snares_map_png=s_png,
                    station_charts_png=station_charts_png,
                )
                zf.writestr(f"Illegal_Human_Activity_Report_{s_per}.docx", docx_bytes)
        zip_buf.seek(0)

        st.download_button(
            label="📦 Download Complete Arrests & Snares Package (.ZIP — Maps + Station Table + Word Report)",
            data=zip_buf.getvalue(),
            file_name=f"Mara_Triangle_Arrests_and_Snares_{s_per}.zip",
            mime="application/zip",
            key="dl_as_complete_zip"
        )

    with st.expander("📋 View Detailed Arrests & Snares Records", expanded=False):
        t1, t2 = st.tabs([f"Arrest Incidents ({len(arrests_df)})", f"Snares & Traps Incidents ({len(snares_df)})"])
        with t1:
            cols_a = [c for c in ["Report_Id", "Date_Str", "Station_Clean", "Sector_Clean", "Arrested_Count", "Escaped_Count", "Reason_Clean", "Lat", "Lon"] if c in arrests_df.columns]
            st.dataframe(arrests_df[cols_a], use_container_width=True, hide_index=True)
        with t2:
            cols_s = [c for c in ["Report_Id", "Date_Str", "Station_Clean", "Snare_Type", "Snare_Status", "Snare_Count", "Species_Caught", "Lat", "Lon"] if c in snares_df.columns]
            st.dataframe(snares_df[cols_s], use_container_width=True, hide_index=True)
else:
    st.info("👆 Upload your EarthRanger **Arrests & Snares Event Export (`.csv` or `.xlsx`)** and **Shapefiles (`.zip`)** above.")
