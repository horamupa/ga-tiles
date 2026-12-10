"""Forecast models of the sky family, one record each; `sky/v1/models.json` is written from them."""

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import NamedTuple


class Model(NamedTuple):
    id: str  # folder under sky/v1
    title: str  # legend caption
    km: float  # grid spacing
    bbox: tuple[float, float, float, float]  # south, west, north, east of the model's data
    zoom: int  # finest tile zoom, 1…7: nodes 2^(1 − zoom)° apart
    layers: tuple[str, ...]  # MapLayer.rawValue of the app's layers the model has
    steps: tuple[int, ...]  # forecast hours of the frames; a run that ends earlier stops there
    source: str  # "gfs": NOAA GRIB; otherwise the model's id in the Open-Meteo bucket
    runs: tuple[int, ...] = (0, 6, 12, 18)  # UTC hours of the bucket runs to build from
    # south, west, north, east (east may pass 180) of the area where the model is the default; None: its whole bbox
    home: tuple[float, float, float, float] | None = None


CLOUD_LAYERS = (
    "clouds", "lowClouds", "mediumClouds", "highClouds", "cloudBase", "cloudTops", "visibility", "fog", "cape",
    "thermals",
)
GLOBE = (-90, -180, 90, 180)
GLOBAL_STEPS = tuple(range(3, 67, 3))
REGIONAL_STEPS = tuple(range(1, 49))


def _without(*missing: str) -> tuple[str, ...]:
    return tuple(layer for layer in CLOUD_LAYERS if layer not in missing)


ICON_LAYERS = _without("cloudBase", "cloudTops", "visibility", "fog", "thermals")
GFS = Model("gfs", "GFS", 25, GLOBE, 3, CLOUD_LAYERS, GLOBAL_STEPS, "gfs")
FRANCE = (37.5, -12, 51.5, 8.5)
OLD_WORLD = (-90, -30, 90, 190)  # Europe, Africa, Asia and Oceania: from the mid-Atlantic to 170°W
# In order of preference: the app offers the first model that has the layer, covers the view and whose home holds the
# view's centre. bbox of a projected or rotated grid (ALADIN, UKV, RRFS, HRDPS) is the latitude/longitude extent of its
# edges, not the two corner points of the bucket's WKT; all rounded outwards to 0.01° (measured 10.11.2026).
MODELS = [
    Model(
        "rrfs", "RRFS", 3, (21.13, -134.1, 52.62, -60.91), 6, _without("cloudBase", "cloudTops"), REGIONAL_STEPS,
        "ncep_rrfs_conus",
    ),
    Model(
        "hrdps", "HRDPS", 2.5, (27.28, -152.74, 70.62, -40.7), 6, ("clouds", "cape"), REGIONAL_STEPS, "cmc_gem_hrdps",
    ),
    Model(  # MSM runs every 3 h, but only 00 and 12Z reach past +39 h (to +78 h)
        "msm", "MSM", 5, (22.4, 120, 47.6, 150), 5, ("clouds", "lowClouds", "mediumClouds", "highClouds"), REGIONAL_STEPS,
        "jma_msm", (0, 12),
    ),
    Model(
        "ukv", "UKV", 2, (44.5, -24.6, 63.02, 15.36), 7, _without("cloudTops", "thermals"), REGIONAL_STEPS,
        "ukmo_uk_deterministic_2km", home=(49, -11, 61, 2.5),
    ),
    Model(
        "aromeHd", "AROME-HD", 1.3, (37.5, -12, 55.4, 16), 7,
        _without("clouds", "cloudBase", "cloudTops", "visibility", "fog", "thermals"), REGIONAL_STEPS,
        "meteofrance_arome_france_hd", home=FRANCE,
    ),
    Model(
        "arome", "AROME", 2.5, (37.5, -12, 55.4, 16), 6,
        _without("cloudBase", "cloudTops", "visibility", "fog", "thermals"), REGIONAL_STEPS,
        "meteofrance_arome_france0025", home=FRANCE,
    ),
    Model(
        "iconD2", "ICON-D2", 2.2, (43.18, -3.94, 58.08, 20.34), 7, ICON_LAYERS, REGIONAL_STEPS, "dwd_icon_d2_native",
    ),
    Model(
        "aladin", "ALADIN", 2.3, (38.59, -4.65, 57.21, 34.33), 7, _without("cloudBase", "cloudTops", "thermals"),
        REGIONAL_STEPS, "chmi_aladin_central_europe_2km",
    ),
    Model(
        "iconEu", "ICON-EU", 7, (29.5, -23.5, 70.5, 62.5), 5, ICON_LAYERS, REGIONAL_STEPS, "dwd_icon_eu_native",
    ),
    Model(
        "ecmwf", "ECMWF", 9, GLOBE, 5, _without("cloudBase", "cloudTops"), GLOBAL_STEPS, "ecmwf_ifs",
        home=OLD_WORLD,
    ),
    Model(
        "icon", "ICON", 13, GLOBE, 4, ICON_LAYERS, GLOBAL_STEPS, "dwd_icon_global_native", home=OLD_WORLD,
    ),
    GFS,
]


# An older run means the model stopped coming: the lists leave it out and the app takes the next one. A live model stays
# under it: MSM, with a run every 12 h, reaches about 29 h when GitHub skips builds.
MAX_RUN_AGE = timedelta(hours=36)


def is_live(manifest: Path, now: datetime | None = None) -> bool:
    """The manifest is there and its run is at most `MAX_RUN_AGE` old."""
    if not manifest.exists():
        return False
    run = datetime.fromisoformat(json.loads(manifest.read_text())["run"])
    return (now or datetime.now(timezone.utc)) - run <= MAX_RUN_AGE


def models_json(site: Path, now: datetime | None = None) -> str:
    """What the app reads, in registry order: id, title, km, bbox, zoom, layers and the home, if any, of every model
    whose manifest is in `site` and live: the list follows what the site holds, so a GFS-only build lists GFS alone."""
    keys = ("id", "title", "km", "bbox", "zoom", "layers", "home")
    present = [model for model in MODELS if is_live(site / f"sky/v1/{model.id}/manifest.json", now)]
    return json.dumps([{key: value for key in keys if (value := getattr(model, key)) is not None} for model in present])


if __name__ == "__main__":  # CI: python -I -m windtiles.models DIR, DIR holding the manifests pulled from the bucket
    print(models_json(Path(sys.argv[1])))
