"""Natural Earth 10m coastline GeoJSON -> lon,lat points around Korea, densified to <= 0.25 km.

Usage: python datasets/station_static/make_coastline.py <ne_10m_coastline.geojson> [out.csv]
"""
import json
import sys
from pathlib import Path

import numpy as np

BOX = (122.0, 32.0, 133.0, 40.0)   # lon_min, lat_min, lon_max, lat_max: all Korean stations + 50 km


def points(geojson, step_km=0.25):
    out = []
    for f in json.loads(Path(geojson).read_text(encoding="utf-8"))["features"]:
        g = f["geometry"]
        for line in ([g["coordinates"]] if g["type"] == "LineString" else g["coordinates"]):
            a = np.asarray(line, float)
            for (x1, y1), (x2, y2) in zip(a[:-1], a[1:]):
                if max(x1, x2) < BOX[0] or min(x1, x2) > BOX[2] or max(y1, y2) < BOX[1] or min(y1, y2) > BOX[3]:
                    continue
                km = np.hypot((x2 - x1) * 111.32 * np.cos(np.radians(y1)), (y2 - y1) * 110.57)
                f_ = np.linspace(0, 1, max(2, int(np.ceil(km / step_km)) + 1))
                out.append(np.c_[x1 + f_ * (x2 - x1), y1 + f_ * (y2 - y1)])
    return np.unique(np.round(np.vstack(out), 5), axis=0)


if __name__ == "__main__":
    p = points(sys.argv[1])
    assert len(p) > 1000, len(p)
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).with_name("coastline_ne10m_korea.csv")
    np.savetxt(out, p, fmt="%.5f", delimiter=",", header="lon,lat", comments="")
    print(len(p), "points ->", out)
