"""Command line interface.

    python -m pitfs download                 # fetch + parse Online Retail II
    python -m pitfs features 13085 --at 2011-06-01 --lateness 3600
    python -m pitfs serve --port 8000        # start the HTTP API
"""

from __future__ import annotations

import argparse
import json
import math

import pandas as pd


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="pitfs", description="Point-in-time correct streaming feature store")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="download and cache the dataset")
    f = sub.add_parser("features", help="replay the dataset and show one customer's features")
    f.add_argument("entity")
    f.add_argument("--at", default=None, help="stop the replay at this date (default: end of data)")
    f.add_argument("--lateness", type=int, default=0, help="allowed lateness in seconds")
    s = sub.add_parser("serve", help="run the HTTP API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    args = p.parse_args(argv)

    if args.cmd == "download":
        from .datasets import load_events

        ev = load_events()
        print(f"{len(ev):,} events, {ev['entity'].nunique():,} customers, "
              f"{pd.to_datetime(ev['ts'].min(), unit='s')} .. {pd.to_datetime(ev['ts'].max(), unit='s')}")
    elif args.cmd == "features":
        from .datasets import load_events
        from .definitions import customer_view
        from .experiments import _to_events
        from .offline import point_in_time_features
        from .stream import StreamProcessor

        view = customer_view()
        ev = load_events()
        if args.at:
            ev = ev[ev["ts"] < int(pd.Timestamp(args.at).timestamp())]
        sp = StreamProcessor(view, allowed_lateness_s=args.lateness)
        sp.process_many(_to_events(ev, view.columns))
        t = sp.watermark
        online = sp.read(args.entity, t=t)
        offline = point_in_time_features(ev, view, pd.DataFrame({"entity": [args.entity], "ts": [t]})).iloc[0]
        print(f"as of {pd.to_datetime(t, unit='s')} (watermark)")
        rows = []
        for name in view.feature_names:
            a, b = online[name], float(offline[name])
            same = (math.isnan(a) and math.isnan(b)) or abs(a - b) <= 1e-6 * max(1.0, abs(a))
            rows.append({"feature": name, "online": a, "offline": b, "match": same})
        print(json.dumps(rows, indent=1))
    elif args.cmd == "serve":
        import uvicorn

        uvicorn.run("pitfs.api:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
