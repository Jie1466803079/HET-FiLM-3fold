import os

if os.environ.get("SKIP_HEAVY_DATA_IMPORTS", "0") != "1":
    try:
        from .crossdomain import CrossDomainUniDataset
    except Exception:
        pass
    try:
        from .ecomm import EcommUniDataset
    except Exception:
        pass
    try:
        from .yelp import YelpNCLFDataset
    except Exception:
        pass
    try:
        from .funds import FundsUniDataset
    except Exception:
        pass

try:
    from .load_data import load_data
except Exception:
    pass
