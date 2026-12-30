"""Replay locked analysis on saved predictions with numpy scalar serialization."""
import json,runpy,functools
json.dumps=functools.partial(json.dumps,default=float)
runpy.run_path("analysis24.py")
