"""Session-only guarded replay into a fresh local directory."""
import inventory,runpy,sys
from pathlib import Path
import eligibility
eligibility.verify()
inventory.verify()
o=inventory.base/'repeat'
if o.exists():raise FileExistsError(o)
sys.argv=['analyze.py',str(o)]
runpy.run_path('analyze.py',run_name='__main__')
inventory.verify()
