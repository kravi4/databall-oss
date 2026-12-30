import json,hashlib
from pathlib import Path
base=Path('../../var/basketball_intelligence/study060-r1')
pins=json.loads(Path('intermediates.json').read_text())
assert len(pins)==37 and not base.is_symlink()
assert {p.name for p in base.iterdir() if not p.is_dir()}==set(pins)|{'private_pairs.csv'}
assert not any(p.is_symlink() for p in base.iterdir())
for k,v in pins.items():assert hashlib.sha256((base/k).read_bytes()).hexdigest()==v
print('37 intermediates plus separately pinned private_pairs.csv')
