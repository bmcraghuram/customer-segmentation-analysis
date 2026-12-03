"""Verify original Hillstrom bytes against an authenticated official catalog pin."""
import hashlib,json,urllib.request
from pathlib import Path
root=Path(__file__).resolve().parents[3]
record=json.loads((root/'technical_handoff/v3/HILLSTROM_CHECKSUM_VERIFICATION.json').read_text())
with urllib.request.urlopen(record['pinned_checksum_url'],timeout=30) as response:
    fields=response.read(20000).decode().strip().split('\t')
source=root/'runs/v3/data/hillstrom.csv'
assert hashlib.sha256(source.read_bytes()).hexdigest()==fields[2]==record['computed_sha256']
assert source.stat().st_size==int(fields[1])
print('Hillstrom original bytes match the pinned official TFDS checksum over HTTPS')
