"""CPU-only integrity and syntax check; does not import model libraries."""
from pathlib import Path
import ast,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
def main():
    manifest=json.loads((ROOT/'SOURCE_MANIFEST.json').read_text())
    for name,item in manifest['files'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==item['sha256'],name
    files=list(ROOT.rglob('*.py'))
    for p in files: ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))
    print(f"Verified {len(manifest['files'])} source hashes and {len(files)} Python files")
if __name__=='__main__':main()
