"""Preserve observed source bytes so subsequent FDIC revisions can be compared."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZipFile


def capture(raw, archive):
    expected = json.loads((raw/'manifest_financials.json').read_bytes())
    if not expected or any(not m['complete'] or m['rows'] != m['api_total'] for m in expected.values()):
        raise ValueError('The financial manifest has incomplete quarters.')
    sources = [raw/'manifest_financials.json', raw/'failures.parquet', raw/'institutions.parquet']
    sources += [raw/'financials'/f'REPDTE={q}.parquet' for q in sorted(expected)]
    archive.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    with TemporaryDirectory(dir=archive) as tmp:
        staged = Path(tmp)/'capture.zip'
        hashes = {}
        with ZipFile(staged, 'x') as bundle:
            for path in sources:
                key = path.relative_to(raw).as_posix()
                data = path.read_bytes()
                if path == sources[0] and json.loads(data) != expected:
                    raise RuntimeError('Manifest changed during capture.')
                hashes[key] = hashlib.sha256(data).hexdigest()
                bundle.writestr(key, data)
            for path in sources:
                with path.open('rb') as stream:
                    if hashlib.file_digest(stream,'sha256').hexdigest() != hashes[path.relative_to(raw).as_posix()]:
                        raise RuntimeError('Input changed during capture. Repeat after ingestion completes.')
            bundle.writestr('observed.json', json.dumps(dict(started=started.isoformat(),
                finished=datetime.now(timezone.utc).isoformat(), sha256=hashes), indent=2))
        with ZipFile(staged) as check:
            if check.testzip() is not None:
                raise OSError('Archive integrity check failed.')
        target = archive/(started.strftime('%Y%m%dT%H%M%SZ')+'-'+uuid4().hex+'.zip')
        staged.rename(target)
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw',type=Path)
    parser.add_argument('archive',type=Path)
    args=parser.parse_args()
    print(capture(args.raw,args.archive))
