"""Download the 22 ESA NEOCC observation files (.rwo) into ../raw and check them against ../raw/SHA256SUMS.
ESA updates these files as new observations arrive, so a fresh download may differ from the snapshot used in the papers; the checksum report says which files differ.
Numbers then change slightly; see README. Data: ESA NEOCC (https://neo.ssa.esa.int), subject to its terms and conditions.
This script was NOT run against the live server by the author of the package (the build environment had no access to neo.ssa.esa.int)."""
import hashlib, json, os, sys, urllib.parse, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); RAW = os.path.join(HERE, '..', 'raw')
URL = 'https://neo.ssa.esa.int/PSDB-portlet/download?file={}.rwo'
sums = dict(l.split()[::-1] for l in open(os.path.join(RAW, 'SHA256SUMS')) if l.strip())
names = [k[:-4] for k in sums]
def designations(n):   # files are named without a space (1998KY26); ESA designations with a space are tried second
    yield n
    if len(n) > 5 and n[:4].isdigit() and n[4].isalpha(): yield n[:4]+' '+n[4:]
for n in names:
    path = os.path.join(RAW, n+'.rwo')
    if not os.path.exists(path):
        for des in designations(n):
            try:
                data = urllib.request.urlopen(URL.format(urllib.parse.quote_plus(des)), timeout=60).read()
                if b'END_OF_HEADER' in data: open(path, 'wb').write(data); break
            except Exception as ex: print(f'{n}: {des}: {ex}')
        else: print(f'{n}: download failed'); continue
    h = hashlib.sha256(open(path, 'rb').read()).hexdigest()
    print(f"{n}: {'identical to the snapshot used in the papers' if h == sums[n+'.rwo'] else 'DIFFERENT from the snapshot (ESA has updated the file); results will differ slightly'}")
