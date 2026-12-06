"""Check a locally rebuilt LD-690 against the released checksums.
Usage, after scripts/fetch_archive.py and scripts/songmap/parse_posts.py:
    python3 scripts/verify_rebuild.py [data/songmap/songs.json]
Compares each song's Tamil and English text (normalised: NFC, lines stripped, blank lines dropped)
with data/checksums.tsv and reports songs that match, changed on the site since the release, or are missing.
Exits 0 only when every song matches."""
import csv, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from checksums import sha, corpus_sha
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
songs = {str(s['id']): s for s in json.load(open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'data', 'songmap', 'songs.json')))}
ref = list(csv.DictReader(open(os.path.join(ROOT, 'data', 'checksums.tsv')), delimiter='\t'))
ok, changed, missing, rows = [], [], [], []
for r in ref:
    s = songs.get(r['id'])
    if s is None: missing.append(r['id']); continue
    t, e = sha(s['tamil']), sha(s['english'])
    rows.append((r['id'], t, e))
    (ok if (t, e) == (r['tamil_sha256'], r['english_sha256']) else changed).append(r['id'])
print('LD-690 v1.0: %d songs. Match: %d. Changed since release: %d. Missing: %d.' % (len(ref), len(ok), len(changed), len(missing)))
if changed: print('Changed ids:', ' '.join(changed))
if missing: print('Missing ids:', ' '.join(missing))
if not changed and not missing:
    print('Corpus digest', corpus_sha(rows))
sys.exit(0 if not changed and not missing else 1)
