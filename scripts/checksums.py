"""Shared by build_release.py and verify_rebuild.py: SHA-256 fingerprints of each song's text,
so a corpus rebuilt from the site's public API can be checked line for line against LD-690 v1.0."""
import hashlib, unicodedata
def norm(text):
    """NFC, each line stripped, blank lines dropped, joined with newlines."""
    if isinstance(text, list): text = '\n'.join(text)
    lines = [l.strip() for l in unicodedata.normalize('NFC', text).split('\n')]
    return '\n'.join(l for l in lines if l)
def sha(text): return hashlib.sha256(norm(text).encode('utf-8')).hexdigest()
def corpus_sha(rows):
    """One digest for the whole corpus: SHA-256 over the sorted 'id<TAB>tamil<TAB>english' lines."""
    body = ''.join('%s\t%s\t%s\n' % r for r in sorted(rows, key=lambda r: int(r[0])))
    return hashlib.sha256(body.encode('utf-8')).hexdigest()
