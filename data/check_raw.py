"""Check data/raw/ against the SHA-256 checksums listed in data/README.md. Usage: python -I data/check_raw.py"""
import hashlib, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
text = open(os.path.join(HERE, "README.md"), encoding="utf-8").read()
bad = n = 0
for sec in re.split(r"\n## ", text):
    m = re.search(r"\(`raw/([^`/]+)/`\)", sec.split("\n")[0])
    if not m:
        continue
    for name, sha in re.findall(r"\| `([^`]+)` \| [\d,]+ \| `([0-9a-f]{64})` \|", sec):
        n += 1
        p = os.path.join(HERE, "raw", m.group(1), name)
        if not os.path.isfile(p):
            print("MISSING", p); bad += 1; continue
        if hashlib.sha256(open(p, "rb").read()).hexdigest() != sha:
            print("DIFFERENT", p); bad += 1
print("%d files listed, %d problems" % (n, bad))
sys.exit(1 if bad else 0)
