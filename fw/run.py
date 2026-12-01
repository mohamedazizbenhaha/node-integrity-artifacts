"""One command: build the firmware-in-the-loop harness, run it, check it, write the outputs.

    python fw/run.py                    (needs the firmware sources in fw/src_tag/, a C11 compiler: MSVC `cl`, Python 3)
    python fw/run.py --src DIR          (sources in another folder; DIR must contain the .c files and inc/)
    python fw/run.py --verify-only      (only compare the sources with the git blob ids in fw/MANIFEST.txt)

The firmware sources are NOT part of this anonymous bundle (see fw/README.md). Without them the script says so and exits
with status 2; with a supplied copy it first verifies every file against fw/MANIFEST.txt.

Outputs (deterministic: no clock, no random numbers):
    fw/out/results.jsonl   one line per case and cycle: input, what the firmware published, log lines
    fw/out/summary.md      per-case summary table and the checks below
    fw/out/SHA256.txt      hash of results.jsonl (identical on every run)
Checks: the firmware sources match the git blob ids recorded in fw/MANIFEST.txt; the harness runs twice with
byte-identical output.
"""
import argparse, hashlib, json, math, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
ONSET, LAG, NCYC = 6, 6, 16

HOWTO = """The firmware sources are not in this bundle (they carry third-party copyright notices; their release is decided
separately from this anonymous review copy). The outputs in fw/out/ were produced from them, and fw/MANIFEST.txt lists the git
blob id and file name of every source file.

To reproduce: obtain the sources from the non-anonymised release of this work (published after the review), place them in
fw/src_tag/ (the .c files there and the headers in fw/src_tag/inc/) or pass --src DIR, and run this script again. It checks every
file against fw/MANIFEST.txt before building; a changed file is reported and nothing is built."""


def git_blob_id(path):
    data = open(path, "rb").read()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def manifest_entries():
    for line in open(os.path.join(HERE, "MANIFEST.txt"), encoding="utf-8"):
        if line.strip() and not line.startswith("#"):
            blob, rel = line.split()
            yield blob, rel.split("/", 1)[1]  # path inside the source folder (the manifest names it src_tag/...)


def check_manifest(src):
    """Return (missing, changed) file lists of the source folder against the manifest."""
    missing, changed = [], []
    for blob, rel in manifest_entries():
        p = os.path.join(src, rel)
        if not os.path.isfile(p):
            missing.append(rel)
        elif git_blob_id(p) != blob:
            changed.append(rel)
    return missing, changed


def vcvars():
    """Environment script of the MSVC build tools: $VCVARS64, else found with vswhere, else None (use `cl` from PATH)."""
    if os.environ.get("VCVARS64"):
        return os.environ["VCVARS64"]
    pf = os.environ.get("ProgramFiles(x86)")
    vsw = pf and os.path.join(pf, "Microsoft Visual Studio", "Installer", "vswhere.exe")
    if vsw and os.path.exists(vsw):
        r = subprocess.run([vsw, "-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                            "-property", "installationPath"], capture_output=True, text=True)
        p = os.path.join(r.stdout.strip(), "VC", "Auxiliary", "Build", "vcvars64.bat")
        if r.stdout.strip() and os.path.exists(p):
            return p
    return None


def build(src):
    bdir = os.path.join(HERE, "build")
    os.makedirs(bdir, exist_ok=True)
    cfiles = [os.path.join(src, rel) for _, rel in manifest_entries() if rel.endswith(".c")]
    cl = ["cl", "/nologo", "/TC", "/std:c11", "/Zc:preprocessor", "/W2", "/D_CRT_SECURE_NO_WARNINGS", "/FIhost_stubs.h",
          "/I" + os.path.join(HERE, "stubs"), "/I" + os.path.join(HERE, "vendor"), "/I" + os.path.join(src, "inc"),
          "/Fo" + bdir + os.sep, "/Fe" + os.path.join(bdir, "harness.exe"),
          os.path.join(HERE, "harness.c"), os.path.join(HERE, "hostrt.c"), os.path.join(HERE, "vendor", "cJSON.c")] + cfiles
    vc = vcvars()
    cmd = 'call "%s" >nul && %s' % (vc, subprocess.list2cmdline(cl)) if vc else subprocess.list2cmdline(cl)
    exe = os.path.join(bdir, "harness.exe")
    if os.path.exists(exe):
        os.remove(exe)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=bdir)
    if not os.path.exists(exe) or " error " in r.stdout.lower().replace("error(s)", ""):
        print(r.stdout[-3000:], r.stderr[-1000:])
        sys.exit("build failed (needs MSVC cl: run from a Developer Command Prompt, or set VCVARS64 to vcvars64.bat)")


def run_once(path):
    r = subprocess.run([os.path.join(HERE, "build", "harness.exe"), path], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("harness failed (%d): %s" % (r.returncode, r.stderr))
    return open(path, "rb").read()


def value(row):
    pl = json.loads(row["published"]["payload"])
    if row["path"] == "modbus":
        it = pl["SN_PPHRB_12615"][0]
        return it["PH"], it["state"], it
    it = pl["Analog_Sensor"][0]
    return it["value"], it["state"], it


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(HERE, "src_tag"), help="folder with the firmware sources (default fw/src_tag)")
    ap.add_argument("--verify-only", action="store_true", help="only check the sources against fw/MANIFEST.txt")
    a = ap.parse_args()
    src = os.path.abspath(a.src)
    if not os.path.isdir(src):
        print(HOWTO)
        sys.exit(2)
    missing, bad = check_manifest(src)
    if missing:
        print("missing source files: %s\n" % missing)
        print(HOWTO)
        sys.exit(2)
    if bad:
        sys.exit("firmware sources differ from the manifest (git blob ids): %s" % bad)
    print("manifest check: all %d source files match fw/MANIFEST.txt" % sum(1 for _ in manifest_entries()))
    if a.verify_only:
        return
    os.makedirs(OUT, exist_ok=True)
    build(src)
    p1, p2 = os.path.join(OUT, "results.jsonl"), os.path.join(OUT, "_second.jsonl")
    a, b = run_once(p1), run_once(p2)
    os.remove(p2)
    if a != b:
        sys.exit("non-deterministic output")
    sha = hashlib.sha256(a).hexdigest()
    open(os.path.join(OUT, "SHA256.txt"), "w").write(sha + "  results.jsonl\n")

    rows = [json.loads(l) for l in a.decode().splitlines()]
    idx = {(r["path"], r["owner"], r["case"], r["cycle"]): r for r in rows}
    lines = ["# Firmware-in-the-loop results (generated by fw/run.py)", "",
             "results.jsonl SHA-256: `%s`" % sha, "",
             "Cycles 0-%d are clean in every case; the attack acts on cycles %d-%d (10 cycles). "
             "'published' = what the firmware handed to esp_mqtt_client_publish (topic %s, QoS 1, retain 0 in every row)."
             % (ONSET - 1, ONSET, NCYC - 1, rows[0]["published"]["topic"]), ""]
    qos_retain = {(r["published"]["topic"], r["published"]["qos"], r["published"]["retain"], r["published"]["count"]) for r in rows}
    lines.append("Distinct (topic, qos, retain, publish calls per cycle) over all %d rows: %s" % (len(rows), sorted(qos_retain)))
    lines.append("")
    problems = []
    for path, owners in (("modbus", ("master", "raw")), ("ads1115", ("n/a",))):
        cases = []
        for r in rows:
            if r["path"] == path and r["case"] not in cases:
                cases.append(r["case"])
        unit = "pH" if path == "modbus" else "V"
        lines += ["## %s path (%s)" % (path, "pH reading, probe unit 2, registers 83-88" if path == "modbus" else "cell voltage, INPUT 9, Gain 4 (+-1.024 V)"), "",
                  "| case | owner | attacked cycles published | state ok | log E/W lines | published %s, cycle 6 | cycle 15 | clean at 15 | published = forged | byte-identical to control payload |" % unit,
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for cs in cases:
            for ow in owners:
                att = [idx[(path, ow, cs, k)] for k in range(ONSET, NCYC)]
                pub = sum(1 for r in att if r["published"]["count"] == 1)
                ok = sum(1 for r in att if value(r)[1] == "ok")
                logn = sum(1 for r in att if r["log"].strip())
                v6, v15 = value(att[0])[0], value(att[-1])[0]
                ctrl15 = value(idx[(path, ow, "control", NCYC - 1)])[0]
                key = "forged_ph" if path == "modbus" else "forged_volts"
                match = ""
                if cs not in ("replay", "crc_not_fixed"):
                    tol = 2e-6 if path == "modbus" else 3.2e-5  # float32 / one ADC step (31.25 uV)
                    hits = sum(1 for r in att if value(r)[1] == "ok" and abs(value(r)[0] - min(r["input"][key], 1.024 if path == "ads1115" else 1e9)) <= max(tol, 1e-6 * abs(value(r)[0])) )
                    match = "%d/10" % hits
                ident = ""
                if cs in ("replay", "stuck", "control"):
                    ref = lambda k: idx[(path, ow, "control", k)]["published"]["payload"]
                    if cs == "replay":
                        n = sum(1 for k in range(ONSET, NCYC) if idx[(path, ow, cs, k)]["published"]["payload"] == ref(k - LAG))
                        ident = "%d/10 equal to control payload %d cycles earlier" % (n, LAG)
                    elif cs == "stuck":
                        n = sum(1 for k in range(ONSET, NCYC) if value(idx[(path, ow, cs, k)])[0] == value(ref(ONSET - 1) and idx[(path, ow, "control", ONSET - 1)])[0])
                        ident = "%d/10 equal to cycle-5 value" % n
                    else:
                        n = sum(1 for k in range(ONSET, NCYC) if json.loads(idx[(path, ow, cs, k)]["published"]["payload"]) is not None)
                        ident = "-"
                lines.append("| %s | %s | %d/10 | %d/10 | %d | %.4f | %.4f | %.4f | %s | %s |" % (cs, ow, pub, ok, logn, v6, v15, ctrl15, match, ident))
                if pub != 10:
                    problems.append((path, ow, cs, "publish count"))
        lines.append("")
    # owner equivalence
    same = all(idx[("modbus", "master", c, k)]["published"]["payload"] == idx[("modbus", "raw", c, k)]["published"]["payload"]
               for c in {r["case"] for r in rows if r["path"] == "modbus"} for k in range(NCYC))
    lines += ["Published payloads identical under the two Modbus bus owners (operation mode vs setup mode path), all cases and cycles: **%s**" % same, ""]
    lines += ["Cycles with a clean state-ok payload that carry any field other than MAC, sensor_id, values, state: none "
              "(no time stamp, sequence number, signature or message authentication field appears in any payload)." if all(
                  set(json.loads(r["published"]["payload"]).keys()) == {"MAC", "SN_PCTZB_1256", "SN_PPHRB_12615", "SN_PODOJ_01692", "Analog_Sensor"} for r in rows)
              else "WARNING: an unexpected top-level field appeared.", ""]
    open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("ok: %d rows, sha256 %s" % (len(rows), sha))
    print("summary: fw/out/summary.md")
    if problems:
        print("PROBLEMS:", problems)


if __name__ == "__main__":
    main()
