import json, os, sys, glob
src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
files = {}
n = 0
for path in glob.iglob(os.path.join(src, "cves", "*", "*", "*.json")):
    try:
        d = json.load(open(path, encoding="utf-8"))
    except Exception:
        continue
    m = d.get("cveMetadata", {})
    if m.get("state") != "PUBLISHED":
        continue
    cid = m.get("cveId", "")
    year = cid.split("-")[1] if cid.count("-") >= 2 else "unknown"
    cna = d.get("containers", {}).get("cna", {})
    desc = next((x.get("value", "") for x in cna.get("descriptions", []) if x.get("lang", "").startswith("en")), "")
    desc = " ".join(desc.split())
    if not desc:
        continue
    prods = []
    for a in cna.get("affected", [])[:3]:
        v, p = a.get("vendor", ""), a.get("product", "")
        if v or p:
            prods.append(f"{v} {p}".strip())
    cwes = []
    for pt in cna.get("problemTypes", []):
        for x in pt.get("descriptions", []):
            c = x.get("cweId") or x.get("description", "")
            if c and c not in cwes:
                cwes.append(c)
    score = sev = ""
    metrics = list(cna.get("metrics", []))
    for adp in d.get("containers", {}).get("adp", []):
        metrics += adp.get("metrics", [])
    for mm in metrics:
        for k in ("cvssV4_0", "cvssV3_1", "cvssV3_0", "cvssV2_0"):
            if k in mm:
                score = str(mm[k].get("baseScore", ""))
                sev = mm[k].get("baseSeverity", "")
                break
        if score:
            break
    lines = [f"{cid} ({m.get('datePublished', '')[:10]})"]
    if cna.get("title"):
        lines.append("Title: " + " ".join(cna["title"].split()))
    if prods:
        lines.append("Affects: " + "; ".join(prods))
    if cwes:
        lines.append("Weakness: " + ", ".join(cwes[:3]))
    if score:
        lines.append(f"CVSS: {score} {sev}".strip())
    lines.append(desc)
    f = files.get(year)
    if f is None:
        f = files[year] = open(os.path.join(out, f"cves-{year}.txt"), "w", encoding="utf-8")
    f.write("\n".join(lines) + "\n\n")
    n += 1
for f in files.values():
    f.close()
print(f"{n} CVEs written to {out}")
