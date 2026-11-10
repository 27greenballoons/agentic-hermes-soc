"""Microsoft GUIDE (Kaggle `Microsoft/microsoft-security-incident-prediction`, 2024): Defender XDR evidence rows
(alert x entity) with analyst-graded incidents, from many tenants. Held-out test data for Hermes.

Source = one TruePositive incident of ONE tenant (`org`), so the incidents in a window share that tenant's devices,
users and addresses the way concurrent intrusions do. Mixing tenants would make windows trivially separable.
Dev and test incidents are split by start time (dev before `dev_before`, test from `test_from`), so no test
incident is seen in dev. Background = alerts of the tenant's BenignPositive / FalsePositive incidents, each joined
to the pool of the selected TruePositive incident nearest in time.

Truth caveats, reported with every result:
  - The alert -> incident grouping is Defender's correlation, graded by analysts; it is not attacker ground truth.
  - TruePositive incidents not selected are left out entirely (never used as background).
  - GUIDE anonymises every entity to an integer id and fills missing entities with one placeholder id per column
    (the value on most rows); placeholders are treated as empty. Alert titles and detectors are ids too, so the
    readable signal is the category, the ATT&CK techniques and the entity links.
Fields: one alert per AlertId; ts = its first Timestamp; detector "defender-xdr"; rule = DetectorId; host =
device id; src/dst = the first two IP ids mapped to stand-in addresses (RFC 2544 range); user = account name id;
process = file name id. Analyst actions (ActionGrouped/ActionGranular), IncidentId, IncidentGrade and OrgId never
reach a window.
"""
from __future__ import annotations

import collections
import csv
import random
from datetime import datetime, timezone
from pathlib import Path

from asoc.ext.common import Source, event_id, remap_ip

ENTITY_COLS = ("DeviceId", "IpAddress", "AccountName", "FileName", "Url", "Sha256", "ThreatFamily")


def _iso(ts: str) -> str:
    t = datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc)
    return t.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def read_org(files: list[Path], org: str) -> list[dict]:
    rows = []
    for f in files:
        with open(f, newline="", encoding="utf-8") as fh:
            rows += [r for r in csv.DictReader(fh) if r["OrgId"] == org]
    return rows


def placeholders(rows: list[dict]) -> dict[str, str]:
    """Per entity column, the value on most rows (GUIDE's 'no entity' id) when it covers over half of them."""
    out = {}
    for c in ENTITY_COLS:
        v, n = collections.Counter(r[c] for r in rows).most_common(1)[0]
        if n > len(rows) / 2:
            out[c] = v
    return out


def alerts(rows: list[dict], ph: dict[str, str], org: str) -> dict[str, dict]:
    """One alert per AlertId, with its incident and grade kept aside (underscore keys, never written)."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["AlertId"]].append(r)
    val = lambda r, c: (r[c] if r[c] and r[c] != ph.get(c) else None)
    out = {}
    for aid, ev in by.items():
        ev.sort(key=lambda r: r["Timestamp"])
        first = ev[0]
        pick = lambda c: next((val(r, c) for r in ev if val(r, c)), None)
        ips = list(dict.fromkeys(v for r in ev if (v := val(r, "IpAddress"))))
        tech = sorted({t for r in ev for t in (r["MitreTechniques"] or "").split(";") if t})
        types = sorted({r["EntityType"] for r in ev if r["EntityType"]})
        threat = pick("ThreatFamily")
        msg = "; ".join(x for x in (
            f"category {first['Category']}" if first["Category"] else None,
            f"techniques {','.join(tech)}" if tech else None,
            f"entities {','.join(types)}" if types else None,
            f"url #{pick('Url')}" if pick("Url") else None,
            f"sha256 #{pick('Sha256')}" if pick("Sha256") else None,
            f"threat family {threat}" if threat else None,
            f"suspicion {first['SuspicionLevel']}" if first["SuspicionLevel"] else None) if x)
        dev, acct, fname = pick("DeviceId"), pick("AccountName"), pick("FileName")
        out[aid] = {
            "event_id": event_id("guide", org, aid),
            "ts": _iso(first["Timestamp"]),
            "detector": "defender-xdr",
            "rule_id": first["DetectorId"] or None,
            "rule_desc": f"{first['Category'] or 'Unknown'} alert (title #{first['AlertTitle']})",
            "level": None,
            "host": f"device-{dev}" if dev else None,
            "src_ip": remap_ip(f"guide:{org}:{ips[0]}", "guide") if ips else None,
            "dst_ip": remap_ip(f"guide:{org}:{ips[1]}", "guide") if len(ips) > 1 else None,
            "user": f"account-{acct}" if acct else None,
            "process": f"file-{fname}" if fname else None,
            "message": msg or None,
            "_incident": first["IncidentId"], "_grade": first["IncidentGrade"], "_category": first["Category"],
        }
    return out


def load(dcfg: dict) -> Source:
    raw = Path(dcfg["raw_dir"])
    org = str(dcfg["org"])
    rows = read_org([raw / f for f in dcfg["files"]], org)
    ph = placeholders(rows)
    al = alerts(rows, ph, org)
    inc = collections.defaultdict(list)
    for a in al.values():
        inc[a["_incident"]].append(a)
    lo, hi = dcfg.get("min_alerts", 10), dcfg.get("max_alerts", 200)
    tp = {k: v for k, v in inc.items() if v[0]["_grade"] == "TruePositive" and lo <= len(v) <= hi}
    start = {k: min(a["ts"] for a in v) for k, v in tp.items()}
    rng = random.Random(f"guide:{org}:{dcfg.get('seed', 0)}")
    pick = {}
    for split, cond, n in (("dev", lambda t: t < dcfg["dev_before"], dcfg["n_dev"]),
                           ("test", lambda t: t >= dcfg["test_from"], dcfg["n_test"])):
        ks = sorted(k for k, t in start.items() if cond(t))
        rng.shuffle(ks)
        pick[split] = sorted(ks[:n])
    chosen = {f"guide-i{k}": tp[k] for s in pick.values() for k in s}
    # The window builder reads each split's sources from the dataset config; GUIDE's come from the date split.
    dcfg["split"] = {s: [f"guide-i{k}" for k in ks] for s, ks in pick.items()}
    bg = [a for k, v in inc.items() if v[0]["_grade"] in ("BenignPositive", "FalsePositive") for a in v]
    centers = sorted((min(a["ts"] for a in v), name) for name, v in chosen.items())
    scen = {name: [] for name in chosen}
    clean = lambda a: {k: v for k, v in a.items() if not k.startswith("_")}
    for name, v in chosen.items():
        scen[name] += [{**clean(a), "_attack": True, "_step": a["_category"] or None} for a in v]
    for a in bg:  # nearest selected incident by start time
        name = min(centers, key=lambda c: abs(datetime.fromisoformat(c[0][:-1]).timestamp()
                                             - datetime.fromisoformat(a["ts"][:-1]).timestamp()))[1]
        scen[name].append({**clean(a), "_attack": False, "_step": None})
    notes = [f"tenant {org}: {len(rows)} evidence rows, {len(al)} alerts, {len(tp)} TruePositive incidents with "
             f"{lo}-{hi} alerts; picked dev {len(pick['dev'])} / test {len(pick['test'])}; background alerts {len(bg)}",
             f"placeholder ids treated as empty: {sorted(ph)}"]
    return Source(dataset=dcfg.get("dataset_name", "guide"), scenarios=scen, notes=notes)
