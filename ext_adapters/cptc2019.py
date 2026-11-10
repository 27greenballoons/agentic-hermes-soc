"""CPTC 2019 nationals (RIT mirror `cptc/cptc4/mirrors/nationals/ids.tgz`): Suricata alerts of 11 student pen-test
teams, each attacking its own clone of the same company network (corp, bank, VDI). Held-out test data for Hermes.

The archive is a set of raw Splunk buckets; `splunk_journal.events` reads them. Only the primary buckets (`db_*`)
are read; `rb_*` are replicated copies of the same events. Suricata ran on every team machine, so the Splunk host
names the sensor and its team (`nationals-t9-corp-warehouse`). Hosts outside `nationals-t<N>-` (organisers' build
and test machines) are dropped, and so are alerts from sensors on the students' own desktops (vdi-kali*, vdi-win*):
a defender has no sensor on the attacker's machine, and the host name would give the label away.

Source = one team. Truth (the SAGE convention used for CPTC 2018, made exact here): an alert is attack if its
source or destination is one of the team's student desktops (vdi-win01..06 = 10.0.254.101-106, vdi-kali01..06 =
10.0.254.201-206). These addresses were read from the data itself: on each desktop's own sensor, its address is the
most frequent one. The team DNS server vdi-ns01 (10.0.254.10) is not an attacker. Every other alert is background.
Step = Suricata alert category. There are no per-step labels.

The same flow can raise the same signature on several team sensors; one alert per (flow_id, signature_id,
timestamp) is kept per team. Scrubbing: the team prefix is removed from host names, and the desktop addresses are
remapped per team into 198.18.0.0/15 so two teams never share an attacker address (they share 10.0.254.x in the
original, in separate networks).
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from asoc.ext.common import Source, event_id, remap_ip

from ext_adapters.splunk_journal import events

ATTACKERS = {f"10.0.254.{n}" for n in (*range(101, 107), *range(201, 207))}
METADATA_IP = "169.254.169.254"
EVENTS = ("nationals", "international", "northeastern", "southeastern", "newengland", "central", "western")
_HOST = re.compile(r"^(" + "|".join(EVENTS) + r")-(t\d+)-(.+)$")


def scenario(event: str, team: str) -> str:
    """Nationals keeps its original names (cptc19-t0) so the frozen cptc2019 root never changes."""
    return f"cptc19-{team}" if event == "nationals" else f"cptc19-{event}-{team}"


def _iso(ts: str) -> str:
    t = datetime.strptime(ts, "%Y-%m-%dT%H:%M:%S.%f%z")
    return t.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _ip(ip: str | None, team: str) -> str | None:
    return remap_ip(ip, f"cptc2019:{team}") if ip in ATTACKERS else ip


# not inside a longer number, except right after a URL escape (%22 before a quoted address)
_ADDR = re.compile(r"(?:(?<![\d.])|(?<=%[0-9A-Fa-f]{2}))10\.0\.254\.\d{1,3}(?![\d.])")


def _scrub(text: str | None, team: str) -> str | None:
    """Attacker addresses also appear inside URLs and DNS names; remap them there too."""
    return _ADDR.sub(lambda m: _ip(m.group(0), team), text) if text else text


def load(dcfg: dict) -> Source:
    raw = Path(dcfg["raw_dir"])
    event_of = lambda t: t.split("-")[0] if "-" in t else "nationals"  # config teams: "t0" or "central-t0"
    teams = {(event_of(t), t.split("-")[-1]) for t in dcfg["teams"]}
    scen = {scenario(e, t): [] for e, t in sorted(teams)}
    seen: set[tuple] = set()
    counts = {"alerts": 0, "bad_json": 0, "other_hosts": 0, "duplicates": 0}
    forbidden = set()
    for f in sorted(raw.glob("db_*/rawdata/journal.gz")):
        for host, _source, stype, rawev in events(f):
            if stype != "suricata:alert":
                continue
            m = _HOST.match(host)
            if not m or (m.group(1), m.group(2)) not in teams:
                counts["other_hosts"] += 1
                continue
            event, team, role = m.groups()
            name = scenario(event, team)
            if role.startswith(("vdi-kali", "vdi-win")):
                counts["attacker_sensor"] = counts.get("attacker_sensor", 0) + 1
                continue
            try:
                r = json.loads(rawev)
            except ValueError:
                counts["bad_json"] += 1
                continue
            a = r.get("alert") or {}
            key = (name, r.get("flow_id"), a.get("signature_id"), r.get("timestamp"))
            if key in seen:
                counts["duplicates"] += 1
                continue
            seen.add(key)
            counts["alerts"] += 1
            forbidden.add(host)
            src, dst = r.get("src_ip"), r.get("dest_ip")
            attack = METADATA_IP not in (src, dst) and (src in ATTACKERS or dst in ATTACKERS)
            http = r.get("http") or {}
            dns = r.get("dns") or {}
            msg = " ".join(str(v) for v in (a.get("category"), r.get("app_proto"), http.get("http_method"),
                                             (http.get("url") or "")[:200], dns.get("rrname")) if v)
            scen[name].append({
                "event_id": event_id("cptc2019", team if event == "nationals" else f"{event}-{team}",
                                     r.get("flow_id"), a.get("signature_id"), r.get("timestamp")),
                "ts": _iso(r["timestamp"]),
                "detector": "suricata",
                "rule_id": str(a.get("signature_id")),
                "rule_desc": a.get("signature"),
                "level": a.get("severity"),
                "host": role,
                "src_ip": _ip(src, team if event == "nationals" else f"{event}-{team}"),
                "dst_ip": _ip(dst, team if event == "nationals" else f"{event}-{team}"),
                "user": None,
                "process": None,
                "message": _scrub(msg, team if event == "nationals" else f"{event}-{team}") or None,
                "_attack": attack,
                "_step": a.get("category") if attack else None,
            })
    notes = [f"nationals primary buckets: {counts}",
             "attack = src/dst is a team desktop (vdi-win 10.0.254.101-106, vdi-kali .201-.206); vdi-ns01 .10 excluded"]
    return Source(dataset="cptc2019", scenarios=scen,
                  forbidden=forbidden | ATTACKERS | {f"{e}-t" for e in EVENTS}, notes=notes)
