"""Minimal reader for Splunk bucket journals (rawdata/journal.gz): yields (host, source, sourcetype, raw) per event.

Splunk's journal format is not documented; this reader follows the structure observed in the CPTC 2019 buckets
(Splunk 7.x) and stops with an error on any opcode it does not know, so it never guesses:
  0x00            no-op
  0x0a            header: version, alignment, 4-byte base time (7 bytes in all)
  0x03/0x04/0x05  declare a host / source / sourcetype string (varint length, bytes); indexes count from 1
  0x06/0x09       other strings / private data (varint length, bytes)
  0x10-0x1f       set the active state; low bits say which follow, in this order: 8 host, 4 source,
                  2 sourcetype (varint indexes), then 1 base time (4 bytes). Checked: every host index set
                  right after a host declaration points at that new host.
  0x20-0x2f       event: varint record length, then 8-byte stream id, 4 varints, a varint count of metadata
                  pairs (2 varints each), then the raw event text to the end of the record
"""
from __future__ import annotations

import gzip
from pathlib import Path
from typing import Iterator


def _varint(b: bytes, i: int) -> tuple[int, int]:
    r = s = 0
    while True:
        x = b[i]
        i += 1
        r |= (x & 0x7F) << s
        s += 7
        if x < 0x80:
            return r, i


def events(path: Path) -> Iterator[tuple[str, str, str, bytes]]:
    b = gzip.open(path).read()
    names = {3: [""], 4: [""], 5: [""]}
    cur = {8: 0, 4: 0, 2: 0}
    i, n = 0, len(b)
    while i < n:
        op = b[i]
        if op == 0x00:
            i += 1
        elif op == 0x0A:
            i += 7
        elif op in (3, 4, 5, 6, 9):
            L, j = _varint(b, i + 1)
            if op in names:
                names[op].append(b[j:j + L].decode("utf-8", "replace").split("::", 1)[-1])
            i = j + L
        elif 0x10 <= op <= 0x1F:
            j = i + 1
            for bit in (8, 4, 2):
                if op & bit:
                    cur[bit], j = _varint(b, j)
            if op & 1:
                j += 4
            i = j
        elif 0x20 <= op <= 0x2F:
            L, j = _varint(b, i + 1)
            end = j + L
            k = j + 8
            for _ in range(4):
                _, k = _varint(b, k)
            m, k = _varint(b, k)
            for _ in range(2 * m):
                _, k = _varint(b, k)
            yield names[3][cur[8]], names[4][cur[4]], names[5][cur[2]], b[k:end]
            i = end
        else:
            raise ValueError(f"{path}: unknown journal opcode 0x{op:02x} at byte {i}")
