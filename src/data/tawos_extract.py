from __future__ import annotations

import csv
import sys
from pathlib import Path

PROJECT_KEYS = {
    1: "XD", 2: "DATACASS", 3: "NEXUS", 4: "MESOS", 5: "USERGRID",
    6: "MXNET", 7: "ALOY", 8: "APSTUD", 9: "CLI", 10: "DAEMON",
    11: "TIDOC", 12: "TIMOB", 13: "TISTUD", 14: "BAM", 15: "CLOV",
    16: "CWD", 17: "FE", 18: "JRASERVER", 19: "JSWCLOUD", 20: "JSWSERVER",
    21: "CONFCLOUD", 22: "CONFSERVER", 23: "BE", 24: "FAB", 25: "INDY",
    26: "IS", 27: "STL", 28: "DM", 29: "DURACLOUD", 30: "COMPASS",
    31: "CXX", 32: "JAVA", 33: "SERVER", 34: "MDL", 35: "APIKIT",
    36: "MULE", 42: "DNN", 43: "EVG", 44: "JRACLOUD",
}

DUMP = Path("data/raw/tawos/TAWOS.sql")
OUT = Path("data/raw/tawos/tawos_issues.csv")

COL_KEY, COL_TITLE, COL_DESC_TEXT = 2, 4, 6
COL_TYPE, COL_RESOLUTION = 8, 11
COL_SP, COL_SP_CHANGED, COL_PROJECT = 16, 23, 28


def parse_values(buffer: str):
    rows = []
    i, n = 0, len(buffer)
    while i < n:
        if buffer[i] == "(":
            i += 1
            fields = []
            values = []
            in_str = False
            cur_null = False
            while i < n:
                c = buffer[i]
                if in_str:
                    if c == "\\":
                        next = buffer[i + 1] if i + 1 < n else ""
                        values.append({"n": "\n", "r": "\r", "t": "\t", "0": "\0"}.get(next, next))
                        i += 2
                        continue
                    if c == "'":
                        if i + 1 < n and buffer[i + 1] == "'":
                            values.append("'")
                            i += 2
                            continue
                        in_str = False
                        i += 1
                        continue
                    values.append(c)
                    i += 1
                else:
                    if c == "'":
                        in_str = True
                        i += 1
                    elif c == ",":
                        fields.append(None if cur_null else "".join(values))
                        values = []
                        cur_null = False
                        i += 1
                    elif c == ")":
                        fields.append(None if cur_null else "".join(values))
                        rows.append(fields)
                        i += 1
                        break
                    elif c in " \t":
                        i += 1
                    else:
                        j = i
                        while j < n and buffer[j] not in ",)":
                            j += 1
                        token = buffer[i:j].strip()
                        if token.upper() == "NULL":
                            cur_null = True
                        else:
                            values.append(token)
                        i = j
        else:
            i += 1
    return rows


def main() -> None:
    total = kept = no_sp = sp_changed = not_resolved = no_project = 0
    with DUMP.open("r", encoding="utf-8", errors="replace") as fin, \
            OUT.open("w", encoding="utf-8", newline="") as fout:
        writer = csv.writer(fout)
        writer.writerow(["issuekey", "project", "title", "description",
                         "storypoint", "type", "resolution"])
        for line in fin:
            if not line.startswith("INSERT INTO `Issue` VALUES"):
                continue
            body = line[len("INSERT INTO `Issue` VALUES "):].rstrip(";\n")
            for f in parse_values(body):
                total += 1
                if len(f) <= COL_PROJECT:
                    continue
                sp = f[COL_SP]
                if sp is None:
                    no_sp += 1
                    continue
                if f[COL_SP_CHANGED] not in (None, "0"):
                    sp_changed += 1
                    continue
                if f[COL_RESOLUTION] is None:
                    not_resolved += 1
                    continue
                try:
                    project_id = int(float(f[COL_PROJECT]))
                except (TypeError, ValueError):
                    no_project += 1
                    continue
                project = PROJECT_KEYS.get(project_id)
                if project is None:
                    no_project += 1
                    continue
                title = (f[COL_TITLE] or "").strip().strip('"').strip()
                desc = (f[COL_DESC_TEXT] or "").strip()
                if desc.startswith('"') and desc.endswith('"') and len(desc) >= 2:
                    desc = desc[1:-1]
                kept += 1
                writer.writerow([f[COL_KEY], project, title, desc,
                                 sp, f[COL_TYPE] or "", f[COL_RESOLUTION]])
            if total and total % 200000 < 400:
                print(f"scanned {total} rows, kept {kept}", flush=True)
    print(f"total={total} kept={kept} no_sp={no_sp} "
          f"sp_changed={sp_changed} not_resolved={not_resolved} "
          f"no_project={no_project}")


if __name__ == "__main__":
    sys.exit(main())
