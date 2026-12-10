#!/usr/bin/env python3
"""Download our arena losses for one bot version.

    python losses.py                 # lastminutefoggies, current active version
    python losses.py --version 4     # another version
    python losses.py --all           # wins and draws too

Saves each replay to losses/<id>.json (resumable) and prints a table:
opponent, their rating, our colour, how it ended, plies, our clock left.
"""
import argparse
import json
from pathlib import Path
from urllib.error import HTTPError

from download_games import Client, save_json, valid_replay

OUT = Path(__file__).resolve().parent / "losses"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--team", default="lastminutefoggies")
    ap.add_argument("--version", default=None, help="default: the team's active version")
    ap.add_argument("--all", action="store_true", help="keep wins and draws too")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()

    client = Client()
    players = client.get("/api/leaderboard")["players"]
    def name(p):
        return str(p.get("name") or p.get("teamName") or p.get("displayName") or p["id"])
    ours = [p for p in players if a.team.lower() in name(p).lower().replace(" ", "")]
    if len(ours) != 1:
        raise SystemExit("team %r matched %d players: %s" % (a.team, len(ours), [name(p) for p in ours]))
    me = ours[0]
    version = a.version if a.version is not None else me.get("activeVersion")
    by_id = {p["id"]: p for p in players}
    def norm(v):  # "v5", "V5" and 5 are the same version
        return str(v).lower().lstrip("v")
    print("%s (id %s), rating %s, version %s" % (name(me), me["id"], me.get("rating"), version))

    games, cursor, scanned, stale_pages, found = [], None, 0, 0, False
    while True:
        params = dict(sort="played", order="desc", limit=100)
        if cursor is not None:
            params["cursor"] = cursor
        page = client.get("/api/games", params)
        mine_any = mine_target = 0
        for g in page["games"]:
            scanned += 1
            for colour in ("white", "black"):
                if g.get(colour + "PlayerId") != me["id"]:
                    continue
                mine_any += 1
                if norm(g.get(colour + "Version")) != norm(version):
                    continue
                mine_target += 1
                result = g.get("result")
                lost = result == ("0-1" if colour == "white" else "1-0")
                if a.all or lost:
                    games.append((g, colour))
        found = found or mine_target > 0
        # Newest first: once our games stop being this version, older pages won't be.
        stale_pages = stale_pages + 1 if (found and mine_any and not mine_target) else 0
        print("\rscanned %d games, kept %d" % (scanned, len(games)), end="", flush=True)
        cursor = page.get("nextCursor")
        if cursor is None or stale_pages >= 3:
            break
    print()

    rows = []
    for g, colour in games:
        path = a.out / ("%s.json" % g["id"])
        replay = None
        if path.exists():
            try:
                replay = json.loads(path.read_text())
            except ValueError:
                replay = None
        if not valid_replay(replay, g["id"]):
            try:
                replay = client.get("/api/games/%s" % g["id"])
            except HTTPError as error:
                if error.code != 404:
                    raise
                print("replay %s unavailable" % g["id"])
                continue
            replay["ourColour"] = colour
            replay["gameListing"] = g
            save_json(path, replay)
        other = "black" if colour == "white" else "white"
        opp = by_id.get(g.get(other + "PlayerId"), {})
        last = replay["frames"][-1]
        clocks = last.get("clocks") or {}
        rows.append((name(opp) if opp else str(g.get(other + "PlayerId")), opp.get("rating"), colour,
                     g.get("result"), str(replay.get("reason") or g.get("reason") or "-"),
                     len(replay["frames"]) - 1, clocks.get(colour) if isinstance(clocks, dict) else None))

    rows.sort(key=lambda r: -(r[1] or 0))
    print("\n%-28s %7s %-6s %-8s %-22s %5s %8s" % ("opponent", "rating", "us", "result", "how", "plies", "our clk"))
    for r in rows:
        print("%-28s %7s %-6s %-8s %-22s %5d %8s" % (r[0][:28], "-" if r[1] is None else "%.0f" % r[1],
                                                    r[2], r[3], r[4][:22], r[5], "-" if r[6] is None else r[6]))
    print("\n%d games saved in %s" % (len(rows), a.out))


if __name__ == "__main__":
    main()
