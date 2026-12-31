#!/usr/bin/env python3
"""Recall by time (2026-12-31): the day chain, the recent places, the size discount.

Builds a throwaway store over 12 simulated days, removes its day chain to check the
backfill, then checks recall. No fixtures, no framework:
    python tests/test_time_chain.py
"""
import contextlib, io, os, shutil, sys, tempfile
from datetime import datetime, timedelta, timezone

LIB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, LIB); sys.path.insert(0, os.path.join(LIB, "V2"))

store = tempfile.mkdtemp(prefix="asmc-test-")
os.environ["ASMC_STORE_DIR"] = store
from ASMC_API import create_memory

BIG = ("JOINED: the town. Places: the hall, the library, the cafe, the homes, the mall, the stones, the wood, "
       "the hills, the ruin, the station on the shore, the lighthouse past the sands, the island over the "
       "causeway at low tide, the cabin. You can walk, ride the cart, fell trees, quarry stone, build signs, "
       "leave notes, fill the feeder, read the waystones, talk, wait, sleep. Water blocks walking; paths go "
       "round it. Snow, rain, wind, night, lamps, the dog, the piano, the telescope, the mailboxes. ") * 2
ACTS = ["felled a tree in the wood", "filled the feeder at the hall", "read the notice board",
        "slept at home", "carried a stone into the hills", "quarried a stone by the ruin"]


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def day_of(m):
    return datetime.fromisoformat(m["timeDate"]).astimezone().date()


try:
    mem = quiet(create_memory, max_entries=10, db_path=store)
    mm = mem._mm
    start = datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc)
    clock = [start]
    build = mm._spatial.buildMemoryObject

    def stamped(*a, **k):
        m = build(*a, **k); m["timeDate"] = clock[0].isoformat(); return m
    mm._spatial.buildMemoryObject = stamped

    def add(day, minute, inp, resp):
        clock[0] = start + timedelta(days=day - 1, minutes=minute)
        quiet(mem.add_experience, situation=inp, response=resp)

    for day in range(1, 13):
        t = 0
        if day <= 2:
            for _ in range(3):
                add(day, t, BIG, "joined"); t += 2
        for i in range(15):
            add(day, t, "on my own", f"I {ACTS[(day + i) % len(ACTS)]}. Then I thought a while."); t += 5
            if day == 4 and i == 5:
                add(day, t, "on my own", "From the sands I saw the causeway under the tide."); t += 5
            if day == 11 and i == 5:
                add(day, t, "go cabin: water between me and it",
                    "I could not reach the lighthouse; I turned back from the cabin."); t += 5

    # 1. The chain written as memories arrived covers every day the store holds, linked both ways.
    chain = mm._scm.day_chain()
    days = [d for d, _, _ in chain]
    assert len(days) == len(set(days)) and days == sorted(days), f"chain days out of order: {days}"
    assert len(days) >= 11, f"expected a day per simulated day in long-term memory, got {len(days)}"
    for (d0, f0, a0), (d1, f1, a1) in zip(chain, chain[1:]):
        assert a1 in mm._scm.getAnchor(a0)["linked_anchors"] and a0 in mm._scm.getAnchor(a1)["linked_anchors"]
        first = mm._ltm.fetchById(f1)
        assert day_of(first).isoformat() == d1, f"first_id {f1} is not the first memory of {d1}"
    written = [(d, f) for d, f, _ in chain]

    # 2. Backfill: with the chain file gone, the same days and first ids come back from the store.
    os.remove(mm._scm._chain_path()); mm._scm._chain = None
    rebuilt = quiet(mm._scm.day_starts)
    assert rebuilt == written, f"backfill differs:\n{rebuilt}\n{written}"

    # 3. Recall.
    def top(text, k=6):
        r = quiet(mm.queryMemory, text, k=k, layer1_count=k)
        return r["ltm_memories"]

    got = top("lighthouse could not reach it")
    assert "could not reach the lighthouse" in got[0]["responseText"], "the recent on-point memory is not first"
    got = top("the causeway under the tide from the sands")
    assert "causeway under the tide" in got[0]["responseText"], "the old on-point memory lost first place"
    assert not got[0]["inputText"].startswith("JOINED"), "the long description outranked an on-point memory"
    recent_cut = written[-3][1]
    got = top("carried a stone into the hills")
    assert sum(1 for m in got[:4] if m["metaDataTag"]["ltm_id"] >= recent_cut) >= 2, "no recent places at the front"
    assert any(m["metaDataTag"]["ltm_id"] < recent_cut for m in got), "only recent memories came back"

    # 4. A new day's first memory starts that day's anchor, linked to the day before.
    n = len(mm._scm.day_chain())
    for i in range(12):
        add(14, i * 5, "on my own", f"I rode the cart, turn {i}.")
    chain = mm._scm.day_chain()
    assert len(chain) > n and chain[-1][0] > written[-1][0], "no anchor for the new day"
    assert chain[-2][2] in mm._scm.getAnchor(chain[-1][2])["linked_anchors"]
    print("PASS: day chain written and backfilled, recent places, size discount, old memory kept, new day anchored")
finally:
    shutil.rmtree(store, ignore_errors=True)
