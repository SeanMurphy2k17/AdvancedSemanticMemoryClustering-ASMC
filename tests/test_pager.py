#!/usr/bin/env python3
"""Paged reading: a result bigger than a reader's window comes in parts that, joined, are the result character for
character; every part fits the window, notes included; parts break between memories where they can; a result that
fits, or a reader with no window, gets the result exactly as given; and the notes say truly what each part holds.

The pager itself touches no store. The last check goes through the API on a throwaway store in a temp directory.
No fixtures, no framework:
    python tests/test_pager.py
"""
import contextlib, io, os, random, re, shutil, sys, tempfile

LIB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, LIB); sys.path.insert(0, os.path.join(LIB, "V2"))
from memoryPager import MemoryPager, MIN_WINDOW

FAILS = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


def split_part(text):
    head, rest = text.split("\n", 1)
    body, tail = rest.rsplit("\n", 1)
    return head, body, tail


def read_all(p, first):
    """Every part of a paged result, part 1 from page() and the rest through part()."""
    if first["id"] is None:
        return [first["text"]]
    texts = [first["text"]] + [p.part(first["id"], n) for n in range(2, first["parts"] + 1)]
    return texts


def mentioned(head):
    """Item numbers a part's notes name."""
    got = set()
    for a, b in re.findall(r"(?:memories|entries|items) (\d+)–(\d+) whole", head):
        got |= set(range(int(a), int(b) + 1))
    for n in re.findall(r"(?:memory|entry|item) (\d+)", head):
        got.add(int(n))
    return got


ALPHABET = ("abcdefghij klmnop qrstuvwxyz ABCDE 0123456789 .,;:!?-—'\"" + "é漢字🙂🌱" + "\n" * 6 + "\r\n")


def rand_text(rnd, n):
    if rnd.random() < 0.15:                       # one long run with no line break at all
        return "".join(rnd.choice("xyz🙂") for _ in range(n))
    return "".join(rnd.choice(ALPHABET) for _ in range(n))


# ── 1. what fits is untouched ──────────────────────────────────────────────
p = MemoryPager()
r = p.page(["- one\n  two", "- three"], reader="nobody")
check(r["id"] is None and r["text"] == "- one\n  two\n- three" and r["parts"] == 1, "no window stated: returned as given")
p.set_window("tool", 5000)
r = p.page(["a" * 2000, "b" * 2000], reader="tool")
check(r["id"] is None and r["text"] == "a" * 2000 + "\n" + "b" * 2000, "fits the window: returned as given, no notes")
big = ["x" * 300000]
r = p.page(big, reader="nobody")
check(r["id"] is None and r["text"] == big[0], "a 300,000-character result with no window: returned whole, as before")
try:
    p.set_window("tiny", MIN_WINDOW - 1)
    check(False, "a window too small to read in parts is refused")
except ValueError:
    check(True, "a window too small to read in parts is refused")

# ── 2. joined parts are the result, every part fits, notes are true (random results) ──
def random_results(seed, with_first):
    """with_first: part 1 gets a size of its own (bigger or smaller than the parts after it)."""
    rnd = random.Random(seed)
    worst_over, cases, parts_total = 0, 0, 0
    all_joined = all_fit = all_named = all_heads = True
    for case in range(160):
        n_items = rnd.choice([1, 2, 3, 5, 8, 13, 30])
        sizes = [rnd.choice([0, 1, 50, 400, 3000, 12000, 45000, 120000, 195000]) for _ in range(n_items)]
        items = [rand_text(rnd, s) for s in sizes]
        window = rnd.choice([MIN_WINDOW, 3000, 9000, 45000, 90000, 120000])
        first_w = rnd.choice([MIN_WINDOW, 4000, 45000, 90000, 150000]) if with_first else None
        sep = rnd.choice(["\n", "\n\n"])
        p = MemoryPager()
        p.set_window("r", window, how='recall_part with id "{id}" and part {n}', first=first_w)
        first = p.page(items, reader="r", sep=sep)
        whole = sep.join(items)
        if first["id"] is None:
            all_joined &= first["text"] == whole and len(whole) <= (first_w or window)
            continue
        cases += 1
        texts = read_all(p, first)
        parts_total += len(texts)
        bodies, ok_fit, ok_named, ok_heads = [], True, True, True
        rec = p._held["r"][first["id"]]
        for k, t in enumerate(texts, 1):
            head, body, tail = split_part(t)
            bodies.append(body)
            room = first_w if (k == 1 and first_w) else window
            ok_fit &= len(t) <= room
            worst_over = max(worst_over, len(t) - room)
            a, b = rec["bounds"][k - 1]
            ok_heads &= (f"part {k} of {len(texts)}" in head and f"characters {a + 1:,} to {b:,}" in head
                         and (f'part {k + 1}' in tail if k < len(texts) else "the last" in tail))
            if first_w and first_w != window:
                ok_heads &= f"({first_w:,} for the first part, {window:,} for each part after it)" in head
            want = {i + 1 for i, (s, ln) in enumerate(zip(rec["starts"], rec["lens"]))
                    if (ln == 0 and a <= s < b) or (ln > 0 and s < b and s + ln > a)}
            ok_named &= mentioned(head) == want
        all_joined &= "".join(bodies) == whole
        all_fit &= ok_fit
        all_named &= ok_named
        all_heads &= ok_heads
    how = "with a first part of its own size" if with_first else "one size for every part"
    check(cases > 100, f"{how}: {cases} random results needed parts ({parts_total} parts in all)")
    check(all_joined, f"{how}: joined, the parts are each result character for character (emoji, CJK, CR LF, no line breaks)")
    check(all_fit, f"{how}: every part, notes included, fits its reading (closest: {-worst_over} characters to spare)")
    check(all_heads, f"{how}: each part's notes give its number, its exact character range and where the next part is")
    check(all_named, f"{how}: each part's notes name exactly the memories it holds, whole or in pieces")


random_results(20261222, with_first=False)
random_results(20261223, with_first=True)
rnd = random.Random(20261222)

# ── 3. breaks fall between memories when every memory fits a part ─────────
p = MemoryPager()
p.set_window("r", 45000)
items = [f"- [2026-12-{d:02d}] User: question {d}\n  You: " + "answer line\n" * rnd.randint(50, 2500) for d in range(1, 31)]
first = p.page(items, reader="r")
rec = p._held["r"][first["id"]]
starts = set(rec["starts"])
check(all(a in starts for a, b in rec["bounds"]), f"{first['parts']} parts, each starting at the start of a memory")

# ── 4. one memory far bigger than the window (the 195K claude.ai exchange) ─
p = MemoryPager()
p.set_window("claude-recall", 45000, how='recall_part with id "{id}" and part {n}')
huge = "- [2026-07-08] User: [claude.ai chat] " + ("a long pasted page of search results\n" * 5300)
items = ["- [2026-12-22] User: small one\n  You: fine", huge, "- [2026-12-21] User: after\n  You: ok"]
first = p.page(items, reader="claude-recall", kind="Recall result")
texts = read_all(p, first)
heads = [split_part(t)[0] for t in texts]
check(first["parts"] == len(texts) >= 5, f"{len(huge):,}-character memory: {first['parts']} parts of at most 45,000")
check("memory 1 whole" in heads[0] and "the start of memory 2, which runs on into part" in heads[0],
      "part 1: memory 1 whole and the start of memory 2")
check(all("a middle piece of memory 2" in h for h in heads[1:-1]), "the parts between hold middle pieces of memory 2")
check("the end of memory 2" in heads[-1] and "memory 3 whole" in heads[-1], "the last part: the end of memory 2 and memory 3")
check(f'Part 2: recall_part with id "{first["id"]}" and part 2.' in texts[0], "part 1 says how the reader asks for part 2")
check("".join(split_part(t)[1] for t in texts) == "\n".join(items), "joined: the result exactly")
print("    part 1 notes:", heads[0])
print("    part 1 end:  ", split_part(texts[0])[2])

# ── 5. asking for parts that are not there ─────────────────────────────────
check("no part 99" in p.part(first["id"], 99) and "no part 0" in p.part(first["id"], 0), "a part number out of range says the range")
check("no paged result" in p.part(p._tag + "-999", 1), "an id this process never made says so")
check("before a restart" in p.part("ffff-1", 1), "an id from another process says it may predate a restart")
p2 = MemoryPager(keep_per_reader=2)
p2.set_window("r", 3000)
ids = [p2.page(["z" * 10000], reader="r")["id"] for _ in range(3)]
check("no longer held" in p2.part(ids[0], 2) and "[" in p2.part(ids[2], 2), "past the newest kept, an old result says it is no longer held")
check(p2.part(ids[1], 2) == p2.part(ids[1], 2), "a part can be read again, the same each time")

# ── 6. part 1 by one way, the rest by another (Claude's block: 90,000 on the prompt, 45,000 per tool result) ──
p = MemoryPager()
p.set_window("block", 45000, how='recall_part with id "{id}" and part {n}', noun=("entry", "entries"), first=90000)
fits_first = ["e" * 40000, "f" * 40000]
r = p.page(fits_first, reader="block")
check(r["id"] is None and r["text"] == "\n".join(fits_first),
      "80,001 characters: more than a later part holds but within the first reading, so it comes whole")
block = ([f"- [2026-12-22] recent {i}\n  You: " + "line of an answer\n" * 900 for i in range(6)]
         + ["- [2026-03-07] User: [claude.ai chat]\n  You: " + "search result text\n" * 3600]
         + [f"- [2026-11-{i:02d}] related {i}\n  You: " + "words\n" * 1500 for i in range(1, 12)])
first = p.page(block, reader="block", kind="Memory block")
texts = read_all(p, first)
head1 = split_part(texts[0])[0]
check(45000 < len(texts[0]) <= 90000, f"part 1 uses the first reading: {len(texts[0]):,} characters (at most 90,000)")
check(all(len(t) <= 45000 for t in texts[1:]), f"parts 2–{len(texts)} each fit one tool result: "
      + ", ".join(f"{len(t):,}" for t in texts[1:]))
check("(90,000 for the first part, 45,000 for each part after it)" in head1, "the notes give both sizes")
check("".join(split_part(t)[1] for t in texts) == "\n".join(block), "joined: the block exactly")
print("    part 1 notes:", head1)
p.set_window("same", 45000)
r_same = p.page(block, reader="same")
check("more than the 45,000 one reading holds" in r_same["text"].split("\n", 1)[0],
      "a reader with one size keeps the notes as before")

# ── 7. through the API, on a throwaway store ───────────────────────────────
store = tempfile.mkdtemp(prefix="asmc-pager-test-")
os.environ["ASMC_STORE_DIR"] = store
try:
    with contextlib.redirect_stdout(io.StringIO()):
        from ASMC_API import create_memory
        mem = create_memory(max_entries=10, db_path=store)
    mem.set_window("loop", 4000, how="more of {id}, part {n}")
    r1 = mem.page(["short"], reader="loop")
    r2 = mem.page(["m" * 6000, "n" * 100], reader="loop", kind="Recall result")
    check(r1["text"] == "short" and r1["id"] is None, "API: a result that fits comes back as given")
    whole = "m" * 6000 + "\n" + "n" * 100
    got = [r2["text"]] + [mem.page_part(r2["id"], n) for n in range(2, r2["parts"] + 1)]
    check("".join(split_part(t)[1] for t in got) == whole and all(len(t) <= 4000 for t in got),
          f"API: page and page_part read a {len(whole):,}-character result in {r2['parts']} parts of at most 4,000")
    check(not os.path.exists(os.path.join(store, "pages")) and r2["id"] not in str(os.listdir(store)),
          "API: nothing about paging is written into the store")
    mem.set_window("prompt", 3000, first=6000)
    r3 = mem.page(["p" * 5000], reader="prompt")
    r4 = mem.page(["q" * 9000, "r" * 4000], reader="prompt")
    got = [r4["text"]] + [mem.page_part(r4["id"], n) for n in range(2, r4["parts"] + 1)]
    check(r3["id"] is None and len(got[0]) <= 6000 and all(len(t) <= 3000 for t in got[1:])
          and "".join(split_part(t)[1] for t in got) == "q" * 9000 + "\n" + "r" * 4000,
          f"API: set_window(first=) gives part 1 its own size ({len(got[0]):,}, then "
          + ", ".join(f"{len(t):,}" for t in got[1:]) + ")")
finally:
    shutil.rmtree(store, ignore_errors=True)

print()
print("all checks passed" if not FAILS else f"{len(FAILS)} FAILED")
sys.exit(1 if FAILS else 0)
