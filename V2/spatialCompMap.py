import bisect
import json
import os
from datetime import datetime, timezone, date
from spatialValenceCompute import spatialValenceCompute


class spatialCompMap:
    """
    SCM anchor factory.
    Anchors are permanent fixtures stored directly in LTM (FAISS + LMDB).
    They act as gravitational nodes — memories cluster around them in semantic
    space and they link to adjacent anchors forming a navigational graph.

    Anchor memory object layout:
        inputText      = location_type label
        inputPos       = node_pos  (stable 6D semantic coord)
        responseText   = location_type label
        responsePos    = node_pos  (indexed in LTM FAISS)
        linkedMemories = []        (not used — memories find anchors via FAISS)
        linked_anchors = [ltm_id, ...]  structural graph edges
        metaDataTag    = { type, cluster_id, coords, entities,
                           visit_count, valence_sum, aggregate_valence }
        timeDate       = creation timestamp
    """

    def __init__(self, ltm):
        self._ltm = ltm
        self._svc = spatialValenceCompute()
        print(f"initialized {self.__class__.__name__}")

    # --- public API ---

    def createAnchor(self, cluster_id: str, coords: dict,
                     location_type: str = "",
                     entities: list = None,
                     prev_anchor_id: int = None) -> int:
        """
        Create a new anchor and store it permanently in LTM.
        Returns the assigned LTM integer ID.
        """
        node_pos = list(self._svc.computeSpatialValence(location_type) if location_type else [0.0] * 6)
        now      = datetime.now(timezone.utc).isoformat()

        anchor = {
            "inputText":       location_type,
            "inputPos":        node_pos,
            "responseText":    location_type,
            "responsePos":     node_pos,
            "prevPos":         None,
            "linkedMemories":  [],
            "linked_anchors":  [],
            "metaDataTag": {
                "type":               "scm_anchor",
                "cluster_id":         cluster_id,
                "coords":             coords,
                "entities":           entities or [],
                "visit_count":        0,
                "valence_sum":        0.0,
                "aggregate_valence":  0.0,
            },
            "timeDate": now,
        }

        if prev_anchor_id is not None:
            prev = self._ltm.fetchById(prev_anchor_id)
            if prev:
                anchor["prevPos"] = prev["responsePos"]

        ltm_id = self._ltm.addMemory(anchor)
        anchor["metaDataTag"]["ltm_id"] = ltm_id   # stamp own ID for chain traversal
        self._ltm.updatePayload(ltm_id, anchor)

        if prev_anchor_id is not None:
            self.linkAnchors(prev_anchor_id, ltm_id)

        return ltm_id

    def linkAnchors(self, ltm_id_a: int, ltm_id_b: int):
        """Bidirectional structural link between two anchors."""
        for src, dst in [(ltm_id_a, ltm_id_b), (ltm_id_b, ltm_id_a)]:
            data = self._ltm.fetchById(src)
            if data and dst not in data.get("linked_anchors", []):
                data.setdefault("linked_anchors", []).append(dst)
                self._ltm.updatePayload(src, data)

    def visitAnchor(self, ltm_id: int, valence: float = 0.0):
        """Record a visit — update visit_count and rolling valence."""
        data = self._ltm.fetchById(ltm_id)
        if not data:
            return
        meta = data["metaDataTag"]
        meta["visit_count"]       += 1
        meta["valence_sum"]       += valence
        meta["aggregate_valence"]  = meta["valence_sum"] / meta["visit_count"]
        self._ltm.updatePayload(ltm_id, data)

    def getAnchor(self, ltm_id: int) -> dict:
        return self._ltm.fetchById(ltm_id)

    def isAnchor(self, memory: dict) -> bool:
        return memory.get("metaDataTag", {}).get("type") == "scm_anchor"

    # --- time chain (2026-12-31) ---
    # One anchor per day the store holds memories, linked to the day before, the
    # same way place anchors link. Memory ids are given out in the order memories
    # reach long-term memory, so a day is the id range from its first_id to the
    # next day's: no memory is rewritten or tagged, old or new.

    DAY_CLUSTER = "day"

    @staticmethod
    def _local_day(time_date: str) -> str:
        try:
            return datetime.fromisoformat(time_date).astimezone().date().isoformat()
        except (TypeError, ValueError):
            return ""

    def _chain_path(self) -> str:
        return os.path.join(self._ltm.ltm_dir, "day_chain.json")

    def _save_chain(self):
        tmp = self._chain_path() + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self._chain, f)
        os.replace(tmp, self._chain_path())

    def day_chain(self) -> list:
        """[[day, first_id, anchor_id], ...] oldest first. Built from the store
        the first time it is asked for, if the store has none yet."""
        if getattr(self, "_chain", None) is None:
            if os.path.exists(self._chain_path()):
                self._chain = json.load(open(self._chain_path()))
            else:
                self._chain = []
                self.buildDayChain()
        return self._chain

    def _add_day(self, day: str, first_id: int):
        prev = self._chain[-1][2] if self._chain else None
        aid = self.createAnchor(self.DAY_CLUSTER, {"day": day, "first_id": int(first_id)},
                                location_type=f"the day of {day}", prev_anchor_id=prev)
        self._chain.append([day, int(first_id), aid])
        self._save_chain()

    def _day_of_id(self, mem_id: int, top: int):
        """Day of the first real memory at or after mem_id (anchors and gaps skipped)."""
        for i in range(mem_id, top):
            m = self._ltm.fetchById(i)
            if m and not self.isAnchor(m):
                return self._local_day(m.get("timeDate", "")), i
        return "", top

    LINEAR_BACKFILL = 100_000   # stores up to this size are read once in id order

    def buildDayChain(self) -> int:
        """Backfill the chain for a store that has memories but no chain. A day is
        the days the store received memories, so a memory imported with an old
        date counts on the day it arrived: the chain follows the latest day seen
        so far in id order. A store up to LINEAR_BACKFILL is read once in id order;
        a bigger one is searched, a binary search per day boundary (a few dozen
        reads a day), which assumes its ids already run in time order."""
        top = self._ltm._next_id
        if top <= self.LINEAR_BACKFILL:
            made, latest = 0, ""
            for i in range(top):
                m = self._ltm.fetchById(i)
                if not m or self.isAnchor(m):
                    continue
                d = self._local_day(m.get("timeDate", ""))
                if d and d > latest:
                    latest = d
                    self._add_day(d, i)
                    made += 1
            return made
        cur_day, cur = self._day_of_id(0, top)
        made = 0
        while cur < top and cur_day:
            self._add_day(cur_day, cur)
            made += 1
            lo, hi = cur, top          # find the first id whose day is later than cur_day
            while lo < hi:
                mid = (lo + hi) // 2
                d, at = self._day_of_id(mid, top)
                if d and d <= cur_day:
                    lo = at + 1
                else:
                    hi = mid
            cur_day, cur = self._day_of_id(lo, top)
        return made

    def noteDay(self, memory: dict):
        """Called after a memory reaches long-term memory: the first memory of a
        new day starts that day's anchor."""
        if self.isAnchor(memory):
            return
        mem_id = memory.get("metaDataTag", {}).get("ltm_id")
        day = self._local_day(memory.get("timeDate", ""))
        if mem_id is None or not day:
            return
        chain = self.day_chain()
        if not chain or day > chain[-1][0]:
            self._add_day(day, mem_id)

    def day_starts(self) -> list:
        """[(day, first_id), ...] oldest first, for recall."""
        return [(d, f) for d, f, _ in self.day_chain()]


if __name__ == "__main__":
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from longTermMemory import longTermMemory
    from memorySpatial import memorySpatial

    _ltm = longTermMemory()
    _ltm._clear()
    _scm = spatialCompMap(_ltm)
    _ms  = memorySpatial()

    # build a linear anchor chain: reception → ward_7 → surgery → icu
    print("\nCreating anchor chain...")
    a_reception = _scm.createAnchor("hospital", {"room": "reception"}, "reception area")
    a_ward      = _scm.createAnchor("hospital", {"room": "ward_7"},    "ward seven",
                                    prev_anchor_id=a_reception)
    a_surgery   = _scm.createAnchor("hospital", {"room": "surgery"},   "surgery theatre",
                                    prev_anchor_id=a_ward)
    a_icu       = _scm.createAnchor("hospital", {"room": "icu"},       "intensive care unit",
                                    prev_anchor_id=a_surgery)

    # also link ward directly to icu (shortcut — staff move between them often)
    _scm.linkAnchors(a_ward, a_icu)

    for aid, label in [(a_reception,"reception"), (a_ward,"ward_7"),
                       (a_surgery,"surgery"), (a_icu,"icu")]:
        anchor = _scm.getAnchor(aid)
        meta   = anchor["metaDataTag"]
        print(f"  id={aid:2d}  {label:12s}  node_pos={anchor['inputPos']}  "
              f"linked_anchors={anchor['linked_anchors']}")

    # add some memories near ward_7 (same semantic space as "ward seven")
    print("\nAdding memories near ward_7...")
    ward_anchor = _scm.getAnchor(a_ward)
    WARD_MEMS = [
        ("she is running a high fever",       "we will get her on fluids"),
        ("blood pressure is dropping fast",   "prepare the crash cart"),
        ("she is going into cardiac arrest",  "starting compressions now"),
    ]
    for inp, resp in WARD_MEMS:
        mem = _ms.buildMemoryObject(inputText=inp, responseText=resp,
                                    metaDataTag={"scm_anchor_id": a_ward})
        _ltm.addMemory(mem)

    # record visits
    _scm.visitAnchor(a_ward, valence=-0.6)
    _scm.visitAnchor(a_ward, valence=-0.8)
    updated = _scm.getAnchor(a_ward)
    print(f"  ward_7 visits={updated['metaDataTag']['visit_count']}  "
          f"valence={updated['metaDataTag']['aggregate_valence']:+.2f}")

    # query near "cardiac arrest chest pain" — should surface anchor + memories
    print(f"\nQuerying 'cardiac arrest chest pain' (k=6)...")
    result = _ltm.queryMemory(_ms._svc.computeSpatialValence("cardiac arrest chest pain"), k=6)
    for m in result["direct"]:
        t = m["metaDataTag"].get("type", "memory")
        print(f"  [{t:10s}] {m['inputText']}  linked_anchors={m.get('linked_anchors', [])}")
