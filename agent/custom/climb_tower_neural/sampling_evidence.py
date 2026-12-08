"""Recorded recognition evidence and the inventory reconstructed from it."""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
import uuid

from .critic.rules import BATTLE_FLOORS
from .name_matching import identity_key, is_anonymous_non_target
def observation_signature(value):
    """Compare game readings without a fresh acquisition's bookkeeping."""
    if isinstance(value, dict):
        return {key: observation_signature(item) for key, item in value.items()
                if key not in {"timestamp", "observed_at", "revision"} and not key.endswith("_revision")}
    if isinstance(value, list):
        return [observation_signature(item) for item in value]
    return value
from .note_research_projection import COMBINED_OBSERVATION, combined_interval_basis
from .research_compaction import snapshot
from .session import LINK_FIELDS


def planned_combined_interval(value):
    """The explicit stable-page policy excludes inseparable source statistics."""
    sources = value.get("mixed_sources")
    if (not isinstance(sources, list) or len(sources) < 2
            or not all(isinstance(source, dict) and source.get("operation_id")
                       and source.get("source_type") in {"event", "battle", "buy"}
                       for source in sources)):
        return False
    keys = [(source["source_type"], str(source["operation_id"])) for source in sources]
    if len(set(keys)) != len(keys):
        return False
    basis = value.get("interval_basis")
    # Earlier journals used this label for either order of event/battle.
    legacy_event_battle = (basis == "event_then_battle_without_intermediate_capture"
                          and {source["source_type"] for source in sources} == {"event", "battle"})
    return (value.get("source_type") == "combined_interval"
        and value.get("reason") == COMBINED_OBSERVATION
        and (basis == combined_interval_basis(source["source_type"] for source in sources) or legacy_event_battle)
        and value.get("independently_observed") is False
        and value.get("analysis_eligible") is False
        and value.get("probability_eligible") is False
        and value.get("analysis_exclusion_reason") == "combined_sources_not_separable")


def reused_interval_components(records):
    """Locate sources claimed again after their earlier interval was closed."""
    closed, reused = {}, []
    for row in records:
        if row.get("event_type") != "note_delta":
            continue
        combined = planned_combined_interval(row)
        sources = row["mixed_sources"] if combined else [row]
        duplicates = []
        for source in sources:
            key = source.get("source_type"), str(source.get("operation_id"))
            if combined and key in closed:
                duplicates.append(dict(source_type=key[0], operation_id=source["operation_id"],
                    previous_record_id=closed[key]))
            if source.get("operation_id"):
                closed[key] = row["record_id"]
        if duplicates:
            reused.append((row, duplicates))
    return reused


def battle_floor_outside_route(value):
    floor = value.get("floor")
    return (value.get("source_type") == "battle" and value.get("floor_complete") is True
            and isinstance(floor, int) and not isinstance(floor, bool) and floor not in BATTLE_FLOORS)


@dataclass
class ReadEvidence:
    kind: str
    links: dict = field(default_factory=dict)
    recognitions: list = field(default_factory=list)

    def recognition_by_id(self, reco_id):
        if reco_id is None:
            return None
        return next((r for r in reversed(self.recognitions) if r.get("native_reco_id") == reco_id), None)

    def matching(self, node, roi=None):
        nodes = (node,) if isinstance(node, str) else node
        return [r for r in self.recognitions if r["node_name"] in nodes
                and (roi is None or r["roi"] == list(roi))]

    def matching_within(self, node, roi):
        x, y, width, height = roi
        return [r for r in self.matching(node) if r.get("roi")
                and x <= r["roi"][0] and y <= r["roi"][1]
                and r["roi"][0] + r["roi"][2] <= x + width
                and r["roi"][1] + r["roi"][3] <= y + height]

    @property
    def record_ids(self):
        return [r["record_id"] for r in self.recognitions]


class _RecognitionContext:
    """A view passed only to our callbacks; the actual Maa Context is untouched."""
    __slots__ = ("_context", "_reads")

    def __init__(self, context, reads):
        self._context = context
        self._reads = reads

    def __getattr__(self, name):
        return getattr(self._context, name)

    def for_callback(self, context):
        return _RecognitionContext(context, self._reads)

    def run_recognition(self, entry, *args, **kwargs):
        result = self._context.run_recognition(entry, *args, **kwargs)
        if isinstance(entry, str) and "星塔" in entry:
            self._reads.record(entry, args, kwargs, result)
        return result


class ReadCapture:
    """Keep raw OCR evidence local to a nested read on the Pipeline thread."""

    def __init__(self, session, active):
        self.session = session
        self._active = active
        self._read = ContextVar("tower_sampling_read", default=None)

    def context(self, context):
        return context if isinstance(context, _RecognitionContext) else _RecognitionContext(context, self)

    def new(self, kind, **links):
        parent = self.current
        inherited = dict(parent.links) if parent else {}
        inherited.update(self.session.current_action_links)
        inherited.update({key: value for key, value in links.items() if key in LINK_FIELDS})
        return ReadEvidence(kind, inherited)

    @property
    def current(self):
        return self._read.get()

    @contextmanager
    def capture(self, kind=None, *, read=None, **links):
        read = read if read is not None else self.new(kind, **links)
        token = self._read.set(read)
        try:
            yield read
        finally:
            self._read.reset(token)

    def record(self, entry, args, kwargs, result):
        read = self.current
        if read is None or not self._active():
            return
        raw = snapshot(result)
        override = kwargs.get("pipeline_override", args[1] if len(args) > 1 else {})
        node = override.get(entry, {}) if isinstance(override, dict) else {}
        roi = node.get("recognition", {}).get("param", {}).get("roi")
        native_reco_id = raw.get("reco_id") if isinstance(raw, dict) else None
        if native_reco_id is None:
            native_reco_id = getattr(result, "reco_id", None)
        # OCR attempts support the current read in memory. Persist its game
        # value and quality at the business boundary, rather than every poll.
        record_id = uuid.uuid4().hex
        read.recognitions.append(dict(record_id=record_id, node_name=entry, roi=roi, raw_result=raw,
                                      native_reco_id=native_reco_id))

def raw_ocr(records):
    return [item for r in records for item in (r["raw_result"] or {}).get("all_results", [])]


class ObservedInventory:
    """Inventory reconstructed only from a fresh start and confirmed take actions.

    This research projection is separate from the model's confirmed holdings.
    Completeness describes this observation history, never an independently
    read bag or a server response.
    """
    def __init__(self, full_start=False):
        self.items = {}
        # Audit levels can be read from offers. Keep them separate from confirmed holdings.
        self._audit_levels = {}  # identity -> (last clear level, still exact)
        self.anonymous = Counter()
        self.bag_initialized = False
        self.complete = full_start
        self.issues = [] if full_start else [dict(reason="run_start_not_observed")]

    def initialize_bag_inventory(self, rows):
        self.items, self.anonymous = {}, Counter()
        unresolved = []
        for row in rows:
            if row.get("provisional") or row.get("identity_inferred"):
                row = dict(row, identity_inferred=True, identity_confirmed=False)
                unresolved.append(identity_key(row))
            identity = identity_key(row)
            kind = row["rarity_class"]
            if identity is None or is_anonymous_non_target(row):
                self.anonymous[row["role"], kind, row["level"]] += row.get("count", 1)
            else:
                self.items[identity] = dict(row, canonical_rarity=kind, core=kind == "core",
                    level_after=row["level"], inventory_basis="visible_bag_level_OCR")
        self._audit_levels = {identity: (row["level"], True) for identity, row in self.items.items()}
        self.complete, self.issues = True, []
        if unresolved:
            self.uncertain("bag_identity_unconfirmed", identities=unresolved)
        self.bag_initialized = True

    def uncertain(self, reason, **details):
        self.complete = False
        issue = dict(reason=reason, **details)
        if issue not in self.issues:
            self.issues.append(issue)

    def audit(self, candidates, offer_id):
        conflicts = []
        for p in candidates:
            identity, before = identity_key(p), p.get("level_before", -1)
            if (p.get("recognition_status") == "unresolved" or p.get("identity_inferred")
                    or identity is None or before is None or before < 0):
                continue
            anonymous = self.anonymous[p.get("role"), p.get("canonical_rarity"), before]
            fallback = before if anonymous else 0 if self.complete else None
            expected, exact = self._audit_levels.get(identity, (fallback, True))
            if not exact and before >= expected:
                self._audit_levels[identity] = (before, True)
            elif expected is not None and before != expected:
                conflict = dict(potential_id=identity, history_level=expected, card_level_before=before)
                conflicts.append(conflict)
                self.uncertain("card_level_disagrees_with_history", offer_id=offer_id, **conflict)
        return conflicts

    def confirm(self, selected, record_id):
        identity = identity_key(selected)
        level = selected.get("level_after", selected.get("new_level", -1))
        if (selected.get("recognition_status") == "unresolved" or selected.get("identity_inferred")
                or identity is None or level is None or level < 1 or selected.get("role") not in (1, 2, 3)
                or selected.get("canonical_rarity") not in ("core", "rare", "common") or selected.get("core") is None):
            if selected.get("identity_inferred"):
                candidates = {identity, *selected.get("id_candidates", ()),
                              *selected.get("local_identity_candidates", ())}
                for key in candidates.intersection(self._audit_levels):
                    last_level, _ = self._audit_levels[key]
                    self._audit_levels[key] = (last_level, False)
            self.uncertain("selected_potential_unresolved", confirmation_record_id=record_id)
            return False
        row = dict(selected, level=level, confirmation_record_id=record_id,
                   level_basis=selected.get("level_basis", "card_level_OCR"))
        bucket = selected["role"], selected["canonical_rarity"], selected.get("level_before")
        if is_anonymous_non_target(selected):
            if selected.get("level_before", 0) > 0 and self.anonymous[bucket] > 0:
                self.anonymous[bucket] -= 1
            self.anonymous[selected["role"], selected["canonical_rarity"], level] += 1
            return True
        if identity not in self.items and self.anonymous[bucket]:
            self.anonymous[bucket] -= 1
        self.items[identity] = row
        self._audit_levels[identity] = (level, True)
        return True

    def owned_history_fields(self):
        return dict(owned_complete=self.complete,
                    owned_basis="bag_OCR_and_UI_confirmed_selection_history" if self.bag_initialized else "fresh_start_and_UI_confirmed_selection_history",
                    owned_issues=deepcopy(self.issues))

    def fields(self):
        owned = [dict(p) for _, p in sorted(self.items.items(), key=lambda row: str(row[0]))]
        anonymous = [dict(role=role, rarity_class=kind, canonical_rarity=kind, level=level,
                         count=count, core=kind == "core", potential_id=None, local_identity=None,
                         anonymous=True, target_level=0)
                     for (role, kind, level), count in sorted(self.anonymous.items()) if count]
        counts = []
        for role in (1, 2, 3):
            members = [p for p in owned+anonymous if p["role"] == role]
            noncore = [p for p in members if not p["core"]]
            counts.append(dict(role=role, core_count=sum(p.get("count", 1) for p in members if p["core"]),
                               noncore_level_sum=sum(p["level"]*p.get("count", 1) for p in noncore)))
        return dict(owned=owned, owned_anonymous=anonymous, **self.owned_history_fields(),
                    owned_counts=counts)
