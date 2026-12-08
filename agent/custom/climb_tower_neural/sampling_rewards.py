"""Reward pages and event links retained by the research recorder."""
from copy import deepcopy
from dataclasses import dataclass, replace
import uuid

from .critic.rules import MAX_POTENTIAL_LEVEL, shared_enhancement_bonus
from .event_rules import has_potential_reward
from .language import catalog_name_field
from .name_matching import NameMatch, clean_name, identity_key
from .observation import require_potential_identity
from .potential_catalogue import PotentialNameIndex
from .provisional_cards import CardBinding
from .research_compaction import snapshot
from .sampling_evidence import raw_ocr


def _match_unbound_title(name, rarity, role, name_field, name_index, known_fallback):
    if name_index is None:
        return NameMatch((), "unresolved", 0.)
    resolution = name_index.match_observed(name, role=role or None, rarity=rarity, name_field=name_field)
    if known_fallback and len(resolution.items) != 1 and role in name_index.local_roles:
        item = require_potential_identity(name, name_index.known_candidates(name, role=role, rarity=rarity))
        return replace(resolution, items=(item,))
    return resolution


def _candidate_identity(potential, name_field, name_index, known_fallback, name_readings,
                        binding: CardBinding | None):
    value = snapshot(potential)
    row = {key: value[key] for key in ("index", "name", "rarity", "old_level", "new_level") if key in value}
    role = getattr(getattr(potential, "trekker", None), "index", -1) + 1
    runtime_item = False
    runtime_status = runtime_basis = None
    if binding is None:
        resolution = _match_unbound_title(row.get("name", ""), row.get("rarity"), role,
                                          name_field, name_index, known_fallback)
    elif binding.catalogue_match is not None:
        resolution = binding.catalogue_match
    else:
        resolution = NameMatch(binding.items, "runtime_resolved_item", 1.)
        runtime_item = True
        runtime_status, runtime_basis = binding.runtime_status, binding.method
    runtime_unconfirmed = runtime_item and runtime_status != "confirmed"
    matches = resolution.items
    item = matches[0] if len(matches) == 1 and not runtime_unconfirmed else None
    resolved_role = item["role"] if item else role or None
    core = row.get("rarity") == "core"
    before, after = row.get("old_level"), row.get("new_level")
    before = before if before is not None and before >= 0 else None
    after = after if after is not None and after >= 1 else None
    # Fragments belong to one OCR result; repeated reads are independent evidence.
    name = clean_name(row.get("name"))
    sources = [reading.get("raw_result") or {} for reading in name_readings]
    name_complete = bool(name and sources and len(name) >= len(resolution.matched_alias) and all(
        source.get("hit") and name == clean_name(" ".join(r.get("text", "") for r in source.get("filtered_results", [])))
        for source in sources))
    name_confidence = min((r.get("score", 0.) for source in sources
                           for r in source.get("filtered_results", [])), default=None)
    validated = bool(item and role in (1, 2, 3) and resolution.method == "closest_name"
                     and resolution.similarity >= resolution.minimum_similarity
                     and resolution.similarity_gap >= resolution.minimum_gap
                     and name_complete and name_confidence >= .85)
    row.update(potential_id=item.get("potential_id") if item else None,
               local_identity=item.get("local_identity") if item else None,
               local_identity_namespace=item.get("local_identity_namespace") if item else None,
               catalog_id_namespace=item.get("catalog_id_namespace") if item else None,
               character_id=item.get("character_id") if item else None,
               role=resolved_role,
               target_level=item["target_level"] if item else None,
               identity_basis=(item.get("identity_basis") or resolution.method + ("_and_role" if role else "_unique_in_party")) if item else "unresolved",
               identity_inferred=runtime_unconfirmed or bool(item and resolution.method == "closest_name" and not validated),
               identity_match_validated=validated,
               identity_matched_alias=resolution.matched_alias or None,
               identity_runner_up_similarity=resolution.runner_up_similarity,
               identity_similarity_gap=resolution.similarity_gap,
               identity_minimum_similarity=resolution.minimum_similarity,
               identity_minimum_gap=resolution.minimum_gap,
               identity_name_input_complete=name_complete,
               identity_name_min_confidence=name_confidence,
               id_candidates=[m["potential_id"] for m in matches if m.get("potential_id") is not None],
               local_identity_candidates=[m["local_identity"] for m in matches if m.get("local_identity")],
               canonical_rarity=item["rarity_class"] if item else None,
               trekker_index=resolved_role-1 if resolved_role else None, core=core,
               level_before=before, offered_level_after=after,
               level_after=min(after, 1 if core else MAX_POTENTIAL_LEVEL) if after is not None else None,
               level_delta=after-before if after is not None and before is not None else None,
               level_basis="Maa_core_0_to_1_convention" if core else "card_level_OCR")
    if runtime_status is not None:
        row.update(identity_runtime_status=runtime_status, identity_runtime_basis=runtime_basis)
    return row

def reward_candidates(data, read, language, name_index: PotentialNameIndex | None, *, known_fallback=False):
    """Classify each offer against its own name and level recognition evidence."""
    name_node = "星塔_神经网络_潜能_识别潜能名称"
    name_results = read.matching(name_node)
    level_nodes = ("星塔_神经网络_潜能_识别潜能等级", "星塔_神经网络_潜能_识别潜能等级后值")
    levels = read.matching(level_nodes)
    name_field = catalog_name_field(language)
    bindings = getattr(data, "bindings", ())
    candidates = []
    for slot, potential in enumerate(data.potentials):
        name_roi = getattr(potential, "core_potential_name_roi" if potential.rarity == "core" else "general_potential_name_roi", None)
        level_roi = getattr(potential, "general_potential_level_roi", None)
        def adjusted(roi):
            if roi is None:
                return None
            x, y, width, height = roi
            return [x, max(0, y-data.params.selected_potential_offset) if potential.selected else y, width, height]
        name_roi, level_roi = adjusted(name_roi), adjusted(level_roi)
        name = read.matching_within(name_node, name_roi) if name_roi else name_results[slot:slot+1]
        level = read.matching_within(level_nodes, level_roi) if level_roi else levels[slot:slot+1]
        p = _candidate_identity(potential, name_field, name_index, known_fallback, name,
                                bindings[slot] if bindings else None)
        candidates.append(p)
        errors = []
        if identity_key(p) is None:
            errors.append("unresolved_identity")
        elif not p["identity_name_input_complete"]:
            errors.append("name_input_incomplete")
        if p["level_before"] is None or p["offered_level_after"] is None:
            errors.append("level_not_read")
        if p["canonical_rarity"] is not None and p["rarity"] != p["canonical_rarity"]:
            errors.append("rarity_catalog_conflict")
        p.update(slot=slot,
                 recognition_status="ok" if not errors else "unresolved",
                 recognition_errors=errors)
        if errors:
            p["unresolved_values"] = {key: list(dict.fromkeys(row.get("text", "") for row in raw_ocr(records)))
                for key, records in (("name", name), ("level", level)) if records}
    return candidates


@dataclass(frozen=True)
class ObservedOffer:
    event_type: str
    record: dict | None


class SamplingRewards:
    def __init__(self, session):
        self.session = session
        self.last_enhancement_take = (None, None)
        self.reset()

    def reset(self):
        self._offer_index = 0
        self.clear_active()

    def clear_active(self):
        self._chain = None
        self._selection = None
        self._event_records = None

    @property
    def active_offer_id(self):
        chain = self._active_chain()
        return chain["page"]["offer_id"] if chain and chain["page"] else None

    def _active_chain(self):
        return self._chain if self._chain and not self._chain["closed"] else None

    def operation_links(self, offer_id):
        chain = self._active_chain()
        chain_id = chain["reward_chain_id"] if chain else None
        source = deepcopy(chain["source_fields"]) if offer_id and chain else None
        return chain_id, source

    def selection_snapshot(self):
        return deepcopy(self._selection)

    def prepare_offer(self, source_raw, source, operation_id):
        chain = self._active_chain()
        if chain is None:
            chain = dict(reward_chain_id=uuid.uuid4().hex, source=source_raw,
                              page=None, refresh_operation_id=None, closed=False,
                              origin_operation_id=operation_id)
            self._chain = chain
        if chain["page"] is None:
            chain["source_fields"] = dict(source=source, source_attribution="Maa_attach_and_banner")
            event = self.event_context()
            pending = event and event.get("potential_reward_pending")
            if self._event_records:
                # Only the first recorded reward can consume this event link.
                self._event_records["potential_reward_pending"] = False
            if source == "unknown" and pending:
                selection = event["selection"]
                chain["source_fields"].update(source="event", source_inferred=True,
                    source_attribution="confirmed_event_choice_and_following_reward_page",
                    event_id=event["event_id"], source_event_id=event["event_id"],
                    source_evidence=dict(event_choice_record_id=selection["record_id"],
                        event_click_record_id=event["click_record_id"],
                        selected_box=selection["selected_box"], selected_text=selection["selected_text"],
                        displayed_consequence=selection["displayed_consequence"],
                        selection_basis="selected_box_in_observed_event_menu",
                        reward_page_basis="default_without_core_or_level_up_banner"))
            self._new_offer_page(chain)
        return dict(offer_id=chain["page"]["offer_id"], reward_chain_id=chain["reward_chain_id"])

    def close_event_reward(self):
        if self._event_records:
            self._event_records["potential_reward_pending"] = False
            self._event_records["reward_boundary_seen"] = True
        if self._chain and self._chain.get("source_fields", {}).get("source") == "event":
            self._chain["closed"] = True

    def _new_offer_page(self, chain):
        self._offer_index += 1
        previous = chain["page"]
        page = dict(offer_id=uuid.uuid4().hex, offer_index=self._offer_index,
                    refresh_index=previous["refresh_index"] + 1 if previous else 0,
                    refresh_parent_offer_id=previous["offer_id"] if previous else None,
                    refresh_operation_id=chain["refresh_operation_id"],
                    observation_count=0, fingerprint=None)
        chain["page"] = page
        return page

    def refresh(self, offer_id, operation_id):
        chain = self._chain
        if chain and chain["page"] and chain["page"]["offer_id"] == offer_id:
            chain["refresh_operation_id"] = operation_id
            return self._new_offer_page(chain)["offer_id"]

    def observe_offer(self, candidates, data, *, inventory):
        chain = self._chain
        page = chain["page"]
        offer_id = page["offer_id"]
        repeated = page["observation_count"] > 0
        event_type = "offer_reobserved" if repeated else "offer_observed"
        fingerprint = [(identity_key(p) or p["name"], p["role"], p["rarity"],
                        p["level_before"], p["offered_level_after"]) for p in candidates]
        consistent = not repeated or page["fingerprint"] == fingerprint
        if not repeated:
            page["fingerprint"] = fingerprint
        page["observation_count"] += 1
        page["candidates"] = deepcopy(candidates)
        conflicts = inventory.audit(candidates, offer_id)
        owned_history = inventory.owned_history_fields()
        signature = (candidates, consistent, conflicts, data.current_coin, data.refresh_cost, owned_history)
        if repeated and page.get("observed_signature") == signature:
            return ObservedOffer(event_type, None)
        page["observed_signature"] = deepcopy(signature)
        source_fields = deepcopy(chain["source_fields"])
        source_raw = data.params.potential_source
        read_complete = bool(candidates) and all(p["recognition_status"] == "ok" for p in candidates)
        bonus_fields = {}
        if source_raw == "enhance":
            bonus = None
            if read_complete and consistent and not conflicts:
                bonus = shared_enhancement_bonus((p["level_before"], p["offered_level_after"]) for p in candidates)
            bonus_fields = dict(visible_shared_bonus=bonus, probability_eligible=bonus is not None)
        # The model aligns the route after this offer read; its decision carries the floor.
        record = dict(offer_id=offer_id, offer_index=page["offer_index"], reward_chain_id=chain["reward_chain_id"],
            refresh_index=page["refresh_index"], refresh_parent_offer_id=page["refresh_parent_offer_id"],
            refresh_operation_id=page["refresh_operation_id"],
            page_generation_basis="successful_refresh" if page["refresh_index"]
                                  else "new_reward_after_confirmed_take_or_run_start",
            same_page_read_index=page["observation_count"], recognition_consistent=consistent,
            origin_operation_id=chain["origin_operation_id"],
            source_type=source_raw, **source_fields,
            level_upped=data.level_upped, core_potential=data.core_potential,
            candidates=candidates, candidate_read_complete=read_complete, candidates_complete=read_complete,
            recognition_status="ok" if read_complete and consistent else "unresolved",
            level_basis="Maa_core_0_to_1_convention" if data.core_potential else "card_level_OCR",
            inventory_conflicts=conflicts, **owned_history, **bonus_fields,
            main_trekker_index=0, trekker_index_basis="game_preset_party_roles",
            coin=data.current_coin, refresh_price=data.refresh_cost, floor=None,
            floor_basis="offer_recorded_before_action_route",
            preceding_event_id=self.event_context().get("event_id"),
            preceding_event_relation=("confirmed_event_choice_reward_chain" if source_fields["source"] == "event"
                                      else "last_observed_event_not_reward_attribution"))
        return ObservedOffer(event_type, record)

    def cache_selection(self, slot, offer_id, operation_id):
        chain = self._chain
        observed = next((p for p in chain["page"]["candidates"] if p["slot"] == slot), {})
        self._selection = dict(offer_id=offer_id, operation_id=operation_id,
            reward_chain_id=chain["reward_chain_id"], selected=dict(observed),
            source_type=chain["source"], **chain["source_fields"])

    def begin_selection_confirmation(self):
        if self._event_records:
            self._event_records["potential_reward_pending"] = False
        return self.selection_snapshot()

    def complete_selection(self, written_id):
        chain = self._chain
        if chain:
            if chain.get("source") == "enhance" and chain["reward_chain_id"] == self._selection["reward_chain_id"]:
                self.last_enhancement_take = chain["origin_operation_id"], written_id
            chain["closed"] = True
        self._selection = None

    def event_context(self):
        """Join runtime facts with optional research links without owning transitions."""
        event = self.session.event_snapshot()
        if event is None:
            return {}
        records = self._event_records or {}
        if records.get("event_id") != event["event_id"]:
            records = {}
        selection = event.get("selection")
        return dict(records, event_id=event["event_id"], clicked=event["clicked"],
                    selection=dict(selection, record_id=records.get("choice_record_id")) if selection else None)

    def observe_event_menu(self, observation):
        records = self._event_records or {}
        if (observation["repeated"] and records.get("event_id") == observation["event_id"]
                and not records.get("reward_boundary_seen")):
            return False
        if self._chain:
            self._chain["closed"] = True
        self._event_records = dict(event_id=observation["event_id"])
        return True

    def _records_for(self, event_id):
        if self._event_records is None or self._event_records["event_id"] != event_id:
            self._event_records = dict(event_id=event_id)
        return self._event_records

    def record_event_choice(self, selection, wallet_before, emit):
        records = self._records_for(selection["event_id"])
        records["wallet_before"] = wallet_before
        if selection["changed"] or "choice_record_id" not in records:
            records["choice_record_id"] = emit("event_choice", event_id=selection["event_id"],
                                               **selection["choice"])
        return records.get("choice_record_id")

    def record_event_click(self, event, evidence, emit):
        records = self._records_for(event["event_id"])
        records["click_record_id"] = emit("event_choice_click_observed", event_id=event["event_id"],
            event_choice_record_id=records.get("choice_record_id"), evidence=evidence, server_confirmed=False)
        selection = event.get("selection")
        mapping = event["choice"]["event_mapping"]
        records["potential_reward_pending"] = bool(selection and not records.get("reward_boundary_seen")
            and has_potential_reward(mapping["event"], mapping["option"]))
