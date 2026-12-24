"""Record and grade the quality of normalized game observations."""
from collections import defaultdict
from copy import deepcopy

from .critic.rules import BATTLE_ROUTE
from .note_research_projection import COMBINED_OBSERVATION, combined_interval_basis


QUALITY_RANK = {"valid": 0, "partial": 1, "suspect": 2, "invalid": 3}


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
            and isinstance(floor, int) and not isinstance(floor, bool) and floor not in BATTLE_ROUTE)


class ResearchQuality:
    def __init__(self):
        self.issues = {}
        self.record_quality = defaultdict(lambda: "valid")

    def issue(self, record_id, path, code, severity, evidence=None):
        self.issues[record_id, path, code] = dict(record_id=record_id, field_path=path,
            code=code, severity=severity, evidence=deepcopy(evidence or {}))
        current = self.record_quality[record_id]
        if QUALITY_RANK[severity] > QUALITY_RANK[current]:
            self.record_quality[record_id] = severity

    def inspect_quality(self, row, value, path=""):
        if row["event_type"] == "wallet_recognition_attempt":
            return  # Its original status is evidence; the grouped wallet carries quality.
        if (row["event_type"] == "exploration_start" and not path
                and value.get("start_status") == "awaiting_entry" and value.get("start_confirmation_record_id")):
            return  # Entry confirmation resolves this provisional empty history.
        if not isinstance(value, (dict, list)):
            return
        if isinstance(value, list):
            for index, item in enumerate(value):
                self.inspect_quality(row, item, f"{path}[{index}]")
            return
        # Only quality attached to observations; model flags describe inference.
        if path and any(part in path for part in ("state", "decision", "tracker", "maa_owned_cache",
                                                   "owned[", "owned_before[", "final_owned[")):
            return
        if value.get("reason") in {"floor_hud_not_displayed", "floor_hud_obscured", "inventory_layout_not_present"}:
            return
        rid = row["record_id"]
        if not path and row["event_type"] in {"note_source_started", "note_delta"} and battle_floor_outside_route(value):
            self.issue(rid, "floor", "battle_floor_outside_route", "suspect")
        for key, item in value.items():
            child = f"{path}.{key}" if path else key
            if key == "source_inferred" and item is True and value.get("source_attribution") == "confirmed_event_choice_and_following_reward_page":
                continue
            if key in {"identity_inferred", "source_inferred"} and item is True:
                self.issue(rid, child, key, "suspect")
            elif key == "recognition_status" and item not in (None, "ok", "complete", "confirmed"):
                severity = "invalid" if item == "invalid" else "suspect" if item == "conflict" else "partial"
                self.issue(rid, child, "recognition_" + str(item), severity)
            elif key == "owned_issues" and item:
                incomplete = all(issue.get("reason") in {"run_start_not_observed", "selected_potential_unresolved",
                                                         "take_not_confirmed", "journal_record_missing"} for issue in item)
                self.issue(rid, child, "incomplete_owned_history" if incomplete else "observation_conflict",
                           "partial" if incomplete else "suspect", {"values": item})
            elif key == "recognition_errors" and item:
                missing_only = all(error in {"unresolved_identity", "name_input_incomplete", "level_not_read"}
                                   for error in item)
                self.issue(rid, child, "incomplete_observation" if missing_only else "observation_conflict",
                           "partial" if missing_only else "suspect", {"values": item})
            elif key in {"conflicts", "inventory_conflicts",
                         "potential_counts_conflicts"} and item:
                self.issue(rid, child, "observation_conflict", "suspect", {"values": item})
            elif key in {"candidate_read_complete", "candidates_complete", "recognition_consistent",
                         "owned_complete", "inventory_complete", "supply_complete",
                         "potential_counts_complete", "shelf_generation_complete", "record_level_complete",
                         "selection_observation_complete", "ocr_complete"} and item is False:
                self.issue(rid, child, "incomplete_observation", "partial")
            elif key == "complete" and item is False and not path and row["event_type"].startswith("note_"):
                self.issue(rid, child, "incomplete_note_observation", "partial")
            elif key == "complete" and item is False and "observations" in path:
                self.issue(rid, child, "incomplete_observation", "partial")
            elif key in {"missing", "unknown_slots", "incomplete", "ocr_missing"} and item:
                self.issue(rid, child, "missing_observation", "partial", {"values": item})
            self.inspect_quality(row, item, child)
        if row["event_type"] == "offer_observed" and not path:
            if value.get("source") in (None, "", "unknown"):
                self.issue(rid, "source", "unknown_offer_source", "partial")
        if row["event_type"] == "runtime_recovery" and not path:
            reason = value.get("reason")
            if reason in {"wallet_delta_unattributed", "wallet_not_observed"}:
                self.issue(rid, "observed_coins", reason, "partial")
            elif reason == "shop_observation_incomplete":
                self.issue(rid, "missing", reason, "partial",
                           {key: value.get(key) for key in ("missing", "recovery_action", "continuation_basis")})
            elif reason == "route_observation_gap":
                self.issue(rid, "recovered_node", reason, "suspect",
                           {key: value.get(key) for key in ("previous_node", "recovered_node", "skipped_observation_count")})
            elif (value.get("recovery_action") in {"stop_task", "use_native_fallback", "leave_shop"}
                  or value.get("missing")) and value.get("recovery_action") != "use_native_for_page":
                self.issue(rid, "recovery_action", reason or "native_fallback", "partial",
                           {key: value.get(key) for key in ("missing", "recovery_action", "continuation_basis")})
        if row["event_type"] == "note_delta" and not path:
            combined = planned_combined_interval(value)
            if len(value.get("event_components") or []) > 1 and (
                    value.get("source_type") != "combined_interval"
                    or any(value.get(key) is True for key in (
                        "independently_observed", "analysis_eligible", "probability_eligible"))):
                self.issue(rid, "event_components", "multi_event_interval_attribution", "suspect")
            if value.get("source_type") == "combined_interval" and not combined:
                self.issue(rid, "mixed_sources", "combined_interval_contract", "suspect")
            if not combined and (value.get("floor") is None or value.get("floor_complete") is False):
                self.issue(rid, "floor", "unknown_interval_floor", "partial")
            if not value.get("source_type") or value.get("source_type") == "unknown":
                self.issue(rid, "source_type", "unknown_interval_source", "partial")


def inspect_purchase_wallets(quality, receipt, wallets, aliases):
    """Grade the stored links independently of the recorded purchase outcome."""
    fields = (("coins_before", "wallet_before_observation_id"),
              ("coins_after", "wallet_observation_id"),
              ("pipeline_coins_after", "pipeline_wallet_observation_id"))
    rid = receipt["record_id"]
    links = {link: receipt.get(link) for _, link in fields}
    status = receipt["confirmation_status"]
    if status != "confirmed":
        quality.issue(rid, "coins_after", "purchase_" + status,
                      "partial" if status == "wallet_missing" else "suspect", links)
    missing, conflicts = [], {}
    for amount_field, link in fields:
        expected = receipt.get(amount_field)
        reference = links[link]
        if expected is None and reference is None:
            continue
        wallet = wallets.get(aliases.get(reference, reference))
        if wallet is None:
            missing.append(link)
        elif expected is not None and (wallet.get("coin_complete") is not True or wallet.get("coin") != expected):
            conflicts[amount_field] = dict(expected=expected, observed=wallet.get("coin"))
    if missing:
        quality.issue(rid, "wallet_observation_id", "purchase_archive_wallet_missing", "partial",
                      dict(links, missing_fields=missing))
    if conflicts:
        quality.issue(rid, "wallet_observation_id", "purchase_archive_wallet_conflict", "suspect",
                      dict(links, conflicts=conflicts))


def inspect_action_confirmation(quality, run, normalized, action_attempts, results):
    """Audit attempted actions against their linked UI or wallet confirmations."""
    offer_ids = {row.get("offer_id") for row in run if row["event_type"] == "offer_observed"}
    for operation, attempt in action_attempts.items():
        outcomes = results.get(operation, [])
        result_event = ("purchase_result" if attempt["event_type"] == "purchase_attempt" else
                        attempt["event_type"].removesuffix("_attempt"))
        actual = next((row for row in reversed(outcomes) if row["event_type"] == result_event), None)
        if actual is None:
            quality.issue(attempt["record_id"], "operation_id", "unconfirmed_action_tail", "partial",
                {"operation_id": operation, "affected_from_sequence": attempt.get("sequence"),
                 "affected_through_sequence": run[-1].get("sequence")})
        else:
            result = normalized.get(actual["record_id"], actual)
            if result_event == "selection_result":
                confirmed = any(row["event_type"] == "selection_ui_transition_observed"
                                and row.get("operation_confirmed") is True for row in outcomes)
            elif "operation_confirmed" in result:
                confirmed = result["operation_confirmed"] is True
            elif result_event == "refresh_result":
                confirmed = result.get("next_offer_id") in offer_ids
            else:
                confirmed = False
            if not confirmed:
                quality.issue(result["record_id"], "operation_confirmed", "action_not_confirmed", "partial",
                    {"operation_id": operation, "affected_from_sequence": attempt.get("sequence"),
                     "affected_through_sequence": run[-1].get("sequence")})
    for row in run:
        if row["event_type"] == "event_choice" and row["selection_status"] == "awaiting_click":
            quality.issue(row["record_id"], "operation_confirmed", "event_click_not_observed", "partial",
                {"event_id": row.get("event_id"), "affected_from_sequence": row.get("sequence"),
                 "affected_through_sequence": run[-1].get("sequence")})


def inspect_source_reuse(quality, normalized):
    for row, reused in reused_interval_components(normalized):
        quality.issue(row["record_id"], "mixed_sources", "combined_source_already_attributed", "suspect", {"reused_sources": reused})


def inspect_sequence(quality, run, semantic, journal_damage):
    previous = None
    known_gaps = [row["journal_gap"] for row in run if row.get("journal_gap")]
    known_gaps.extend((journal_damage or {}).get("fragments", []))
    for row in run:
        seq = row.get("run_sequence")
        if (seq is not None and previous is not None and seq != previous + 1
                and not any(previous + 1 >= gap["affected_from_run_sequence"]
                            and seq - 1 <= gap.get("affected_through_missing_run_sequence",
                                                   (run[-1].get("run_sequence") or seq) - 1)
                            for gap in known_gaps)):
            following = next((item for item in semantic if (item.get("sequence") or 0) >= (row.get("sequence") or 0)), None)
            quality.issue(following["record_id"] if following else None, "run_sequence", "sequence_gap", "suspect",
                          {"previous": previous, "current": seq, "affected_from_sequence": row.get("sequence"),
                           "affected_through_sequence": run[-1].get("sequence")})
        if seq is not None:
            previous = seq


def inspect_boundaries(quality, run_summary, *, has_target_vector):
    if not run_summary["full_run_start_observed"]:
        quality.issue(None, "full_run_start_observed", "start_not_observed", "partial")
    lifecycle = run_summary["lifecycle_status"]
    if lifecycle != "completed":
        quality.issue(None, "lifecycle_status", "run_" + lifecycle, "partial",
                      {"termination_reason": run_summary["termination_reason"]})
    if not has_target_vector:
        quality.issue(None, "preset.target_vector", "original_targets_missing", "partial")


def inspect_journal_damage(quality, last, end, journal_damage, session_tail, interrupted_tail):
    if journal_damage:
        quality.issue(None, "records.journal", "journal_damage", "partial",
            dict(journal_damage,
                 affected_from_sequence=min(part["affected_from_sequence"] for part in journal_damage["fragments"]),
                 affected_through_sequence=last.get("sequence")))
    if session_tail:
        quality.issue(None, "session.journal", "truncated_session_tail", "partial", session_tail)
    if interrupted_tail.exists():
        quality.issue(end["record_id"] if end else None, "records.tail", "truncated_record_tail", "partial",
                      {"tail_byte_count": interrupted_tail.stat().st_size,
                       "affected_from_sequence": (end or last).get("sequence"),
                       "affected_through_sequence": last.get("sequence")})
