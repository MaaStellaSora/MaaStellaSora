"""Normalize active game journals into one run's research payload."""
from collections import defaultdict
import json
from pathlib import Path

from .purchase_evidence import PURCHASE_WALLET_BASIS, purchase_wallet_evidence
from .research_compaction import BASE_FIELDS, WALLET_ACQUISITION_NODES, retains_record
from .research_quality import (ResearchQuality, inspect_action_confirmation, inspect_boundaries,
                               inspect_journal_damage, inspect_purchase_wallets, inspect_sequence, inspect_source_reuse)
from .research_tables import project_tables
from .sampling_journal import DAMAGE_SUFFIX, read_session_journal, session_journal_path
from .settlement_counts import check_potential_counts


def _rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def _normalize_wallet_attempts(rows):
    """One acquisition has one wallet observation and retains every OCR attempt."""
    groups, active = [], {}
    for row in rows:
        if row["event_type"] == "wallet_observed" and row.get("read_id"):
            key = row.get("run_id"), row["read_id"]
            # A refresh-result read can poll multiple fresh screenshots. Only
            # the retry nodes belong to its preceding original-image attempt.
            acquisition_start = row.get("wallet_acquisition_start", row.get("node_name") in WALLET_ACQUISITION_NODES)
            if key not in active or acquisition_start:
                active[key] = []
                groups.append(active[key])
            active[key].append(row)
    replacements, wallets = {}, {}
    for attempts in groups:
        if len(attempts) < 2:
            continue
        trusted = [row for row in attempts if row.get("coin_complete") and row.get("coin") is not None]
        final = (trusted or attempts)[-1]
        conflicted = [row for row in attempts if row.get("recognition_status") == "conflict"]
        values = sorted({row["coin"] for row in trusted} | {
            value for row in conflicted for value in row.get("conflicts", row.get("parsed_values", [])) if value is not None})
        if conflicted or len(values) > 1:
            final.update(coin=None, coin_complete=False, recognition_status="conflict", conflicts=values)
        elif not trusted:
            status = "invalid" if any(row.get("recognition_status") == "invalid" for row in attempts) else "missing"
            final.update(coin=None, coin_complete=False, recognition_status=status)
        wallets[final["record_id"]] = final
        for row in attempts:
            replacements[row["record_id"]] = final["record_id"]
            if row is not final:
                row["event_type"] = row["record_type"] = "wallet_recognition_attempt"
                row["wallet_observation_id"] = final["record_id"]
    for row in rows:
        if row["event_type"] == "purchase_result" and _has_purchase_wallet_receipt(row):
            continue
        for key, value in tuple(row.items()):
            if key.endswith("wallet_observation_id") or key == "wallet_before_observation_id":
                row[key] = replacements.get(value, value)
        if row["event_type"] == "field_wallet_observed":
            wallet = wallets.get(row.get("wallet_observation_id"))
            if wallet:
                row.update(coin=wallet["coin"], coin_complete=wallet["coin_complete"],
                           complete=wallet["coin_complete"] and row.get("floor_complete", False))
    return replacements


def _normalize_event_choices(rows):
    """A repeated recognition can replace a choice before the actual click."""
    choices, pending = {}, {}
    for row in rows:
        event = row.get("event_id")
        if row["event_type"] == "event_choice":
            previous = pending.get(event)
            if previous and previous["selection_status"] == "awaiting_click":
                previous.update(selection_status="superseded", superseded_by_record_id=row["record_id"])
            row["selection_status"] = "awaiting_click"
            choices[row["record_id"]] = row
            pending[event] = row
        elif row["event_type"] == "event_choice_click_observed":
            # Older journals stored only the event ID. Their click belongs to
            # the last choice observed before it, never every choice in a menu.
            choice_id = row.get("event_choice_record_id")
            selected = choices.get(choice_id) if choice_id else pending.get(event)
            if selected and selected.get("event_id") == event:
                row["event_choice_record_id"] = selected["record_id"]
                selected.update(selection_status="clicked", click_record_id=row["record_id"])


def _normalize_floor(value):
    if isinstance(value, list):
        return [_normalize_floor(item) for item in value]
    if isinstance(value, dict):
        value = {key: _normalize_floor(item) for key, item in value.items()}
        if value.get("floor", object()) is None and value.get("sequence_consistent") is False:
            value["sequence_consistent"] = None
    return value


def _session_rows(run_path, run, tail_damage):
    """Read the shared session without changing an unfinished final record."""
    first = run[0]
    session_path = session_journal_path(Path(run_path).parent.parent, first.get("session_id"))
    if not session_path.exists():
        return []
    records, damage = read_session_journal(session_path)
    if damage is not None:
        tail_damage.update(scope="session", session_id=first.get("session_id"), **damage)
    task = first.get("task_id")
    return [row for row in records if row.get("task_id") == task]


def _session_record_ids(value, mapping):
    if isinstance(value, str):
        return mapping.get(value, value)
    if isinstance(value, list):
        return [_session_record_ids(item, mapping) for item in value]
    if isinstance(value, dict):
        return {key: _session_record_ids(item, mapping) for key, item in value.items()}
    return value


def _has_purchase_wallet_receipt(row):
    return (row.get("confirmation_basis") == PURCHASE_WALLET_BASIS
            and {"debit_confirmed", "operation_confirmed", "confirmation_status"} <= row.keys())


def _legacy_purchase_evidence(row, attempts, wallets):
    """Recover wallet endpoints for a journal row without an explicit receipt."""
    attempt = attempts.get(row.get("operation_id"))
    before_seq = (attempt or row).get("sequence", 0)
    end_seq = row.get("sequence", 0)
    if attempt and "wallet_before_observation_id" in attempt:
        before = next((wallet for wallet in wallets
                       if wallet["observation_id"] == attempt["wallet_before_observation_id"]), None)
    else:
        before = next((wallet for wallet in reversed(wallets) if wallet.get("sequence", 0) < before_seq
                       and wallet.get("coin_complete") and wallet.get("record_id")), None)
    observed = [wallet for wallet in wallets if before_seq < wallet.get("sequence", 0) < end_seq]
    pipeline = observed[-1] if observed else None
    return purchase_wallet_evidence(row.get("operation_id"), (row.get("item") or {}).get("price"),
        observed, before_wallet=before, pipeline_wallet=pipeline)


def _normalize_settlement(row):
    """Reconcile displayed totals while retaining prior completeness and conflicts."""
    previous_complete = row.get("potential_counts_complete")
    conflicts = list(row.get("potential_counts_conflicts") or [])
    if row.get("owned_complete") and not row.get("owned_counts") and ("final_owned" in row or "owned" in row):
        owned = row.get("final_owned", row.get("owned", [])) + row.get("owned_anonymous", [])
        counts = {role: dict(role=role, core_count=0, noncore_level_sum=0) for role in (1, 2, 3)}
        for item in owned:
            role = item.get("role")
            if role not in (1, 2, 3):
                continue
            count = item.get("count", 1)
            if item.get("core") or item.get("rarity", item.get("canonical_rarity")) == "core":
                counts[role]["core_count"] += count
            else:
                counts[role]["noncore_level_sum"] += item.get("level", item.get("level_after")) * count
        row["owned_counts"] = list(counts.values())
    checked = check_potential_counts(row.get("potential_counts") or [], row)
    for conflict in checked["potential_counts_conflicts"]:
        if conflict not in conflicts:
            conflicts.append(conflict)
    row.update(checked)
    row["potential_counts_conflicts"] = conflicts
    row["potential_counts_complete"] &= previous_complete is not False and not conflicts
    row["potential_counts_order"] = "ui_position_order"
    row["potential_count_roles"] = None


def build_payload(run_path):
    """Build JSON-serializable rows for one explicitly selected run.

    A matching session is found by session_id and filtered by task_id. No other
    run, historical data directory, network service or trainer is accessed.
    """
    run_path = Path(run_path)
    run = _rows(run_path)
    if not run:
        raise ValueError("The selected run has no records")
    damage_path = run_path.with_suffix(DAMAGE_SUFFIX)
    journal_damage = json.loads(damage_path.read_text(encoding="utf-8")) if damage_path.exists() else None
    run_id = next((row.get("run_id") for row in run if row.get("run_id")), run_path.stem)
    quality = ResearchQuality()
    session_tail = {}
    session = _session_rows(run_path, run, session_tail)
    session_ids = {row["record_id"]: f"session:{run_id}:{row['record_id']}" for row in session}
    session = _session_record_ids(session, session_ids)
    run = _session_record_ids(run, session_ids)
    all_rows = sorted(session + run, key=lambda row: row.get("sequence") or 0)
    wallet_aliases = _normalize_wallet_attempts(all_rows)
    _normalize_event_choices(run)
    start = next((row for row in run if row["event_type"] == "exploration_start"), run[0])
    start_confirmation = next((row for row in run if row["event_type"] == "exploration_start_confirmed"
                               and row.get("full_run_start_observed") is True), None)
    full_start = bool(start.get("full_run_start_observed") or start_confirmation)
    end = next((row for row in reversed(run) if row["event_type"] == "exploration_end"), None)
    binding = next((row for row in reversed(run) if row["event_type"] == "preset_observed"
                    and row.get("original_preset")), None)
    original = binding["original_preset"] if binding else next((row.get("original_preset") for row in run + session if row.get("original_preset")), None)
    vector = binding.get("target_vector") if binding and binding.get("target_vector_complete") else next(
        (row.get("target_vector") for row in run + session if row.get("target_vector_complete")), None)
    if vector is None and original:
        vector = original.get("target_vector") if original.get("target_vector_complete") else None
    preset_evidence = {}
    for key in ("game_display_role_totals", "game_display_total", "initial_inventory", "bag_party"):
        if key in (original or {}):
            preset_evidence[key] = original[key]
    preset_evidence_record = binding["record_id"] if binding else next((row["record_id"] for row in session if row["event_type"] == "preset_observed"), start["record_id"])

    task_end = next((row for row in reversed(session) if row["event_type"] == "task_end"), None)
    completed = bool(end and end.get("completion_observed"))
    lifecycle = "completed" if completed else "interrupted" if end or task_end else "open"
    termination = end.get("reason") if end else ("task_" + str(task_end.get("status")) if task_end else None)
    run_summary = dict(run_id=run_id, language=start.get("lang_type"),
        lifecycle_status=lifecycle, termination_reason=termination,
        termination_basis=("local_log_recovery" if end and end.get("boundary_recovered") else
                           "exploration_end" if end else "task_end" if task_end else "no_end_observed"),
        full_run_start_observed=full_start, completion_observed=completed)

    battle_floors = {}
    semantic = []
    for row in all_rows:
        event = row["event_type"]
        if event == "note_source_floor_confirmed" and row.get("floor_source") == "confirmed_battle_route":
            battle_floors[row["operation_id"]] = row["floor"]
            continue
        if not retains_record(event, row):
            continue
        if event == "lifecycle_observed" and row.get("lifecycle_type") == "pipeline_node_completed":
            continue
        semantic.append(row)
    wallets = [dict(row, observation_id=row["record_id"])
               for row in run if row["event_type"] == "wallet_observed"]
    wallets_by_id = {wallet["observation_id"]: wallet for wallet in wallets}
    attempts = {row.get("operation_id"): row for row in run if row["event_type"] == "purchase_attempt"}
    action_attempts = {}
    results = defaultdict(list)
    for row in run:
        if row["event_type"] == "wallet_recognition_attempt":
            continue
        if row["event_type"].endswith("_attempt") and row.get("operation_id"):
            action_attempts[row["operation_id"]] = row
        elif row.get("operation_id"):
            results[row["operation_id"]].append(row)

    normalized, records = {}, []
    for source in semantic:
        row = _normalize_floor(source)
        event, rid = row["event_type"], row["record_id"]
        if event == "note_delta" and row.get("floor") is None and row.get("source_type") == "battle":
            floor = battle_floors.get(row.get("operation_id"))
            if floor is not None:
                row.update(floor=floor, floor_complete=True, floor_source="confirmed_battle_route",
                    probability_eligible=bool(row.get("complete") and row.get("independently_observed", True)
                                              and row.get("analysis_eligible", True)))
        if event == "purchase_result":
            if not _has_purchase_wallet_receipt(row):
                row.update(_legacy_purchase_evidence(row, attempts, wallets))
            inspect_purchase_wallets(quality, row, wallets_by_id, wallet_aliases)
        if event in ("event_menu_observed", "event_menu_reobserved", "event_choice", "event_choice_click_observed"):
            row["event_identity_basis"] = "local_menu_correlation"
        if event == "settlement_observed":
            _normalize_settlement(row)
        if event.startswith("note_"):
            row["completeness_scope"] = ("page_rule_scope" if "scope_melodies" in row else
                                         "tracked_visible_melodies_not_all_elements")
        if row.get("source_attribution") == "confirmed_event_choice_and_following_reward_page":
            row["source_basis"] = "confirmed_history_reconstruction"
        basis = ("local_log_recovery" if row.get("observer") == "local_log_recovery" else
                 "model_inference" if event == "model_decision" else
                 "inventory_difference_derivation" if event == "note_delta" else
                 "confirmed_history_reconstruction" if event == "pool_observed" else "game_UI_observation")
        if event == "pool_observed" and any(any(flags) for flags in
                row.get("pool_identity_observation", {}).get("position_identity_inferred", [])):
            basis = "inferred_identity_history_reconstruction"
        row.pop("original_preset", None)
        payload = {key: item for key, item in row.items() if key not in BASE_FIELDS}
        if event == "note_setup_observed":
            payload.pop("raw", None)  # repeated main_discs[].raw and readings[].raw
        if event == "note_inventory_observed" and isinstance(payload.get("observation"), dict):
            if payload["observation"].get("counts") == payload.get("counts"):
                payload["observation"].pop("counts", None)
        if event == "shop_observed":
            shop_payload = payload.pop("payload", {})
            if "slots" not in payload:
                payload["slots"] = shop_payload.get("slots", [])
            payload.pop("stock_snapshot", None)  # same shelf items already live in slots
        if event == "exploration_start" and start_confirmation:
            payload["start_confirmation_record_id"] = start_confirmation["record_id"]
        if rid == preset_evidence_record and preset_evidence:
            payload["preset_read_evidence"] = preset_evidence
        quality.inspect_quality(row, payload)
        if row.get("journal_gap"):
            quality.issue(rid, "journal_gap", "journal_record_missing", "partial",
                dict(row["journal_gap"], affected_through_sequence=run[-1].get("sequence")))
        normalized[rid] = row
        records.append(dict(record_id=rid, sequence=source.get("sequence"),
                            event_type=event, basis=basis, payload=payload))

    inspect_source_reuse(quality, normalized.values())
    inspect_action_confirmation(quality, run, normalized, action_attempts, results)
    inspect_sequence(quality, run, semantic, journal_damage)
    inspect_boundaries(quality, run_summary, has_target_vector=vector is not None)
    inspect_journal_damage(quality, run[-1], end, journal_damage, session_tail,
                           run_path.with_suffix(".interrupted-tail"))
    return project_tables(run_summary, original or {}, vector, records, quality)
