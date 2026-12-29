"""Project semantic observations for the journal and compact research payload."""
from copy import deepcopy
from dataclasses import fields, is_dataclass
from enum import Enum
from pathlib import Path

from .language import catalog_name_fields


BASE_FIELDS = {"schema_version", "collector_version", "event_type", "record_type", "timestamp",
               "record_id", "participant_id", "session_id", "task_id", "run_id", "exploration_id",
               "sequence", "run_sequence", "lang_type", "observer", "server_confirmed",
               "preset_id", "target_vector_complete", "target_vector", "_original_record_id"}
TRANSPORT_FIELDS = {"arguments", "keyword_arguments", "raw_detail", "reco_id", "maa_task_id",
                    "maa_node_id", "image_path", "source_image_path"}


_DISCARD_EVENTS = {
    "context_run_recognition", "context_run_task", "collector_loaded", "preset_screenshot",
    "preset_level_crop", "model_decision", "policy_decision", "fallback_policy_decision",
    "selection_cache", "task_start", "task_end", "exploration_start_attempt",
}
_DISCARD_FIELDS = (BASE_FIELDS - {"record_id", "run_id", "sequence"}) | TRANSPORT_FIELDS | {
    "legacy_identity", "metadata", "_identity", "_legacy", "pc", "policy_mode", "maa_policy",
    "model_mapping", "model_mapping_basis", "model_decision", "model_decision_recorded",
    "model_versions", "runtime_versions", "versions", "config", "params", "decision",
    "tracker_estimate", "tracker_public_observation", "counters", "public_state", "pools",
    "state", "previous_state", "observed_state_after", "maa_owned_cache", "maa_owned_complete",
    "owned_counts", "owned_revision", "owned_independently_verified", "owned_source",
    "raw", "raw_ocr", "raw_result", "raw_detail", "raw_values", "score_raw", "raw_rarity", "bar_evidence",
    "raw_clear_text", "raw_difficulty_text", "source_raw", "raw_increment", "server_raw_increment",
    "recognition_record_id", "recognition_record_ids", "native_reco_id", "source_locator_record_id",
    "source_locator_reco_id", "source_frame_id", "source_image_path", "image_path", "source_document",
    "operation_document", "source_sample_id", "source_preset_id", "original_preset_source",
    "source_documents", "original_record", "payload_json", "content_json", "path", "checkpoint", "checkpoint_sha256",
    "machine_id", "client_id", "account_id", "user_id", "username", "computer_name", "hostname", "device_id", "pid",
    "source_database", "database", "dataset_id", "source_dataset_id", "source_session_id",
    "source_task_id", "source_participant_id", "teacher_label_available", "training_eligible",
    "training_exclusion_reason", "training_exclusion_reasons", "training_scope_match",
    "training_scope_basis", "training_scope_version", "coordinate_space", "source_coordinate_space",
    "frame", "preprocessing", "padding", "input_scale", "arguments", "keyword_arguments",
    "node_name", "source_node", "capture_node", "verification_node", "off_verification_node",
    "on_verification_node", "resume_action", "message", "icon_quality", "icon_score",
    "white_level", "origin_x", "row_y", "spacing", "detail", "score", "similarity",
    "identity_similarity", "identity_name", "ocr_text", "text_score", "name_score", "confidence",
    "derived_concertos", "game_event_id", "game_option_id", "read_id", "stock_read_id",
    "stock_recognition_record_ids", "pipeline_wallet_recognition_record_id",
    "wallet_before_recognition_record_id", "wallet_recognition_record_id", "attempt_record_ids",
    "original_target_vector", "original_target_pools", "original_preset", "original_record_id",
    "resumed_from_decision_index", "confirmed_at", "observed_at", "before_observed_at",
    "after_observed_at", "start_timestamp", "time", "timestamp", "reco_id", "maa_node_id", "maa_task_id",
}
_BOUNDARY_FIELDS = set("""full_run_start_observed completion_observed reason start_status
    start_confirmation_record_id start_attempt_record_id resumed boundary_basis boundary_evidence
    boundary_payload start_basis boundary_recovered entry_page continuation_basis confirmation_basis
    history_estimated pending_operation pending_selection owned final_owned owned_complete owned_basis
    owned_issues owned_anonymous last_wallet_observation last_coin_observation last_floor outcome
    record_level record_level_complete potential_counts potential_counts_complete potential_counts_conflicts
    potential_counts_order potential_count_roles potential_count observed_counts settlement end_reason
    physical_game_id segment_index segment_count""".split())
_OFFER_FIELDS = set("""offer_id reward_chain_id offer_index refresh_index same_page_read_index
    source source_type source_attribution source_inferred source_basis origin_operation_id
    refresh_operation_id refresh_parent_offer_id preceding_event_id preceding_event_relation
    floor floor_basis floor_observation_id floor_candidates last_observed_floor_context coin
    core_potential candidates candidates_complete candidate_read_complete recognition_status
    recognition_consistent recognition_errors inventory_conflicts owned_complete owned_basis owned_issues
    main_trekker_index trekker_index_basis level_basis level_upped page_generation_basis refresh_price
    pool_identity_observation visible_shared_bonus probability_eligible""".split())
_ACTION_FIELDS = set("""operation_id offer_id next_offer_id reward_chain_id stock_scan_id next_stock_scan_id
    shop_visit_id shelf_generation_id item item_instance_id slot source source_type source_attribution
    source_inferred source_basis phase selected selected_slot selected_ui_index planned_name
    selection_confirmed selection_basis selection_observation_complete selected_candidate_index operation_confirmed
    confirmation_basis confirmation_status debit_confirmed success pipeline_succeeded pipeline_failure
    reward_committed result coin_before coin_after
    coins coins_before coins_after observed_coins purchase_debit pipeline_coins_after estimated_enhancement_cost
    pipeline_wallet_observation_id wallet_before_observation_id wallet_observation_id
    wallet_observation_complete refresh_price refresh_remaining_before refresh_remaining_after
    refresh_remaining_decreased shelf_changed stock_read_complete owned_complete owned_basis owned_issues
    owned_before_complete selection_status superseded_by_record_id click_record_id
    source_record_id confirmation_record_id affected_from_sequence affected_through_sequence""".split())
_WALLET_FIELDS = set("""coin coin_complete parsed_values values recognition_status conflicts read_kind
    wallet_observation_id wallet_before_observation_id before_wallet_observation_id after_wallet_observation_id
    previous_wallet_observation_id retry_of_wallet_observation_id resolved_by_wallet_record_id
    floor floor_complete floor_observation_id preceding_battle_id preceding_event_id offer_id operation_id
    reward_chain_id stock_scan_id shop_visit_id source_page source_type capture_timing complete probe_only
    probe_outcome coins_before coins_after delta source_type candidate_components component_amounts_basis
    event_choice_record_id event_click_record_id event_id interval_basis independently_observed
    analysis_eligible probability_eligible analysis_exclusion_reason""".split())
_SHOP_FIELDS = set("""coin wallet_complete slots refresh_price refresh_remaining phase stock_scan_id
    shop_visit_id shop_entry_id shelf_generation_id previous_shelf_generation_id stock_generation_id
    shelf_generation_basis shelf_generation_complete repeated_scan shop_event_type invalid_fields
    recognition_errors owned_complete owned_basis owned_issues operation_id missing
    refresh_remaining_observed refresh_remaining_basis""".split())
_EVENT_FIELDS = set("""event_id event_identity_basis choices question selected_text displayed_consequence
    selected_ui_index event_choice_record_id operation_confirmed selection_status superseded_by_record_id
    click_record_id floor floor_complete floor_confirmed floor_candidates full_visible_menu ocr_missing evidence
    owned_complete owned_basis owned_issues event_mapping""".split())
_OBSERVATION_FIELDS = {"observation_alternatives", "observed_state", "physical_source",
                       "physical_source_evidence", "source_record_id", "journal_gap", "unresolved_values",
                       "decision_observations"}
_OWNED_EVENTS = {"exploration_start", "exploration_start_confirmed", "exploration_end",
                 "run_start", "run_end", "bag_inventory_observed", "settlement_observed"}
WALLET_ACQUISITION_NODES = frozenset({
    "星塔_神经网络_识别当前金币", "星塔_通用_识别当前金币_agent",
})


def _reading_adds_information(reading, counts):
    return (reading.get("conflicting_values") or reading.get("conflicts") or reading.get("complete") is False
            or reading.get("recognition_status") not in {None, "ok", "confirmed", "complete"}
            or reading.get("current") is None or reading.get("current") != counts.get(reading.get("melody")))


def compact_evidence(value, event_type="", *, potential=False):
    """Keep game meaning; IDs for OCR calls, geometry and policy data have no role here."""
    if isinstance(value, list):
        return [compact_evidence(item, event_type, potential=potential) for item in value]
    if not isinstance(value, dict):
        return value
    result = {}
    for key, item in value.items():
        if (key in _DISCARD_FIELDS or key.endswith(("_roi", "_box", "_boxes", "_reading_id", "_reading_ids", "_object_id"))
                or key in {"box", "roi", "regions", "level_regions", "crop", "source_box", "selected_box"}
                or key.startswith(("model_", "evaluation_", "training_"))):
            if key == "score" and event_type in {"settlement_observed", "note_settlement_observed"}:
                result[key] = item
            continue
        result[key] = compact_evidence(item, event_type,
            potential=key in {"selected", "candidates", "owned", "owned_before", "final_owned", "targets", "recognition_catalog"})
    if "potential_id" in value or potential:
        for key in ("rank", "sub_rank", "probability", "recommended", "recommended_level", "in_preset",
                    "in_owned", "target_level", "initial_level", "is_new", "selected"):
            result.pop(key, None)
        if "canonical_rarity" in result:
            result["rarity"] = result.pop("canonical_rarity")
        for canonical, aliases in (("level_before", ("old_level",)),
                                    ("level_after", ("new_level", "offered_level_after"))):
            for alias in aliases:
                if canonical not in result and alias in result:
                    result[canonical] = result[alias]
                result.pop(alias, None)
        if "slot" in result:
            result.pop("index", None)
        elif "index" in result:
            result["slot"] = result.pop("index")
        if value.get("potential_id") is not None and value.get("role") is not None:
            if len(value.get("id_candidates") or []) <= 1 and not value.get("recognition_errors"):
                result.pop("name", None)
            result.pop("trekker", None)
        if value.get("potential_id") is not None:
            for key in catalog_name_fields():
                result.pop(key, None)
        if result.get("rarity") == "core":
            result.pop("core", None)
    # The inventory map already gives all successful reads. Keep only extra
    # quality/alternative information from the embedded acquisition object.
    if isinstance(result.get("observation"), dict):
        observation = result["observation"]
        if observation.get("counts") == result.get("counts"):
            observation.pop("counts", None)
        if observation.get("complete") == result.get("complete"):
            observation.pop("complete", None)
        if isinstance(result.get("counts"), dict):
            readings = observation.get("readings")
            if isinstance(readings, list):
                observation["readings"] = [reading for reading in readings
                    if _reading_adds_information(reading, result["counts"])]
        if not observation:
            result.pop("observation")
    counts = result.get("counts")
    if not isinstance(counts, dict):
        counts = result.get("starting_supply")
    readings = result.get("readings")
    if isinstance(counts, dict) and isinstance(readings, list):
        result["readings"] = [reading for reading in readings
            if _reading_adds_information(reading, counts)]
        if not result["readings"]:
            result.pop("readings")
    if result.get("final_owned") is not None and result.get("owned") == result["final_owned"]:
        result.pop("owned")
    if result.get("supply_complete") and isinstance(result.get("skipped_regions"), list):
        result["skipped_regions"] = [region for region in result["skipped_regions"]
            if region.get("reason") != "outside_supply_column_without_number"]
        if not result["skipped_regions"]:
            result.pop("skipped_regions")
    for disc in result.get("main_discs", []):
        if disc.get("id") is not None and disc.get("status") == "confirmed":
            for key in ("text", "name", "name_ja", "name_zh", *catalog_name_fields()):
                disc.pop(key, None)
    return result


SKIP_FIELDS = {"image", "raw_image", "draw_images", "layout", "potential_layouts"}


def snapshot(value):
    if isinstance(value, Enum):
        return value.name
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return value.name
    if is_dataclass(value):
        return {f.name: snapshot(getattr(value, f.name)) for f in fields(value)
                if not f.name.startswith("_") and f.name not in SKIP_FIELDS}
    if isinstance(value, dict):
        return {str(k): snapshot(v) for k, v in value.items() if str(k) not in SKIP_FIELDS}
    if isinstance(value, (list, tuple)):
        return [snapshot(v) for v in value]
    if hasattr(value, "__dict__"):
        return {k: snapshot(v) for k, v in vars(value).items()
                if not k.startswith("_") and k not in SKIP_FIELDS}
    if hasattr(value, "__slots__"):
        return {k: snapshot(getattr(value, k)) for k in value.__slots__
                if not k.startswith("_") and k not in SKIP_FIELDS and hasattr(value, k)}
    return None


def observation_signature(value):
    """Compare game readings without a fresh acquisition's bookkeeping."""
    if isinstance(value, dict):
        return {key: observation_signature(item) for key, item in value.items()
                if key not in {"timestamp", "observed_at", "revision"} and not key.endswith("_revision")}
    if isinstance(value, list):
        return [observation_signature(item) for item in value]
    return value


def retains_record(event_type, payload):
    if event_type == "model_decision":
        return bool(payload.get("input_issues"))
    return event_type not in _DISCARD_EVENTS


def compact_record(event_type, payload):
    """Project one semantic observation/action; return None for collector/policy bookkeeping."""
    if retains_record(event_type, payload):
        return _project_record(event_type, payload)


def _project_record(event_type, payload):
    if event_type == "model_decision":
        return {key: deepcopy(payload[key]) for key in (
            "model_id", "concerto_weight", "input_issues",
            "action_record", "purchases", "decision_index") if key in payload}
    if event_type in {"note_bag_inventory_read", "note_detail_read"} and payload.get("complete") and payload.get("bag_closed"):
        return None
    if event_type == "lifecycle_observed":
        if payload.get("lifecycle_type") in {"pipeline_node_completed", "task_started", "task_ended"}:
            return None
    # Only the top-level fields are edited here. compact_evidence rebuilds nested containers.
    payload = dict(payload)
    if event_type in {"shop_observed", "shop_reobserved"}:
        nested = payload.pop("payload", {})
        if isinstance(nested, dict):
            for key in ("slots", "coin", "refresh_price", "refresh_remaining", "invalid_fields", "recognition_errors"):
                if key not in payload and key in nested:
                    payload[key] = nested[key]
        payload.pop("stock_snapshot", None)
        fields = _SHOP_FIELDS
    elif event_type in {"offer_observed", "offer_reobserved"}:
        fields = _OFFER_FIELDS
    elif event_type in {"event_menu_observed", "event_menu_reobserved", "event_choice", "event_choice_click_observed"}:
        fields = _EVENT_FIELDS
        mapping = payload.get("model_mapping") or {}
        if "selected_ui_index" not in payload and mapping.get("selected_ui_index") is not None:
            payload["selected_ui_index"] = mapping["selected_ui_index"]
    elif event_type.startswith("wallet_") or event_type == "field_wallet_observed":
        fields = _WALLET_FIELDS
        if payload.get("parsed_values"):
            payload.pop("values", None)
    elif event_type in _OWNED_EVENTS:
        fields = _BOUNDARY_FIELDS
        if event_type == "exploration_end":
            fields = fields | {"task_status"}
        if event_type == "bag_inventory_observed":
            fields = fields | {"original_bag_party", "source", "complete"}
        if event_type == "exploration_start":
            fields = fields | {"maa_version", "model_id", "concerto_weight"}
    elif event_type.endswith(("_attempt", "_result")) or event_type in {"selection_ui_transition_observed", "selection_attempt"}:
        fields = _ACTION_FIELDS
    elif event_type == "preset_observed":
        fields = {"preset_read_evidence", "source"}
    else:
        fields = None  # Notes/manual evidence carry task-specific game observations.
    if fields is not None:
        payload = {key: item for key, item in payload.items() if key in fields or key in _OBSERVATION_FIELDS}
    if event_type not in _OWNED_EVENTS:
        for field in ("owned", "owned_before", "final_owned", "maa_owned_cache"):
            payload.pop(field, None)
    result = compact_evidence(payload, event_type)
    if event_type == "exploration_start" and "model_id" in payload:
        result["model_id"] = payload["model_id"]
    if event_type == "preset_observed" and isinstance(result.get("preset_read_evidence"), dict):
        evidence = result["preset_read_evidence"]
        for key in ("name_matches", "frames_read", "displayed_role_total_sources"):
            evidence.pop(key, None)
        readings = evidence.pop("displayed_role_total_readings", {})
        alternatives = {role: sorted({item.get("value") for item in values if item.get("value") is not None})
                        for role, values in readings.items()}
        alternatives = {role: values for role, values in alternatives.items() if len(values) > 1}
        if alternatives:
            evidence["role_total_alternatives"] = alternatives
    return result


def compact_journal_record(event_type, payload):
    """Project a journal observation with the metadata needed by archival."""
    if event_type in {"task_start", "task_end"}:
        return payload
    if not retains_record(event_type, payload):
        return None
    record = snapshot(payload)
    result = _project_record(event_type, record)
    if result is None:
        return None
    if event_type == "wallet_observed" and record.get("read_id") and record.get("node_name"):
        result["read_id"] = record["read_id"]
        result["wallet_acquisition_start"] = record["node_name"] in WALLET_ACQUISITION_NODES
    result.update({key: payload[key] for key in ("original_preset", "target_vector") if key in payload})
    return result


def compact_preset(original):
    """Keep the party and each target's identity/level, without the OCR/catalog copies."""
    content = {}
    name_fields = catalog_name_fields()
    for key in ("party", "recognition_catalog"):
        if key in original:
            content[key] = compact_evidence(original[key])
    for party, original_party in zip(content.get("party", []), original.get("party", [])):
        for key in tuple(party):
            if key not in {"role", "character_id", "character_id_namespace", "local_character_identity",
                           "local_potential_catalogue", "targets", "catalogue_order",
                           "name", *name_fields}:
                party.pop(key)
        for target, original_target in zip(party.get("targets", []), original_party.get("targets", [])):
            if "target_level" in original_target:
                target["target_level"] = original_target["target_level"]
        if party.get("character_id") is not None:
            for key in ("name", *name_fields, "local_character_identity"):
                party.pop(key, None)
    for target, original_target in zip(content.get("recognition_catalog", []), original.get("recognition_catalog", [])):
        if "target_level" in original_target:
            target["target_level"] = original_target["target_level"]
    return content
