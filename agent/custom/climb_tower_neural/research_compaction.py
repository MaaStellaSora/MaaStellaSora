def retains_record(event_type, payload):
    if event_type == "model_decision":
        return bool(payload.get("fallback_reason"))
    return event_type not in _DISCARD_EVENTS
    if retains_record(event_type, payload):
        return _project_record(event_type, payload)
    if event_type == "model_decision":
        return {key: deepcopy(payload[key]) for key in (
            "model_id", "concerto_weight", "effective_concerto_weight", "fallback_reason",
            "action_record", "decision_index") if key in payload}
        if event_type == "exploration_end":
            fields = fields | {"task_status"}
        if event_type == "exploration_start":
            fields = fields | {"maa_version", "model_id", "concerto_weight"}
    if event_type == "exploration_start" and "model_id" in payload:
        result["model_id"] = payload["model_id"]
    if not retains_record(event_type, payload):
        return None
