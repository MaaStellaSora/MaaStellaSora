                    owned_history_complete, target_vector_complete, preset_id, task_status=None):
        if task_status is not None:
            manifest["task_status"] = task_status
        closed_at = manifest.get("ended_at") if not has_end else None
        boundary = last if has_end else manifest if closed_at else None
        if boundary is not None:
            completion = boundary.get("completion_observed", False)
            reason = boundary.get("reason")
        else:
            completion = settlement_save is not None
            reason = "settlement_saved" if completion else "process_ended_without_settlement"
                       timestamp=closed_at or datetime.now().astimezone().isoformat(),
                       completion_evidence_record_id=(settlement_save or {}).get("record_id") if completion else None,
            if closed_at and manifest.get("task_status") is not None:
                row["task_status"] = manifest["task_status"]
                    ended_at=closed_at or last.get("timestamp", manifest["started_at"]))
