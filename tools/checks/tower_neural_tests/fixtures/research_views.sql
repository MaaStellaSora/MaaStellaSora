-- A missing/uncertain action affects its following interval. It never changes
-- the quality of an earlier, independently confirmed prefix.
-- A complete candidate page is independently observed even when the enclosing
-- purchase/refresh/take later fails. Keep interval quality for note deltas.
DROP VIEW IF EXISTS record_issue_links;
CREATE VIEW record_issue_links AS
SELECT r.record_id,q.issue_id,q.code,q.severity,q.field_path
FROM records r JOIN quality_issues q ON q.run_id=r.run_id
 AND (q.record_id=r.record_id OR
      (json_extract(q.evidence_json,'$.affected_from_sequence') IS NOT NULL
       AND NOT (r.event_type IN ('offer_observed','offer_reobserved')
                AND q.code IN ('unconfirmed_action_tail','action_not_confirmed')
                AND COALESCE(json_extract(r.payload_json,'$.source'),'') IN ('drink','specified_drink','enhance')
                AND COALESCE(json_extract(r.payload_json,'$.origin_operation_id') =
                             json_extract(q.evidence_json,'$.operation_id'),0))
       AND r.sequence >= json_extract(q.evidence_json,'$.affected_from_sequence')
       AND r.sequence <= json_extract(q.evidence_json,'$.affected_through_sequence')));

CREATE VIEW IF NOT EXISTS record_quality AS
SELECT r.*,
 CASE WHEN r.quality_status='invalid' OR EXISTS(SELECT 1 FROM record_issue_links q WHERE q.record_id=r.record_id AND q.severity='invalid') THEN 'invalid'
      WHEN r.quality_status='suspect'
        OR (r.event_type='note_delta' AND json_array_length(json_extract(r.payload_json,'$.event_components'))>1
            AND (json_extract(r.payload_json,'$.source_type')<>'combined_interval'
                 OR json_extract(r.payload_json,'$.independently_observed')=1
                 OR json_extract(r.payload_json,'$.analysis_eligible')=1
                 OR json_extract(r.payload_json,'$.probability_eligible')=1))
        OR EXISTS(SELECT 1 FROM record_issue_links q WHERE q.record_id=r.record_id AND q.severity='suspect') THEN 'suspect'
      WHEN r.quality_status='partial' OR EXISTS(SELECT 1 FROM record_issue_links q WHERE q.record_id=r.record_id AND q.severity='partial') THEN 'partial'
      ELSE 'valid' END AS effective_quality_status
FROM records r;

CREATE VIEW IF NOT EXISTS potential_draw_validity AS
SELECT r.run_id,r.record_id,json_extract(r.payload_json,'$.offer_id') AS offer_id,r.effective_quality_status AS quality_status,
 CASE WHEN json_extract(r.payload_json,'$.same_page_read_index') IN (0,1)
       AND json_extract(r.payload_json,'$.source') IS NOT NULL
       AND json_extract(r.payload_json,'$.source') NOT IN ('','unknown')
       AND json_extract(r.payload_json,'$.candidate_read_complete')=1
       AND json_extract(r.payload_json,'$.candidates_complete')=1
       AND json_extract(r.payload_json,'$.owned_complete')=1
       AND COALESCE(json_extract(r.payload_json,'$.recognition_consistent'),1)=1
       AND COALESCE(json_array_length(json_extract(r.payload_json,'$.inventory_conflicts')),0)=0
       AND r.effective_quality_status='valid'
      THEN 1 ELSE 0 END AS usable_for_draw_statistics
FROM record_quality r WHERE r.event_type='offer_observed';

CREATE VIEW IF NOT EXISTS note_deltas AS
WITH interval_records AS (
 SELECT r.*,COALESCE(json_extract(r.payload_json,'$.scope_melodies'),
                     json_extract(r.payload_json,'$.tracked_melodies')) AS scope_melodies,
  COALESCE(json_array_length(json_extract(r.payload_json,'$.event_components')),0)>1 AS multiple_events,
  (json_extract(r.payload_json,'$.source_type')='combined_interval'
   OR COALESCE(json_array_length(json_extract(r.payload_json,'$.event_components')),0)>1) AS combined_interval
 FROM record_quality r WHERE r.event_type='note_delta'
)
SELECT r.run_id,r.record_id,r.sequence,r.effective_quality_status AS quality_status,
 -- Read old event-labelled intervals as combined without rewriting their payload.
 CASE WHEN r.multiple_events AND json_extract(r.payload_json,'$.source_type')<>'combined_interval'
      THEN (SELECT 'combined_'||group_concat(json_extract(c.value,'$.operation_id'),'_')
            FROM json_each(r.payload_json,'$.event_components') c)
      ELSE json_extract(r.payload_json,'$.operation_id') END AS operation_id,
 CASE WHEN r.combined_interval THEN 'combined_interval'
      ELSE json_extract(r.payload_json,'$.source_type') END AS source_type,
 CASE WHEN r.multiple_events AND json_extract(r.payload_json,'$.source_type')<>'combined_interval'
      THEN NULL ELSE json_extract(r.payload_json,'$.floor') END AS floor,
 n.key AS melody,n.value AS delta,
 json_extract(r.payload_json,'$.before.'||n.key) AS before_count,
 json_extract(r.payload_json,'$.after.'||n.key) AS after_count,
 json_extract(r.payload_json,'$.complete') AS complete,
 json_extract(r.payload_json,'$.total') AS total,
 CASE WHEN r.multiple_events AND json_extract(r.payload_json,'$.source_type')<>'combined_interval'
      THEN 'consecutive_events_without_intermediate_capture'
      ELSE json_extract(r.payload_json,'$.interval_basis') END AS interval_basis,
 CASE WHEN json_array_length(json_extract(r.payload_json,'$.mixed_sources'))>=2
      THEN json_extract(r.payload_json,'$.mixed_sources')
      WHEN r.multiple_events THEN json_extract(r.payload_json,'$.event_components')
      ELSE json_extract(r.payload_json,'$.mixed_sources') END AS component_sources,
 CASE WHEN r.combined_interval THEN 0
      ELSE COALESCE(json_extract(r.payload_json,'$.independently_observed'),1) END AS independently_observed,
 CASE WHEN r.combined_interval THEN 0
      ELSE COALESCE(json_extract(r.payload_json,'$.analysis_eligible'),1) END AS analysis_eligible,
 CASE WHEN r.combined_interval THEN 0
      ELSE json_extract(r.payload_json,'$.probability_eligible') END AS probability_eligible,
 CASE WHEN r.combined_interval THEN 'combined_sources_not_separable'
      ELSE json_extract(r.payload_json,'$.analysis_exclusion_reason') END AS analysis_exclusion_reason,
 r.scope_melodies,
 EXISTS(SELECT 1 FROM json_each(r.scope_melodies) s WHERE s.value=n.key) AS in_scope,
 CASE WHEN json_extract(r.payload_json,'$.complete')=1
       AND n.value IS NOT NULL
       AND EXISTS(SELECT 1 FROM json_each(r.scope_melodies) s WHERE s.value=n.key)
       AND json_extract(r.payload_json,'$.floor_complete')=1
       AND json_extract(r.payload_json,'$.floor') IS NOT NULL
       AND json_extract(r.payload_json,'$.source_type') NOT IN ('','unknown')
       AND NOT r.combined_interval
       AND COALESCE(json_extract(r.payload_json,'$.independently_observed'),1)=1
       AND COALESCE(json_extract(r.payload_json,'$.analysis_eligible'),1)=1
       AND json_extract(r.payload_json,'$.probability_eligible')=1
       AND r.effective_quality_status='valid'
      THEN 1 ELSE 0 END AS usable_for_interval_statistics
FROM interval_records r,json_each(r.payload_json,'$.delta') n;
