"""Rules for matching an event with its inventory observations."""
from .note_interval import event_sources
from .note_inventory import complete_in_scope


def event_scope(interval, visible_melodies):
    if interval.required_scope is not None:
        return interval.required_scope
    return tuple(dict.fromkeys((*visible_melodies, *(source.note_effect.melody
        for source in event_sources(interval) if source.note_effect and source.note_effect.melody))))


def matches_event_result(source, scope, before, after):
    clicked = source.click_revision
    if (after is None or after["revision"] != clicked + 1 or not complete_in_scope(before, scope)):
        return False
    changes = {key: after["counts"][key] - before["counts"][key] for key in scope
               if after["counts"][key] != before["counts"][key]}
    effect = source.note_effect
    if effect is None:
        return source.model_event_id is not None and not source.spends_notes and not changes
    direction = -1 if effect.operation == "spend" else 1
    if effect.selection == "specified":
        return changes == {effect.melody: direction * effect.count}
    return all(change * direction > 0 for change in changes.values()) and (
        sum(changes.values()) == direction * effect.count)
