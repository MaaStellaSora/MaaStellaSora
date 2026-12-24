"""One physical note purchase, confirmed by its wallet and inventory change."""
import uuid

from .note_catalog import has_purchase_capacity, melodies_by_id
from .shop_ui.purchase import NOTE_PURCHASE_NODE, capture_purchase, purchase_override


def _read_balance(context, runtime, melody, interactor):
    read = runtime.note_decisions.read_purchase_inventory(context, melody)
    restored = read.restored
    if restored and not context.tasker.stopping:
        interactor.update_image()
        restored = interactor.wait_for_shelf()
    return read.usable_counts.get(melody), restored


def purchase_note(context, runtime, handler, item, action):
    """Purchase once, close the notifications, then commit the matching slot.

    A successful Pipeline return is navigation evidence only. The note delta
    and the debit belong to the same operation before the next shop decision.
    None means no click was sent because its count is still unread or capped.
    """
    melody = melodies_by_id()[action.type]
    before = runtime.notes.purchase_balance(melody)
    if before is None:
        before, restored = _read_balance(context, runtime, melody, handler.interactor)
        if not restored or context.tasker.stopping:
            return False
        if before is None:
            return None
    if not has_purchase_capacity(before):
        return None
    operation_id = uuid.uuid4().hex
    runtime.notes.begin_purchase(operation_id, before, note_id=action.type,
        quantity=item.quantity, slot=item.grid_num)
    override = purchase_override(item, NOTE_PURCHASE_NODE)
    restored = target_confirmed = False
    with capture_purchase(runtime, item, handler.data.current_coin, operation_id=operation_id, source_type="buy",
                          shelf_generation_id=item.generation_id, slot=item.grid_num) as capture:
        try:
            pipeline_succeeded = capture.run(handler.interactor, override, entry=NOTE_PURCHASE_NODE,
                reward_observed="星塔_神经网络_商店_读取音符奖励")
            restored = pipeline_succeeded and not context.tasker.stopping
            if restored:
                handler.interactor.update_image()
                handler.read_goods_page_info()
                target_confirmed = runtime.notes.purchase_inventory_matches(operation_id)
                if not target_confirmed:
                    _, restored = _read_balance(context, runtime, melody, handler.interactor)
                    target_confirmed = runtime.notes.purchase_inventory_matches(operation_id)
        finally:
            debited = capture.wallet_receipt["debit_confirmed"] is True
            confirmed = restored and debited
            if debited:
                runtime.session.mark_shelf_purchased(item)
            runtime.notes.complete_purchase(operation_id, melody, debited=debited, target_confirmed=target_confirmed)
            capture.result.update(success=confirmed, reward_committed=confirmed and target_confirmed)
    return confirmed and not context.tasker.stopping
