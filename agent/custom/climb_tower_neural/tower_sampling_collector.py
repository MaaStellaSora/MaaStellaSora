"""Connect potential and shop readers to optional research observations."""
import uuid
from contextlib import contextmanager
from dataclasses import dataclass

from .shop_ui.handler import ShopHandler
from .sampling_evidence import raw_ocr
from .purchase_evidence import purchase_wallet_evidence


@dataclass
class OperationRead:
    links: dict
    coin_before: int | None

    def result_fields(self, result, *, next_offer_id=None):
        return dict(result=result, next_offer_id=next_offer_id, coin_before=self.coin_before,
                    **self.links)


@contextmanager
def observe_operation(collector, event, data, *, offer_id=None, operation_id=None,
                      recognitions=(), **fields):
    recording = collector.ensure_run()
    reward_chain_id, reward_source = collector.rewards.operation_links(offer_id)
    links = dict(operation_id=operation_id or uuid.uuid4().hex, offer_id=offer_id,
                 reward_chain_id=reward_chain_id, stock_scan_id=collector.stock_scan_id,
                 source_type=getattr(data.params, "potential_source", None), **fields)
    if reward_source is not None:
        links.update(reward_source)
    with collector.session.action_scope(**links):
        if not recording:
            yield None
            return
        coin_before = getattr(data, "current_coin", None)
        collector.emit(event + "_attempt", phase="before", coin_before=coin_before,
                       refresh_price=getattr(data, "refresh_cost", None), **links)
        with collector.reads.capture(event, **links) as read:
            read.recognitions.extend(recognitions)
            yield OperationRead(links, coin_before)


def record_potential_selection(collector, pending, observe_selected):
    """Link the accepted recognition to the selection without reading the frame again."""
    page_read = collector.reads.current
    first_recognition = len(page_read.recognitions) if page_read is not None else 0
    selected = observe_selected()
    if not selected:
        return False
    recognitions = page_read.recognitions[first_recognition:] if page_read is not None else ()
    operation_id = uuid.uuid4().hex
    with observe_operation(collector, "selection_result", pending.data,
            offer_id=pending.offer_id, operation_id=operation_id, recognitions=recognitions,
            selected_candidate_index=pending.potential.index) as operation:
        outcome = operation.result_fields(selected) if operation is not None else None
    if outcome is not None:
        collector.emit("selection_result", phase="after", coin_after=getattr(pending.data, "current_coin", None),
                       **outcome)
    if collector.enabled and collector.run_confirmed:
        collector.cache_selection(pending.potential, pending.offer_id, operation_id)
    return True


class ObservedPotentialHandler:
    """Delegate the official handler without adding attributes to its instance."""
    def __init__(self, handler, collector):
        self.handler = handler
        self.collector = collector
        self.offer_id = None
        read = collector.reads.current
        self.preload_records = list(read.recognitions) if read else []

    def __getattr__(self, name):
        return getattr(self.handler, name)

    def read_potentials_info(self):
        if not self.collector.enabled or not self.collector.run_confirmed:
            return self.handler.read_potentials_info()
        page = self.collector.prepare_offer(self.handler.data)
        page_read = self.collector.reads.new("potential_page", offer_id=page["offer_id"],
            reward_chain_id=page["reward_chain_id"])
        page_read.recognitions.extend(self.preload_records)
        self.preload_records = []
        with self.collector.reads.capture(read=page_read):
            result = self.handler.read_potentials_info()
        self.offer_id = self.collector.observe_offer(self.handler.data, page_read)
        return result

    def refresh(self):
        with observe_operation(self.collector, "refresh_result", self.handler.data,
                               offer_id=self.offer_id) as operation:
            result = self.handler.refresh()
        if operation is not None:
            next_offer_id = (self.collector.refresh_succeeded(self.offer_id, operation.links["operation_id"])
                             if result else None)
            self.collector.emit("refresh_result", phase="after",
                coin_after=getattr(self.handler.data, "current_coin", None),
                **operation.result_fields(result, next_offer_id=next_offer_id))
        return result


class ObservedShopHandler(ShopHandler):
    def __init__(self, interactor, data, collector):
        super().__init__(interactor, data, collector.session)
        self.collector = collector
        self.observed_stock_signature = None
        self.observed_stock_scan_id = None

    def read_goods_page_info(self, *, refresh_exhausted=False):
        if not self.collector.ensure_run():
            return super().read_goods_page_info(refresh_exhausted=refresh_exhausted)
        previous_generation = self.stock_generation_id
        self.collector.stock_scan_id = uuid.uuid4().hex
        with self.collector.reads.capture("shop_stock", stock_scan_id=self.collector.stock_scan_id,
                                    shop_visit_id=self.shop_visit_id) as read:
            result = super().read_goods_page_info(refresh_exhausted=refresh_exhausted)
        shelf = self.session.shelf_snapshot()
        self._record_stock(read, previous_generation, shelf)
        return result

    def refresh(self):
        recording = self.collector.ensure_run()
        previous_shelf = self.session.shelf_snapshot()
        previous_generation = (previous_shelf.generation_id
                               if previous_shelf.shop_visit_id == self.shop_visit_id else None)
        stock_read = None
        wallet = None

        def capture_frame(observe, image, *, new_scan):
            nonlocal stock_read, wallet
            action_read = self.collector.reads.current
            if stock_read is None or new_scan:
                stock_read = self.collector.reads.new("shop_refresh_frame", stock_scan_id=None,
                                                    shop_visit_id=self.shop_visit_id)
            previous_count = len(stock_read.recognitions)
            with self.collector.reads.capture(read=stock_read) as read:
                result = observe(image)
            action_read.recognitions.extend(read.recognitions[previous_count:])
            wallet = self._wallet_from_read(read)
            return result

        remaining_before = self.data.refresh_remaining if recording else None
        with observe_operation(self.collector, "shop_refresh_result", self.data) as operation:
            result = self._confirm_refresh(frame_capture=capture_frame if recording else None)
        if operation is not None:
            outcome = operation.result_fields(result.confirmed)
            if result.confirmed and not self.interactor.context.tasker.stopping:
                self.collector.stock_scan_id = uuid.uuid4().hex
                self._record_stock(stock_read, previous_generation, result.accepted.shelf, refreshed=True)
                self._complete_refresh_record(result, wallet, previous_shelf, remaining_before, outcome)
            else:
                self.collector.emit("shop_refresh_result", phase="after", coin_after=None, **outcome)
        return result

    def _enhance(self, checkout):
        cost = self.data.current_enhancement_cost
        estimate = getattr(self.data, "estimated_enhancement_cost", None)
        fields = {"estimated_enhancement_cost": estimate} if estimate is not None else {}
        failure = None
        with observe_operation(self.collector, "enhancement_result", self.data, **fields) as operation:
            if operation is None:
                return super()._enhance(checkout)
            operation_id = operation.links["operation_id"]
            with self.collector.session.purchase_wallet_capture(operation_id) as wallets:
                try:
                    result = super()._enhance(checkout)
                except Exception as error:
                    failure, result = error, None
        outcome = operation.result_fields(result)
        outcome.update(purchase_wallet_evidence(operation_id, cost, wallets["wallets"],
            before_wallet=wallets["before_wallet"], pipeline_wallet=self.collector.session.current_wallet_observation))
        if cost <= 0:
            outcome["debit_confirmed"] = None
        origin, take_id = self.collector.rewards.last_enhancement_take
        confirmation_id = take_id if origin == operation_id else None
        if checkout.pipeline_failure is not None:
            outcome["pipeline_failure"] = checkout.pipeline_failure
        outcome.update(pipeline_succeeded=checkout.pipeline_succeeded,
                       operation_confirmed=confirmation_id is not None, confirmation_record_id=confirmation_id,
                       confirmation_basis="enhancement_reward_take",
                       confirmation_status="confirmed" if confirmation_id is not None else "unconfirmed")
        self.collector.emit("enhancement_result", phase="after", coin_after=outcome["pipeline_coins_after"], **outcome)
        if failure is not None:
            raise failure
        return result

    def _record_stock(self, read, previous_generation, shelf, *, refreshed=False):
        if not self.collector.ensure_run():
            return
        data = self.data
        remaining = data.refresh_remaining
        generation = shelf.generation_id if shelf.shop_visit_id == self.shop_visit_id else None
        repeated = generation is not None and generation == previous_generation
        items = shelf.items
        by_slot = {item.grid_num - 1: item for item in items}
        slots = []
        for slot, rois in enumerate(data.params.item_rois):
            name = read.matching("星塔_节点_商店_购物_识别物品内容_agent", rois["name_roi"])
            price = read.matching(("星塔_神经网络_商店_识别物品价格",
                                   "星塔_节点_商店_购物_识别物品价格_agent"), rois["price_roi"])
            item = by_slot.get(slot)
            observed_item = None if item is None else dict(
                internal_name=None if "name" in item.missing else item.internal_name,
                quantity=None if "quantity" in item.missing else item.quantity,
                price=None if "price" in item.missing else item.price,
                display_name=item.display_name,
                trekker_specified=None if "name" in item.missing else item.trekker_specified,
                missing=list(item.missing))
            effective_price = observed_item.get("price") if observed_item else None
            slots.append(dict(slot=slot,
                item_instance_id=f"{generation}:{slot}" if generation else None, item=observed_item,
                effective_price=effective_price if effective_price is not None and effective_price >= 0 else None))
            if observed_item is None or observed_item.get("missing"):
                slots[-1]["unresolved_values"] = {key: list(dict.fromkeys(row.get("text", "") for row in raw_ocr(records)))
                    for key, records in (("name", name), ("price", price)) if records}
        signature = (generation, slots, data.current_coin, remaining,
                     getattr(data, "refresh_remaining_basis", "ocr"), data.refresh_cost)
        if repeated and self.observed_stock_signature == signature:
            self.collector.stock_scan_id = self.observed_stock_scan_id
            return
        self.observed_stock_signature = signature
        self.observed_stock_scan_id = self.collector.stock_scan_id
        self.collector.emit("shop_observed", phase="after", shop_event_type="stock_snapshot",
                  stock_scan_id=self.collector.stock_scan_id, shop_visit_id=self.shop_visit_id,
                  shop_entry_id=self.shop_visit_id, stock_generation_id=generation,
                  shelf_generation_id=generation, previous_shelf_generation_id=previous_generation,
                  shelf_generation_basis=("confirmed_refresh_operation" if refreshed else
                      "confirmed_global_refresh_counter" if generation and not repeated
                      and getattr(data, "refresh_remaining_basis", "ocr") == "global_confirmed_refreshes_exhausted" else
                      "visible_remaining_refresh_count" if generation and not repeated else
                      "same_visit_without_confirmed_refresh" if repeated else "refresh_count_not_observed"),
                  shelf_generation_complete=generation is not None,
                  repeated_scan=repeated, refresh_remaining=remaining,
                  refresh_remaining_observed=getattr(data, "refresh_remaining_observed", remaining),
                  refresh_remaining_basis=getattr(data, "refresh_remaining_basis", "ocr"),
                  payload=dict(slots=slots), coin=data.current_coin,
                  refresh_price=data.refresh_cost,
                  missing=list(shelf.completeness.missing))

    def _wallet_from_read(self, read):
        wallet = self.collector.last_wallet
        if wallet and wallet["coin_complete"] and wallet["recognition_record_id"] in read.record_ids:
            return wallet
        return None

    def _complete_refresh_record(self, result, wallet, previous_shelf, remaining_before, outcome):
        accepted = result.accepted
        coin_after = wallet["coin"] if wallet is not None else None
        debit_confirmed = coin_after is not None and coin_after == result.debit_coin
        remaining_after = accepted.remaining
        remaining_decreased = remaining_before > 0 and remaining_after == remaining_before - 1
        shelf_changed = accepted.shelf.items != previous_shelf.items
        success = True if debit_confirmed and (remaining_decreased or shelf_changed) else None
        outcome["result"] = success
        self.collector.emit("shop_refresh_result", phase="after", coin_after=coin_after,
                  success=success, operation_confirmed=success is True,
                  confirmation_basis="next_shelf_wallet_and_refresh_count_or_stock_change",
                  confirmation_status="confirmed" if success else "incomplete",
                  debit_confirmed=debit_confirmed, refresh_remaining_before=remaining_before,
                  refresh_remaining_after=remaining_after, refresh_remaining_decreased=remaining_decreased,
                  stock_read_complete=accepted.shelf.completeness.fields_complete, shelf_changed=shelf_changed,
                  next_stock_scan_id=self.collector.stock_scan_id,
                  wallet_observation_id=wallet["record_id"] if coin_after is not None else None,
                  **outcome)
