"""Connect potential and shop readers to optional research observations."""
import uuid
from contextlib import contextmanager
from dataclasses import dataclass

from .potential import ModelPotentialHandler
from .purchase_evidence import purchase_wallet_evidence
from .sampling_evidence import raw_ocr
from .shop_ui.handler import ShopHandler


@dataclass
class OperationRead:
    links: dict
    coin_before: int | None

    def result_fields(self, result, *, next_offer_id=None):
        return dict(result=result, next_offer_id=next_offer_id, coin_before=self.coin_before,
                    **self.links)


@contextmanager
def observe_operation(collector, event, data, *, offer_id=None, **fields):
    recording = collector.recording
    reward_chain_id, reward_source = collector.rewards.operation_links(offer_id)
    links = dict(operation_id=uuid.uuid4().hex, offer_id=offer_id,
                 reward_chain_id=reward_chain_id, stock_scan_id=collector.stock_scan_id,
                 source_type=getattr(data.params, "potential_source", None), **fields)
    if reward_source is not None:
        links.update(reward_source)
    with collector.session.action_scope(**links):
        if not recording:
            yield None
            return
        coin_before = data.current_coin
        collector.emit(event + "_attempt", phase="before", coin_before=coin_before,
                       refresh_price=data.refresh_cost, **links)
        with collector.reads.capture(event, **links):
            yield OperationRead(links, coin_before)


def record_potential_selection(collector, pending, observe_selected):
    """Record the accepted selection under one operation id."""
    selected = observe_selected()
    if not selected:
        return False
    with observe_operation(collector, "selection_result", pending.data, offer_id=pending.offer_id,
                           selected_candidate_index=pending.potential.index) as operation:
        pass
    if operation is not None:
        collector.emit("selection_result", phase="after", coin_after=pending.data.current_coin,
                       **operation.result_fields(selected))
        collector.cache_selection(pending.potential, pending.offer_id, operation.links["operation_id"])
    return True


class ObservedPotentialHandler(ModelPotentialHandler):
    def __init__(self, interactor, data, runtime):
        super().__init__(interactor, data, runtime)
        self.collector = runtime.collector

    def read_potentials_info(self):
        if not self.collector.recording:
            return super().read_potentials_info()
        page = self.collector.prepare_offer(self.data)
        page_read = self.collector.reads.new("potential_page", offer_id=page["offer_id"],
            reward_chain_id=page["reward_chain_id"])
        with self.collector.reads.capture(read=page_read):
            result = super().read_potentials_info()
        self.offer_id = self.collector.observe_offer(self.data, page_read)
        return result

    def refresh(self):
        with observe_operation(self.collector, "refresh_result", self.data,
                               offer_id=self.offer_id) as operation:
            result = super().refresh()
        if operation is not None:
            next_offer_id = (self.collector.refresh_succeeded(self.offer_id, operation.links["operation_id"])
                             if result else None)
            self.collector.emit("refresh_result", phase="after",
                coin_after=self.data.current_coin,
                **operation.result_fields(result, next_offer_id=next_offer_id))
        return result


class ObservedShopHandler(ShopHandler):
    """Record the shelf reads and operations whose outcome ShopHandler alone decides."""
    def __init__(self, interactor, data, collector):
        super().__init__(interactor, data, collector.session)
        self.collector = collector
        self.observed_stock_signature = None
        self.observed_stock_scan_id = None

    def read_goods_page_info(self, *, refresh_exhausted=False):
        if not self.collector.recording:
            return super().read_goods_page_info(refresh_exhausted=refresh_exhausted)
        previous_generation = self.stock_generation_id
        self.collector.stock_scan_id = uuid.uuid4().hex
        with self.collector.reads.capture("shop_stock", stock_scan_id=self.collector.stock_scan_id,
                                          shop_visit_id=self.shop_visit_id) as read:
            result = super().read_goods_page_info(refresh_exhausted=refresh_exhausted)
        self._record_stock(read, previous_generation)
        return result

    def refresh(self):
        reads, previous = self.collector.reads, self.session.shelf_snapshot()
        previous_generation, remaining_before = self.stock_generation_id, self.data.refresh_remaining
        stock_read = None

        def frame_scope(new_scan):
            nonlocal stock_read
            if new_scan:
                stock_read = reads.new("shop_refresh_frame", stock_scan_id=None, shop_visit_id=self.shop_visit_id)
            return reads.capture(read=stock_read)

        with observe_operation(self.collector, "shop_refresh_result", self.data) as operation:
            if operation is None:
                return super().refresh()
            result = super().refresh(frame_scope=frame_scope)
        outcome = operation.result_fields(result.confirmed)
        if result.confirmed and not self.interactor.context.tasker.stopping:
            self.collector.stock_scan_id = uuid.uuid4().hex
            self._record_stock(stock_read, previous_generation, refreshed=True)
            self._complete_refresh_record(result, stock_read.wallet, previous, remaining_before, outcome)
        else:
            self.collector.emit("shop_refresh_result", phase="after", coin_after=None, **outcome)
        return result

    def enhance(self, checkout):
        cost, estimate = self.data.current_enhancement_cost, self.data.estimated_enhancement_cost
        fields = {"estimated_enhancement_cost": estimate} if estimate is not None else {}
        operation = result = None
        try:
            with observe_operation(self.collector, "enhancement_result", self.data, **fields) as operation:
                if operation is None:
                    return super().enhance(checkout)
                operation_id = operation.links["operation_id"]
                with self.session.purchase_wallet_capture(operation_id) as wallets:
                    result = super().enhance(checkout)
            return result
        finally:
            if operation is not None:
                evidence = purchase_wallet_evidence(operation_id, cost, **wallets)
                if cost <= 0:
                    evidence["debit_confirmed"] = None
                self._record_enhancement(operation, result, checkout, evidence)

    def _record_enhancement(self, operation, result, checkout, evidence):
        origin, take_id = self.collector.rewards.last_enhancement_take
        confirmation_id = take_id if origin == operation.links["operation_id"] else None
        outcome = operation.result_fields(result)
        outcome.update(evidence, pipeline_succeeded=checkout.pipeline_succeeded,
                       operation_confirmed=confirmation_id is not None, confirmation_record_id=confirmation_id,
                       confirmation_basis="enhancement_reward_take",
                       confirmation_status="confirmed" if confirmation_id is not None else "unconfirmed")
        if checkout.pipeline_failure is not None:
            outcome["pipeline_failure"] = checkout.pipeline_failure
        self.collector.emit("enhancement_result", phase="after", coin_after=outcome["pipeline_coins_after"], **outcome)

    def _record_stock(self, read, previous_generation, *, refreshed=False):
        data, shelf = self.data, self.session.shelf_snapshot()
        remaining = data.refresh_remaining
        generation = self.stock_generation_id
        repeated = generation is not None and generation == previous_generation
        items = shelf.items
        by_slot = {item.grid_num - 1: item for item in items}
        slots = []
        for slot, rois in enumerate(data.params.item_rois):
            name = read.matching("星塔_节点_商店_购物_识别物品内容_agent", rois["name_roi"])
            price = read.matching("星塔_神经网络_商店_识别物品价格", rois["price_roi"])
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
                     data.refresh_remaining_basis, data.refresh_cost)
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
                      and data.refresh_remaining_basis == "global_confirmed_refreshes_exhausted" else
                      "visible_remaining_refresh_count" if generation and not repeated else
                      "same_visit_without_confirmed_refresh" if repeated else "refresh_count_not_observed"),
                  shelf_generation_complete=generation is not None,
                  repeated_scan=repeated, refresh_remaining=remaining,
                  refresh_remaining_observed=data.refresh_remaining_observed,
                  refresh_remaining_basis=data.refresh_remaining_basis,
                  slots=slots, coin=data.current_coin,
                  refresh_price=data.refresh_cost,
                  missing=list(shelf.completeness.missing))

    def _complete_refresh_record(self, result, wallet, previous, remaining_before, outcome):
        shelf = self.session.shelf_snapshot()
        if wallet is not None and not wallet["coin_complete"]:
            wallet = None
        coin_after = wallet["coin"] if wallet is not None else None
        debit_confirmed = coin_after is not None and coin_after == result.debit_coin
        success = True if debit_confirmed else None
        outcome["result"] = success
        self.collector.emit("shop_refresh_result", phase="after", coin_after=coin_after,
                  success=success, operation_confirmed=debit_confirmed,
                  confirmation_basis="next_shelf_wallet_and_refresh_count_or_stock_change",
                  confirmation_status="confirmed" if success else "incomplete",
                  debit_confirmed=debit_confirmed, refresh_remaining_before=remaining_before,
                  refresh_remaining_after=self.data.refresh_remaining, refresh_remaining_decreased=True,
                  stock_read_complete=shelf.completeness.fields_complete, shelf_changed=shelf.items != previous.items,
                  next_stock_scan_id=self.collector.stock_scan_id,
                  wallet_observation_id=wallet["record_id"] if wallet is not None else None,
                  **outcome)
