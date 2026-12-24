"""Normalize one purchase debit from linked, observed wallets.

The first complete wallet for the purchase operation precedes nested reward
refreshes; the pipeline's last wallet is a separate observation.
"""

from contextlib import contextmanager
from functools import cached_property


PURCHASE_WALLET_BASIS = "linked_purchase_wallet_difference"


def purchase_wallet_evidence(operation_id, price, wallets, *, before_wallet, pipeline_wallet):
    def amount(wallet):
        coin = wallet.get("coin") if wallet and wallet.get("coin_complete") and wallet.get("observation_id") else None
        return coin if coin is not None and coin >= 0 else None

    after_wallet = next((wallet for wallet in wallets
                         if wallet.get("operation_id") == operation_id and amount(wallet) is not None), None)
    if (before_wallet and pipeline_wallet
            and before_wallet.get("observation_id") == pipeline_wallet.get("observation_id")):
        pipeline_wallet = None
    before, after = amount(before_wallet), amount(after_wallet)
    debit = before - after if before is not None and after is not None else None
    confirmed = debit == price if debit is not None else None
    return dict(coins_before=before, coins_after=after,
                purchase_debit=debit, debit_confirmed=confirmed,
                operation_confirmed=confirmed is True,
                confirmation_basis=PURCHASE_WALLET_BASIS,
                confirmation_status=("wallet_missing" if confirmed is None else
                                     "confirmed" if confirmed else "amount_mismatch"),
                wallet_before_observation_id=(before_wallet or {}).get("observation_id"),
                wallet_observation_id=(after_wallet or {}).get("observation_id"),
                pipeline_coins_after=amount(pipeline_wallet),
                pipeline_wallet_observation_id=(pipeline_wallet or {}).get("observation_id"))


class PurchaseCapture:
    """Own one purchase's sampling and wallet result through exceptional exits."""
    def __init__(self, item, transaction, wallets, before_coin):
        self.wallets = wallets
        self.before_coin = before_coin
        self.item = item
        self.transaction = transaction
        self.pipeline_succeeded = None
        self.result = dict(success=False, reward_committed=False)

    def run(self, interactor, override, *, entry, **checkpoints):
        context = interactor.context
        result = context.run_task(entry, override)
        self.pipeline_succeeded = bool(result and result.status.succeeded)
        if not self.pipeline_succeeded and not context.tasker.stopping:
            # Offline wallet export also imports this module without MaaFramework.
            from .interactor import failed_pipeline_step
            failure = failed_pipeline_step(context, result, **checkpoints)
            failure.update(interactor.failure_evidence(context))
            if failure.get("visible_coin") is not None and self.before_coin >= 0:
                failure["visible_debit_matches"] = self.before_coin - failure["visible_coin"] == self.item.price
            self.result["pipeline_failure"] = failure
        return self.pipeline_succeeded

    @cached_property
    def wallet_receipt(self):
        return purchase_wallet_evidence(
            self.transaction["operation_id"], self.item.price, self.wallets["wallets"],
            before_wallet=self.wallets["before_wallet"],
            pipeline_wallet=self.wallets["pipeline_wallet"])


@contextmanager
def capture_purchase(runtime, item, transaction, before_coin):
    with runtime.session.purchase_wallet_capture(transaction["operation_id"]) as wallets:
        capture = PurchaseCapture(item, transaction, wallets, before_coin)
        with runtime.session.action_scope(**transaction), runtime.collector.reads.capture("purchase", **transaction):
            runtime.collector.emit("purchase_attempt", phase="before", coins=before_coin,
                wallet_before_observation_id=(wallets["before_wallet"] or {}).get("observation_id"),
                **transaction)
            try:
                yield capture
            finally:
                runtime.collector.emit("purchase_result", phase="after",
                    pipeline_succeeded=capture.pipeline_succeeded,
                    **capture.result, **capture.wallet_receipt, **transaction)
