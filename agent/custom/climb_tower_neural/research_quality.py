def inspect_purchase_wallets(quality, receipt, wallets, aliases):
    """Grade the stored links independently of the recorded purchase outcome."""
    fields = (("coins_before", "wallet_before_observation_id"),
              ("coins_after", "wallet_observation_id"),
              ("pipeline_coins_after", "pipeline_wallet_observation_id"))
    rid = receipt["record_id"]
    links = {link: receipt.get(link) for _, link in fields}
    status = receipt["confirmation_status"]
    if status != "confirmed":
        quality.issue(rid, "coins_after", "purchase_" + status,
                      "partial" if status == "wallet_missing" else "suspect", links)
    missing, conflicts = [], {}
    for amount_field, link in fields:
        expected = receipt.get(amount_field)
        reference = links[link]
        if expected is None and reference is None:
            continue
        wallet = wallets.get(aliases.get(reference, reference))
        if wallet is None:
            missing.append(link)
        elif expected is not None and (wallet.get("coin_complete") is not True or wallet.get("coin") != expected):
            conflicts[amount_field] = dict(expected=expected, observed=wallet.get("coin"))
    if missing:
        quality.issue(rid, "wallet_observation_id", "purchase_archive_wallet_missing", "partial",
                      dict(links, missing_fields=missing))
    if conflicts:
        quality.issue(rid, "wallet_observation_id", "purchase_archive_wallet_conflict", "suspect",
                      dict(links, conflicts=conflicts))
