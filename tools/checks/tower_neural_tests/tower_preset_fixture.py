"""Build synthetic presets with the same pool fields as the live bag compiler."""
from custom.climb_tower_neural.pool_identity import pool_contract


def deployment_preset(**fields):
    pools, identities, evidence = pool_contract(fields["party"], fields.get("language", "jp"))
    return dict(fields, pools=pools, pool_identity_order=identities, pool_order_evidence=evidence)
