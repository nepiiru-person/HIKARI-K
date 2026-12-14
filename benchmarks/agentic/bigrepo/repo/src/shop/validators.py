def validate_quantity(quantity: int) -> int:
    if quantity <= 0:
        raise ValueError("quantity must be positive")
    return quantity


def normalize_sku(sku: str) -> str:
    return sku.strip().upper().replace(" ", "-")
