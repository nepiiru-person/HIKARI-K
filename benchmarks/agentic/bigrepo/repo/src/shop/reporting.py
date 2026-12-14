from .models import Item


def reorder_needed(item: Item) -> bool:
    return item.stock < item.safety_stock


def stock_value(item: Item) -> float:
    return round(item.stock * item.price_cents / 100.0, 2)
