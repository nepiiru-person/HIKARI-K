from .models import Item


def available(item: Item) -> int:
    return item.stock - item.reserved


def is_low(item: Item, threshold: int = 2) -> bool:
    return available(item) <= threshold
