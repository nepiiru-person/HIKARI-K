from .models import Item


def unit_price(item: Item) -> float:
    return round(item.price_cents / 100.0, 2)


def price_with_tax(item: Item, rate: float) -> float:
    return round(unit_price(item) * (1 + rate), 2)
