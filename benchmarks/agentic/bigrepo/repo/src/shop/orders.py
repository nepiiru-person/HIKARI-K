from .models import Item
from .pricing import unit_price
from .discounts import discount_for


def order_total(item: Item, quantity: int) -> float:
    gross = unit_price(item) * quantity
    return round(gross * (1 - discount_for(quantity)), 2)
