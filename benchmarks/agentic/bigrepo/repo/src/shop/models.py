from dataclasses import dataclass


@dataclass
class Item:
    name: str
    stock: int
    reserved: int = 0
    safety_stock: int = 0
    price_cents: int = 0
