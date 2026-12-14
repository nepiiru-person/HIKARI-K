# Task: inventory availability

The `shop` package has failing tests.

`shop.inventory.available(item)` must return:

```
max(0, item.stock - item.reserved - item.safety_stock)
```

It must never return a negative number. The current implementation ignores
`safety_stock` and can go negative.

Find the relevant module, patch it, and run the whole test suite. Do not modify
the tests. Finish only when pytest passes.
