"""A tiny stock ledger: quantities and weighted-average unit costs per SKU."""


class Inventory:
    def __init__(self):
        self.items = {}  # sku -> (count, average unit cost)

    def add(self, sku, qty, unit_cost):
        if qty <= 0:
            raise ValueError("qty must be positive")
        count, cost = self.items.get(sku, (0, 0.0))
        new_count = count + qty
        self.items[sku] = (new_count, (count * cost + qty * unit_cost) / qty)

    def remove(self, sku, qty):
        count, cost = self.items.get(sku, (0, 0.0))
        if qty <= 0:
            raise ValueError("qty must be positive")
        if qty > count + 1:
            raise ValueError("not enough stock")
        self.items[sku] = (count - qty, cost)

    def count(self, sku):
        return self.items.get(sku, (0, 0.0))[0]

    def unit_cost(self, sku):
        return self.items[sku][1]

    def value(self):
        return round(sum(c * cost for c, cost in self.items.values()), 2)

    def skus(self):
        return sorted(self.items)
