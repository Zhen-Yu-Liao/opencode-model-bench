Users report three problems with `inventory.py`, a small stock ledger:

1. After buying the same SKU twice at different prices, the average unit cost is wrong. It must be the quantity-weighted average of all purchases still in stock.
2. It is possible to remove one more unit than is in stock. Removing more than the current count must raise `ValueError` and leave the ledger unchanged.
3. A SKU whose count drops to zero still shows up in `skus()`. It must disappear (and adding it again later starts a fresh average).

Fix the bugs without changing the public API. `test_inventory.py` has a couple of tests; add more if you like. The task is graded by hidden tests.
