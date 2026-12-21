from inventory import Inventory


def test_single_purchase():
    inv = Inventory()
    inv.add("A", 2, 3.0)
    assert inv.count("A") == 2
    assert inv.value() == 6.0


def test_removing_everything():
    inv = Inventory()
    inv.add("A", 2, 3.0)
    inv.remove("A", 2)
    assert inv.count("A") == 0
