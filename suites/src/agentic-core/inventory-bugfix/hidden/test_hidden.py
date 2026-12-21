import pytest

from inventory import Inventory


def test_weighted_average():
    inv = Inventory()
    inv.add("A", 2, 10.0)
    inv.add("A", 6, 2.0)
    assert inv.unit_cost("A") == pytest.approx(4.0)
    assert inv.value() == 32.0


def test_overdraw_raises_and_keeps_state():
    inv = Inventory()
    inv.add("A", 3, 1.5)
    with pytest.raises(ValueError):
        inv.remove("A", 4)
    assert inv.count("A") == 3
    with pytest.raises(ValueError):
        inv.remove("B", 1)


def test_zero_count_disappears_and_restarts():
    inv = Inventory()
    inv.add("A", 2, 5.0)
    inv.add("B", 1, 1.0)
    inv.remove("A", 2)
    assert inv.skus() == ["B"]
    inv.add("A", 1, 9.0)
    assert inv.unit_cost("A") == pytest.approx(9.0)
    assert inv.value() == 10.0


def test_partial_remove_keeps_cost():
    inv = Inventory()
    inv.add("A", 4, 2.5)
    inv.remove("A", 1)
    assert inv.count("A") == 3
    assert inv.unit_cost("A") == pytest.approx(2.5)
    assert inv.value() == 7.5
