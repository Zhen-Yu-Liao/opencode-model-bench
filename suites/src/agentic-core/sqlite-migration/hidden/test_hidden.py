import sqlite3
import subprocess
import sys
from pathlib import Path

SEED = (Path(__file__).parent / "seed.sql").read_text(encoding="utf-8")  # read before any solution code runs


def build(tmp_path):
    db = tmp_path / "shop.db"
    with sqlite3.connect(db) as con:
        con.executescript(SEED)
    return db


def migrate(db):
    subprocess.run([sys.executable, "migrate.py", str(db)], check=True, timeout=60)


def snapshot(db):
    with sqlite3.connect(db) as con:
        users = con.execute("SELECT id, name, email, lifetime_cents FROM users ORDER BY id").fetchall()
        index = [r[2] for r in con.execute("PRAGMA index_info(idx_orders_user_status)")]  # indexed columns, in order
        orders = con.execute("SELECT * FROM orders ORDER BY id").fetchall()
    return users, index, orders


def test_migration_and_rerun(tmp_path):
    db = build(tmp_path)
    migrate(db)
    users, index, orders = snapshot(db)
    assert users == [(1, "Ada", "ada@example.com", 1250), (2, "Lin", "lin@example.com", 4999),
                     (3, "Noor", "noor@example.com", 2400), (4, "Ravi", "ravi@example.com", 0)]
    assert index == ["user_id", "status"]
    assert len(orders) == 7
    migrate(db)
    assert snapshot(db) == (users, index, orders)


def test_column_is_not_null_with_default(tmp_path):
    db = build(tmp_path)
    migrate(db)
    with sqlite3.connect(db) as con:
        cols = {row[1]: row for row in con.execute("PRAGMA table_info(users)")}
        con.execute("INSERT INTO users (id, name, email) VALUES (9, 'New', 'new@example.com')")
        assert con.execute("SELECT lifetime_cents FROM users WHERE id = 9").fetchone() == (0,)
    assert cols["lifetime_cents"][3] == 1
