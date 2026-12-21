`seed.sql` creates a small SQLite shop database. Write `migrate.py` so that `python migrate.py <database file>` upgrades an existing database in place:

1. Normalise `users.email`: trim spaces and lower-case it.
2. Add a column `users.lifetime_cents INTEGER NOT NULL DEFAULT 0` holding the sum of `total_cents` of the user's **paid** orders (0 when there are none).
3. Create an index named `idx_orders_user_status` on `orders(user_id, status)`.
4. Running the script again on an already migrated database must succeed and change nothing.

Use only the Python standard library (`sqlite3`). You can create a test database with `python -c "import sqlite3; sqlite3.connect('shop.db').executescript(open('seed.sql').read())"`.
