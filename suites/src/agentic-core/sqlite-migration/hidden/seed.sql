CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT NOT NULL, email TEXT NOT NULL);
CREATE TABLE orders (id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id),
                     total_cents INTEGER NOT NULL, status TEXT NOT NULL, created TEXT NOT NULL);
INSERT INTO users VALUES (1, 'Ada', 'ADA@Example.com '), (2, 'Lin', 'lin@example.com'),
                         (3, 'Noor', ' Noor@Example.COM'), (4, 'Ravi', 'ravi@example.com');
INSERT INTO orders VALUES
  (1, 1, 1250, 'paid', '2025-01-03'), (2, 1, 800, 'refunded', '2025-01-09'),
  (3, 2, 4999, 'paid', '2025-02-11'), (4, 3, 100, 'paid', '2025-02-12'),
  (5, 3, 2300, 'paid', '2025-03-01'), (6, 1, 50, 'pending', '2025-03-02'),
  (7, 3, 700, 'refunded', '2025-03-04');
