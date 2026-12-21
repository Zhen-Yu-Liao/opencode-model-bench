"""Reference solutions for the agentic-core tasks: files to write, then a command run in the sandbox."""

INVENTORY = """s = open('inventory.py').read()
s = s.replace('/ qty)', '/ new_count)').replace('qty > count + 1', 'qty > count')
s = s.replace('        self.items[sku] = (count - qty, cost)',
              '        if count == qty:\\n            del self.items[sku]\\n        else:\\n            self.items[sku] = (count - qty, cost)')
open('inventory.py', 'w').write(s)
"""

INCIDENT = r"""import collections, json, re
rows = [re.match(r'(\S+) .*?\[12/Mar/2025:(\d\d:\d\d:\d\d) .*?" (\d{3}) ', l) for l in open('access.log')]
rows = [m.groups() for m in rows if m and '14:00:00' <= m.group(2) <= '14:30:00']
bad = [r for r in rows if r[2].startswith('5')]
ips = collections.Counter(r[0] for r in bad)
json.dump({'count_5xx': len(bad), 'first_5xx': min(r[1] for r in bad), 'last_5xx': max(r[1] for r in bad),
           'top_ips': [ip for ip, _ in sorted(ips.items(), key=lambda kv: (-kv[1], kv[0]))[:3]],
           'error_rate': round(len(bad) / len(rows), 3)}, open('incident.json', 'w'))
"""

SALES = r"""import csv, json
seen, orders, region, month = set(), 0, {}, {}
for r in csv.DictReader(open('sales.csv', newline='')):
    if r['order_id'] in seen:
        continue
    seen.add(r['order_id'])
    amount = r['amount'].replace('$', '').replace(',', '').strip()
    if not amount:
        continue
    d = r['date'].strip()
    ym = d[:7] if d[4] == '-' else f'{d[6:10]}-{d[3:5]}'
    name = r['region'].strip().title()
    orders += 1
    region[name] = region.get(name, 0) + float(amount)
    month[ym] = month.get(ym, 0) + float(amount)
json.dump({'orders': orders, 'by_region': {k: round(v, 2) for k, v in region.items()},
           'by_month': {k: round(v, 2) for k, v in month.items()}}, open('report.json', 'w'))
"""

MIGRATE = """import sqlite3, sys
con = sqlite3.connect(sys.argv[1])
con.execute("UPDATE users SET email = lower(trim(email))")
if 'lifetime_cents' not in [r[1] for r in con.execute('PRAGMA table_info(users)')]:
    con.execute('ALTER TABLE users ADD COLUMN lifetime_cents INTEGER NOT NULL DEFAULT 0')
con.execute("UPDATE users SET lifetime_cents = (SELECT coalesce(sum(total_cents), 0) FROM orders "
            "WHERE orders.user_id = users.id AND status = 'paid')")
con.execute('CREATE INDEX IF NOT EXISTS idx_orders_user_status ON orders(user_id, status)')
con.commit()
"""

WORDFREQ = """import argparse, collections, re, sys
cli = argparse.ArgumentParser()
cli.add_argument('file')
cli.add_argument('--top', type=int)
cli.add_argument('--min-length', type=int, default=1)
cli.add_argument('--ignore')
a = cli.parse_args()
if a.top is not None and a.top < 1:
    cli.error('--top must be positive')
def read(path):
    try:
        return open(path, encoding='utf-8').read()
    except OSError:
        print(f'error: cannot read {path}', file=sys.stderr)
        sys.exit(2)
text = read(a.file)
stop = set(w.strip().lower() for w in read(a.ignore).splitlines() if w.strip()) if a.ignore else set()
words = [w for w in re.findall('[a-z]+', text.lower()) if len(w) >= a.min_length and w not in stop]
for word, n in sorted(collections.Counter(words).items(), key=lambda kv: (-kv[1], kv[0]))[:a.top]:
    print(word, n)
"""

REFS = {"inventory-bugfix": ({"fix.py": INVENTORY}, "python3 fix.py"),
        "log-incident": ({"solve.py": INCIDENT}, "python3 solve.py"),
        "sales-report": ({"solve.py": SALES}, "python3 solve.py"),
        "sqlite-migration": ({"migrate.py": MIGRATE}, "true"),
        "wordfreq-cli": ({"wordfreq.py": WORDFREQ}, "true")}
