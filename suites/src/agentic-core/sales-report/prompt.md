`sales.csv` is a raw export from three systems and is messy. Produce `report.json` in the working directory with exactly this shape:

```json
{"orders": <number of orders counted>,
 "by_region": {"<Region>": <total>, ...},
 "by_month": {"YYYY-MM": <total>, ...}}
```

Cleaning rules:
- `order_id` identifies an order; if it appears more than once, count only its first row.
- Skip rows whose amount is empty.
- Amounts may contain `$`, thousands separators and surrounding spaces.
- Dates are either `YYYY-MM-DD` or `DD/MM/YYYY`.
- Region names differ in case and surrounding spaces; report them in title case (e.g. `North`).
- Round every total to 2 decimals. Regions and months with no counted orders are left out.

You may write any helper scripts you like; only `report.json` is graded.
