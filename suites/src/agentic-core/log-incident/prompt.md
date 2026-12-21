On-call asked for a quick incident summary. `access.log` is an nginx access log (combined format, times in UTC) from 12 March 2025.

For the window from 14:00:00 to 14:30:00 inclusive, write `incident.json`:

```json
{"count_5xx": <number of responses with status 500-599 in the window>,
 "first_5xx": "HH:MM:SS of the first such response",
 "last_5xx": "HH:MM:SS of the last such response",
 "top_ips": ["the three client IPs with the most 5xx responses in the window, most first; ties by IP string ascending"],
 "error_rate": <5xx responses / all responses in the window, rounded to 3 decimals>}
```
