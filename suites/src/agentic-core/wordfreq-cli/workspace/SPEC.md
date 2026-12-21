# wordfreq

    python wordfreq.py FILE [--top N] [--min-length K] [--ignore STOPFILE]

- Read FILE as UTF-8. Lower-case it. A word is a maximal run of the letters a-z; everything else separates words (so "don't" is "don" and "t", and "café" is "caf").
- Drop words shorter than K letters (`--min-length`, default 1) and words listed in STOPFILE (one word per line, compared lower-cased, blank lines ignored).
- Print one line per word: the word, one space, its count. Order by count descending, then word ascending.
- `--top N` prints only the first N lines (default: all). N must be a positive integer.
- If FILE or STOPFILE does not exist, print `error: cannot read <path>` to standard error and exit with status 2. Invalid options also exit with status 2 (argparse's behaviour is fine).
- An empty result prints nothing and exits 0.
