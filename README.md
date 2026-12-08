# makefun-knapsack-2343

Exact 0/1 knapsack batch solver for the make.fun competition
`u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313`.

`main.py` (Python 3.13, standard library only) reads the single batch
file in `/input` and writes one maximum-value answer per case to the
matching file in `/output`. Per case it picks the cheapest exact method
for that case's shape: sum when everything usable fits, a DP over
capacities for small capacities, a DP over values for small total
values, meet in the middle for few items, and a Pareto frontier
otherwise. Both DPs pack one 64-bit field per cell into a big integer
and update all cells at once with SWAR arithmetic.

## License

MIT; see `LICENSE`.
