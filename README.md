# Knapsack Blitz: SWAR-packed exact solver with per-case dispatch

[![make.fun](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![Rank](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/b19bay/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/rank.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![Reward](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/b19bay/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/reward.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)

An exact 0/1 knapsack solver in a single Python 3.13 file using only the standard library. It reads a batch of cases from `/input/<id>.in` and writes the optimal value per case to `/output/<id>.out`.

The solver dispatches per case on the four bounds the rules guarantee: an all-fit fast path first, then the cheapest of a SWAR-packed capacity DP or a SWAR-packed value DP (Python big integers as packed lanes, one big-int operation per item instead of per-cell loops), meet-in-the-middle for n ≤ 30, and a branch-and-bound safety net. It never reads stdin, never writes stdout, and never sleeps.

Built for [make.fun](https://make.fun). Referral code: sshpf2pk.
