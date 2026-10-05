# Limitations and wishlist
- The results may not be portable across supercomputing systems. It is more
  desirable to produce a version that is system-agnostic.
- The heuristics-based advisory can only be given for known top applications and needs
  to be implemented manually for various applications.
- Currently, only hardware info for NSCC Singapore systems (ASPIRE 2A and ASPIRE 2B)
  are available. Extend it further in `perfpredict/utils/machine.py`
- The ASPIRE 2B heuristics are currently assumed to be the same as ASPIRE 2A, pending
  2B-specific benchmarking; the 2A/GPU "rules-of-thumb" and the A100-to-CPU-node
  equivalence quoted in the docs are 2A benchmarks.
- The job script is customised for PBS, which is the job scheduler currently used
  for NSCC Singapore's systems.