# Limitations and wishlist
- The results may not be portable across supercomputing systems. It is more
  desirable to produce a version that is system-agnostic.
- The heuristics-based advisory can only be given for known top applications and needs
  to be implemented manually for various applications.
- Currently, only hardware info for NSCC Singapore systems are available. Extend it further
  in `perfpredict/utils/machine.py`
- The job script is customised for PBS, which is the job scheduler currently used
  for NSCC Singapore's systems.