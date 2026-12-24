# Beat the slime mould entry

`entry.py` designs a railway from population cells and population peaks.

Method, in short:

1. Estimate the real railway's people-near share, mean detour and cut-off
   share from population shape alone: total population, the radius holding
   80% of people, median peak distance, median population near a peak, and
   the peak spanning-tree length. Targets add a safety margin to each
   estimate.
2. Candidate stations are the peaks plus dense population centres. Candidate
   track comes from Delaunay triangulation and nearest neighbours.
3. A greedy repair adds track by coverage, bridge-covering and detour
   benefit per kilometre until the targets are met, then pruning removes
   redundant track.
4. Large-neighbourhood search repeatedly drops and repairs parts of the
   network, and station positions are relocated toward nearby population
   and neighbouring stations.

The recipe is deterministic, uses fixed seeds and fixed step counts, reads
only the city file it is given, and writes only the network file.

Practice score with the supplied scorer: 61.2, beating the real railway in
all five practice cities.
