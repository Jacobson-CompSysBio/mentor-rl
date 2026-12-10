# **S3: Paths and cross-layer routes**

S3 supplies the path context and trains path validity, layer decomposition, and the first connectivity reasoning. Paths are validated for validity and optimal length, and any optimal path is accepted.

# **S3.1: Shortest Path, Monoplex**

Given layer adjacencies along the region between the source and target, supply the shortest path between source and target.

# **S3.2: Shortest Path, Multiplex**

Given aggregate adjacencies and per-edge supporting layers, return the shortest path between source and target in the multiplex.

# **S3.3: Path Layer decomposition**

Given a path with its per-edge layers, return the number of hops in each layer

# **S3.4: Compare monoplex and multiplex paths**

Teach the meaning of a route that exists only across layers

# **S3.5: Connector and bridge node identification**

Given a small two-cluster subgraph with edges that join the clusters, identify the “bridge nodes” that connect the clusters
