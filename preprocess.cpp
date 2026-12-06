#include <tuple>
#include <algorithm>
#include <limits>
#include <omp.h>
#include <cstdint>
#include <vector>

using namespace std;

struct ChunkResult {
    vector<double> ts_chunks;
    vector<int64_t> eid_chunks;
    vector<int64_t> other_node_chunks;
    vector<int64_t> node_ptr;
    vector<double> chunk_last_ts;
};

const double INF = numeric_limits<double>::infinity();
using Edge = tuple<double, int64_t, int64_t>; // (timestamp, eid, other_node)

ChunkResult preprocess(
    const int64_t* src,
    const int64_t* dst,
    const double* ts,
    const int64_t* eid,
    int64_t num_events,
    int64_t num_nodes,
    int chunk_size
) {
    vector<int64_t> edge_ptr(num_nodes + 1, 0);
    for (int64_t i = 0; i < num_events; i++) {
        edge_ptr[dst[i] + 1]++;
        if (dst[i] != src[i])
            edge_ptr[src[i] + 1]++;
    }
    for (int64_t n = 0; n < num_nodes; n++)
        edge_ptr[n + 1] += edge_ptr[n];

    vector<Edge> edges(edge_ptr[num_nodes]);
    vector<int64_t> fill(edge_ptr.begin(), edge_ptr.end() - 1);
    for (int64_t i = 0; i < num_events; i++) {
        edges[fill[dst[i]]++] = Edge(ts[i], eid[i], src[i]);
        if (dst[i] != src[i])
            edges[fill[src[i]]++] = Edge(ts[i], eid[i], dst[i]);
    }

    ChunkResult r;
    r.node_ptr.assign(num_nodes + 1, 0);
    for (int64_t n = 0; n < num_nodes; n++)
        r.node_ptr[n + 1] = r.node_ptr[n] + (edge_ptr[n + 1] - edge_ptr[n] + chunk_size - 1) / chunk_size;

    const int64_t num_chunks = r.node_ptr[num_nodes];
    r.ts_chunks.assign(num_chunks * chunk_size, INF);
    r.eid_chunks.assign(num_chunks * chunk_size, -1);
    r.other_node_chunks.assign(num_chunks * chunk_size, -1);
    r.chunk_last_ts.assign(num_chunks, INF);

    #pragma omp parallel for schedule(dynamic)
    for (int64_t n = 0; n < num_nodes; n++) {
        sort(edges.begin() + edge_ptr[n], edges.begin() + edge_ptr[n + 1]);
        for (int64_t j = edge_ptr[n]; j < edge_ptr[n + 1]; j++) {
            const int64_t local = j - edge_ptr[n];
            const int64_t pos = (r.node_ptr[n] + local / chunk_size) * chunk_size + local % chunk_size;
            r.ts_chunks[pos] = get<0>(edges[j]);
            r.eid_chunks[pos] = get<1>(edges[j]);
            r.other_node_chunks[pos] = get<2>(edges[j]);
        }
        for (int64_t c = r.node_ptr[n]; c < r.node_ptr[n + 1]; c++)
            r.chunk_last_ts[c] = r.ts_chunks[c * chunk_size + chunk_size - 1];
    }

    return r;
}
