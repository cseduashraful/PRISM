#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <vector>

struct ChunkResult {
    std::vector<double> ts_chunks;
    std::vector<int64_t> eid_chunks;
    std::vector<int64_t> other_node_chunks;
    std::vector<int64_t> node_ptr;
    std::vector<double> chunk_last_ts;
};

// Forward declare C++ functions
ChunkResult preprocess(
    const int64_t* src,
    const int64_t* dst,
    const double* ts,
    const int64_t* eid,
    int64_t num_events,
    int64_t num_nodes,
    int chunk_size
);

namespace py = pybind11;

using i64_array = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;
using f64_array = py::array_t<double, py::array::c_style | py::array::forcecast>;

template <typename T>
py::array_t<T> to_numpy(std::vector<T>&& v, std::vector<py::ssize_t> shape) {
    auto* owned = new std::vector<T>(std::move(v));
    py::capsule base(owned, [](void* p) { delete reinterpret_cast<std::vector<T>*>(p); });
    return py::array_t<T>(shape, owned->data(), base);
}

py::dict preprocess_py(
    i64_array src,
    i64_array dst,
    f64_array ts,
    i64_array eid,
    int64_t num_nodes,
    int chunk_size,
    int max_chunk_per_node
) {
    const int64_t* src_p = src.data();
    const int64_t* dst_p = dst.data();
    const double* ts_p = ts.data();
    const int64_t* eid_p = eid.data();
    const int64_t num_events = src.size();
    ChunkResult result;
    {
        py::gil_scoped_release release;
        result = preprocess(src_p, dst_p, ts_p, eid_p, num_events, num_nodes, chunk_size);
    }

    const py::ssize_t num_chunks = result.chunk_last_ts.size();
    py::dict output;
    output["ts_chunks"] = to_numpy(std::move(result.ts_chunks), {num_chunks, chunk_size});
    output["eid_chunks"] = to_numpy(std::move(result.eid_chunks), {num_chunks, chunk_size});
    output["other_node_chunks"] = to_numpy(std::move(result.other_node_chunks), {num_chunks, chunk_size});
    output["node_ptr"] = to_numpy(std::move(result.node_ptr), {num_nodes + 1});
    output["chunk_last_ts"] = to_numpy(std::move(result.chunk_last_ts), {num_chunks});
    return output;
}

PYBIND11_MODULE(preprocessor, m) {
    m.doc() = "High-performance preprocessor module (C++ + OpenMP)";

    m.def("preprocess", &preprocess_py,
          py::arg("src"), py::arg("dst"), py::arg("ts"), py::arg("eid"),
          py::arg("num_nodes"), py::arg("chunk_size") = 4, py::arg("max_chunk_per_node") = 3);
}
