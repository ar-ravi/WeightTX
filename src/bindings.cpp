#include "weighttx/cow_store.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <cstdint>
#include <stdexcept>

namespace nb = nanobind;
using Store = weighttx::CowSafetensorsStore;
using weighttx::DType;
using namespace nb::literals;

template<typename T>
nb::ndarray<nb::numpy, const T, nb::c_contig> tensor_view(nb::handle self, const std::string& name, DType dtype) {
    const auto view = nb::cast<Store&>(self).read_tensor(name);
    if (view.meta.dtype != dtype) throw std::invalid_argument("wrong dtype for tensor view");
    return {reinterpret_cast<const T*>(view.bytes.data()), view.meta.shape.size(), view.meta.shape.data(), self};
}

NB_MODULE(_weighttx, module) {
    nb::class_<weighttx::TensorMeta>(module, "TensorMeta")
        .def_prop_ro("dtype", [](const weighttx::TensorMeta& meta) { return std::string(weighttx::dtype_name(meta.dtype)); })
        .def_ro("shape", &weighttx::TensorMeta::shape)
        .def_ro("nbytes", &weighttx::TensorMeta::nbytes);
    nb::class_<weighttx::PatchStats>(module, "PatchStats")
        .def_ro("tensors_touched", &weighttx::PatchStats::tensors_touched)
        .def_ro("num_changed_elements", &weighttx::PatchStats::num_changed_elements)
        .def_ro("total_elements", &weighttx::PatchStats::total_elements)
        .def_ro("l2_norm", &weighttx::PatchStats::l2_norm)
        .def_ro("linf_norm", &weighttx::PatchStats::linf_norm)
        .def_ro("max_rel_change", &weighttx::PatchStats::max_rel_change)
        .def_ro("sha256_after", &weighttx::PatchStats::sha256_after);
    nb::class_<Store>(module, "CowStore")
        .def(nb::init<const std::filesystem::path&, const std::filesystem::path&, bool>(),
             "checkpoint"_a, "wal_path"_a = "", "prefetch"_a = false)
        .def("tensor_meta", [](const Store& store, const std::string& name) { return store.read_tensor(name).meta; })
        .def("tensor_names", &Store::tensor_names)
        .def("get_tensor_u16_view", [](nb::handle self, const std::string& name) {
            return tensor_view<std::uint16_t>(self, name, DType::bf16);
        })
        .def("get_tensor_f32_view", [](nb::handle self, const std::string& name) {
            return tensor_view<float>(self, name, DType::f32);
        })
        .def("get_tensor_f16_view", [](nb::handle self, const std::string& name) {
            auto raw = nb::cast(tensor_view<std::uint16_t>(self, name, DType::f16));
            return raw.attr("view")(nb::module_::import_("numpy").attr("float16"));
        })
        .def("write_tensor_bytes", [](Store& store, const std::string& name, nb::bytes bytes) {
            store.write_tensor_bytes(name, std::as_bytes(std::span(bytes.c_str(), bytes.size())));
        })
        .def("write_tensor_bytes", [](Store& store, const std::string& name,
                                     nb::ndarray<nb::numpy, const std::uint8_t, nb::c_contig> bytes) {
            store.write_tensor_bytes(name, std::as_bytes(std::span(bytes.data(), bytes.size())));
        }, "name"_a, "bytes"_a.noconvert())
        .def("clone_tensor", &Store::clone_tensor, "source"_a, "destination"_a, "replace"_a = false)
        .def("begin_tx", &Store::begin_tx)
        .def("commit", &Store::commit)
        .def("rollback", &Store::rollback)
        .def("in_transaction", &Store::in_transaction)
        .def("save_candidate", &Store::save_candidate)
        .def("drop_candidate", &Store::drop_candidate)
        .def("restore_candidate", &Store::restore_candidate)
        .def("dirty_tensors", &Store::dirty_tensors)
        .def("clear_dirty", &Store::clear_dirty)
        .def("parameter_count", &Store::parameter_count)
        .def("candidate_stats", &Store::candidate_stats)
        .def("pending_stats", &Store::pending_stats)
        .def("row_add_scaled", [](Store& store, const std::string& name, std::size_t row,
                                   const std::vector<double>& vector, double scale) {
            store.row_add_scaled(name, row, vector, scale);
        })
        .def("rank1_update", [](Store& store, const std::string& name, const std::vector<double>& u,
                                const std::vector<double>& v, double alpha) {
            store.rank1_update(name, u, v, alpha);
        })
        .def("apply_submatrix_patch", [](Store& store, const std::string& name,
                                         const std::vector<std::size_t>& rows, const std::vector<std::size_t>& cols,
                                         const std::vector<double>& delta) {
            store.apply_submatrix_patch(name, rows, cols, delta);
        })
        .def("export_safetensors", &Store::export_safetensors);
    module.def("replay_audit", [](const std::filesystem::path& path) {
        const auto audit = weighttx::replay_audit(path);
        nb::dict out;
        out["records"] = audit.records;
        out["committed"] = audit.committed;
        out["rolled_back"] = audit.rolled_back;
        out["head"] = audit.head;
        out["open_transaction"] = audit.open_transaction;
        out["incomplete_tail"] = audit.incomplete_tail;
        return out;
    });
}
