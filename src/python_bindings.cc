/**
 * @file python_bindings.cc
 * @brief pybind11 module `_dli_native` exposing Graph, ExecutionState, Engine and load_weights
 * to Python.
 */

#include <ATen/ATen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/csrc/utils/pybind.h>

#include <map>
#include <string>
#include <utility>

#include "dli/engine.h"
#include "dli/graph.h"
#include "dli/tensor.h"
#include "dli/weights.h"

namespace py = pybind11;

namespace dli {
namespace {

/// Converts a Python dict of name to torch.Tensor into a TensorMap.
TensorMap tensorMapFromPython(const py::dict& tensors) {
  TensorMap result;
  for (const auto& item : tensors) {
    auto name = py::cast<std::string>(item.first);
    auto tensor = py::cast<at::Tensor>(item.second);
    result.emplace(std::move(name), Tensor(std::move(tensor)));
  }
  return result;
}

/// Converts a TensorMap into a Python dict of name to torch.Tensor.
py::dict tensorMapToPython(const TensorMap& tensors) {
  py::dict result;
  for (const auto& [name, tensor] : tensors) {
    result[py::str(name)] = py::cast(tensor.torchTensor());
  }
  return result;
}

/// Runs the graph against @p state (the engine's default state when null) with the GIL released;
/// inputs are converted first because that needs the GIL.
TensorMap runGraph(Engine& engine, const Graph& graph, const py::dict& inputs,
                   ExecutionState* state, std::int64_t position_offset) {
  auto tensor_inputs = tensorMapFromPython(inputs);
  py::gil_scoped_release release;
  return engine.run(graph, std::move(tensor_inputs),
                    {.state = state, .position_offset = position_offset});
}

/// Parses a device string such as "cpu" or "cuda".
DeviceType parseDevice(const std::string& device) { return deviceFromString(device); }

}  // namespace
}  // namespace dli

PYBIND11_MODULE(_dli_native, m) {
  m.doc() = "Native bindings for the DLI C++ graph engine";

  py::class_<dli::Graph>(m, "Graph")
      .def(py::init<>())
      .def_static("from_json", &dli::Graph::fromJson, py::arg("json"))
      .def_static("from_json_file", &dli::Graph::fromJsonFile, py::arg("path"))
      .def("to_json", &dli::Graph::toJson)
      .def_readwrite("format", &dli::Graph::format)
      .def_readwrite("model_type", &dli::Graph::model_type)
      .def_readwrite("weights", &dli::Graph::weights)
      .def_readwrite("inputs", &dli::Graph::inputs)
      .def_readwrite("outputs", &dli::Graph::outputs)
      .def_readwrite("state_inputs", &dli::Graph::state_inputs)
      .def_readwrite("state_outputs", &dli::Graph::state_outputs)
      .def_readwrite("state_initializers", &dli::Graph::state_initializers);

  py::class_<dli::ExecutionState>(m, "ExecutionState")
      .def(py::init<>())
      .def("reset", &dli::ExecutionState::reset)
      // Engine::run publishes replacement tensors instead of writing state in
      // place, so a shallow copy is an isolated snapshot that shares storage.
      .def(
          "copy", [](const dli::ExecutionState& state) { return dli::ExecutionState(state); },
          "Return an isolated snapshot of this state without copying tensor data.")
      .def("__copy__", [](const dli::ExecutionState& state) { return dli::ExecutionState(state); })
      .def_property_readonly(
          "cache_size", [](const dli::ExecutionState& state) { return state.kvCache().size(); })
      .def_property_readonly("tensor_count", &dli::ExecutionState::tensorCount);

  py::class_<dli::Engine>(m, "Engine")
      .def(py::init<>())
      .def(
          "load_library",
          [](dli::Engine& engine, const std::string& path) -> dli::Engine& {
            engine.registry().loadLibrary(path);
            return engine;
          },
          py::arg("path"), py::return_value_policy::reference_internal)
      .def(
          "run",
          [](dli::Engine& engine, const dli::Graph& graph, const py::dict& inputs,
             dli::ExecutionState* state, std::int64_t position_offset) {
            return dli::tensorMapToPython(
                dli::runGraph(engine, graph, inputs, state, position_offset));
          },
          py::arg("graph"), py::arg("inputs"), py::arg("state") = nullptr,
          py::arg("position_offset") = 0)
      .def("reset", &dli::Engine::reset)
      .def_property_readonly("cache_size",
                             [](const dli::Engine& engine) { return engine.kvCache().size(); });

  m.def(
      "load_weights",
      [](const std::string& path, const std::string& device) {
        return dli::tensorMapToPython(dli::loadWeights(path, dli::parseDevice(device)));
      },
      py::arg("path"), py::arg("device") = "cpu");
}
