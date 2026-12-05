#pragma once
// Shared by the binding files. Every one of them includes this, so they all see the
// same nanobind type casters
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/pair.h>

#include <cstdint>
#include <initializer_list>
#include <utility>
#include <vector>

#include "../EnvSet.h"

namespace nb = nanobind;
using namespace nb::literals;
using namespace RLGC;

// Holds on to the python env objects so the rewards etc. live as long as the env set
struct PyEnvSet : EnvSet {
	std::vector<nb::object> envs;
	nb::object altObsBuilderRef;
	using EnvSet::EnvSet;
};

template <typename T>
using Array = nb::ndarray<nb::numpy, T>;

template <typename T>
Array<T> View(std::vector<T>& vec, std::initializer_list<size_t> shape) {
	return Array<T>(vec.data(), shape.size(), shape.begin(), nb::handle());
}

// Moves the vector into a numpy array that owns it
template <typename T>
Array<T> ToArray(std::vector<T>&& vec, std::initializer_list<size_t> shape) {
	auto* owned = new std::vector<T>(std::move(vec));
	nb::capsule owner(owned, [](void* p) noexcept { delete (std::vector<T>*)p; });
	return Array<T>(owned->data(), shape.size(), shape.begin(), owner);
}

// StateExport.cpp: EnvSet methods that copy state out for Python
nb::dict GetStats(PyEnvSet& e);
Array<float> GetBallPos(PyEnvSet& e);
nb::dict GetRenderState(PyEnvSet& e, int gameIdx);
Array<float> GetLastRewards(PyEnvSet& e);
nb::dict GetRewardViz(PyEnvSet& e, int gameIdx);
nb::dict GetBallPred(PyEnvSet& e, int gameIdx);

// Each registers its part of the module, see NB_MODULE in Bind.cpp for the order
void BindUtils(nb::module_& m);      // Utils.cpp
void BindEnvSet(nb::module_& m);     // EnvSetBind.cpp
void BindGae(nb::module_& m);        // Utils.cpp
void BindComponents(nb::module_& m); // Components.cpp
