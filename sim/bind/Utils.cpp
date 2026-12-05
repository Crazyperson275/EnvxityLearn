// Module functions that aren't the env set: gatherRows, RocketSim setup, GameMode and gae
#include "Common.h"
#include "../GAE.h"
#include "../Gather.h"
#include <string>

// Python side of Gather (see Gather.h). Every index is checked, a bad one would write
// out of bounds. out is 2D: same dtype as the steps copies, fp16 from fp32 converts
static void GatherRows(
	nb::list steps,
	nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> order,
	nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> bounds,
	nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> playerIdx,
	nb::ndarray<nb::ndim<2>, nb::c_contig, nb::device::cpu> out,
	int numThreads) {

	size_t numSteps = nb::len(steps), numRows = out.shape(0), width = out.shape(1);
	if (bounds.shape(0) != numSteps + 1 || order.shape(0) != numRows || playerIdx.shape(0) != numRows)
		RG_ERR_CLOSE("gatherRows(): bounds needs numSteps + 1 entries, order and playerIdx one per output row");
	if (!numSteps || !numRows)
		return;

	// The arrays keep the step buffers alive while the GIL is released
	using StepArray = nb::ndarray<nb::ro, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
	std::vector<StepArray> arrays;
	std::vector<const void*> ptrs;
	arrays.reserve(numSteps);
	for (nb::handle step : steps) {
		StepArray a = nb::cast<StepArray>(step, false);
		if (!arrays.empty() && (a.shape(0) != arrays[0].shape(0) || a.dtype() != arrays[0].dtype()))
			RG_ERR_CLOSE("gatherRows(): every step needs the same shape and dtype");
		if (a.shape(1) != width)
			RG_ERR_CLOSE("gatherRows(): step width " << a.shape(1) << " doesn't match the output's " << width);
		ptrs.push_back(a.data());
		arrays.push_back(std::move(a));
	}

	const int64_t* pOrder = order.data();
	const int64_t* pBounds = bounds.data();
	const int64_t* pPlayers = playerIdx.data();
	for (size_t t = 0; t < numSteps; t++)
		if (pBounds[t] < 0 || pBounds[t] > pBounds[t + 1] || pBounds[t + 1] > (int64_t)numRows)
			RG_ERR_CLOSE("gatherRows(): bad bounds at step " << t);
	for (size_t i = 0; i < numRows; i++) {
		if (pOrder[i] < 0 || pOrder[i] >= (int64_t)numRows)
			RG_ERR_CLOSE("gatherRows(): order out of range");
		if (pPlayers[i] < 0 || pPlayers[i] >= (int64_t)arrays[0].shape(0))
			RG_ERR_CLOSE("gatherRows(): playerIdx out of range");
	}

	nb::dlpack::dtype src = arrays[0].dtype(), dst = out.dtype();
	bool toHalf = src == nb::dtype<float>() && dst.code == (uint8_t)nb::dlpack::dtype_code::Float && dst.bits == 16;
	if (!toHalf && src != dst)
		RG_ERR_CLOSE("gatherRows(): the output dtype must match the steps, or be fp16 for fp32 steps");

	void* pOut = out.data();
	numThreads = numThreads < 1 ? 1 : numThreads;
	nb::gil_scoped_release release;
	if (toHalf) {
		RLGC::Gather::RowsToHalf((const float* const*)ptrs.data(), numSteps, pOrder, pBounds,
			pPlayers, width, (uint16_t*)pOut, numThreads);
	} else {
		RLGC::Gather::Rows(ptrs.data(), numSteps, pOrder, pBounds,
			pPlayers, width * (dst.bits / 8), pOut, numThreads);
	}
}

void BindUtils(nb::module_& m) {
	m.def("gatherRows", &GatherRows, "steps"_a, "order"_a, "bounds"_a, "playerIdx"_a, "out"_a, "numThreads"_a = 4);

	m.def("init", [](std::string meshesPath, bool silent) { RocketSim::Init(meshesPath, silent); }, "meshesPath"_a = "collision_meshes", "silent"_a = false);
	// Broadphase memory/perf mode for arenas created after this call: "balanced" (default), "light", "heavy"
	m.def("setMemWeightMode", [](const std::string& mode) {
		static const char* MODES[] = { "balanced", "light", "heavy" };
		for (uint8_t i = 0; i < 3; i++)
			if (mode == MODES[i]) {
				RocketSim::SetMemWeightMode(i);
				return;
			}
		RG_ERR_CLOSE("setMemWeightMode(): unknown mode '" << mode << "' (balanced, light, heavy)");
	}, "mode"_a);
	// Shares per-step solver/contact scratch per worker thread instead of growing it per arena
	m.def("setStepBuffersEnabled", [](bool enabled) { RocketSim::SetStepBuffersEnabled(enabled); }, "enabled"_a);

	// Seeds RocketSim's global RNG (kickoff spawns, RandomMutator), for reproducible tests
	m.def("seedRng", [](int seed) { RocketSim::Math::GetRandEngine().seed(seed); }, "seed"_a);

	nb::enum_<GameMode>(m, "GameMode")
		.value("soccar", GameMode::SOCCAR)
		.value("hoops", GameMode::HOOPS)
		.value("heatseeker", GameMode::HEATSEEKER)
		.value("snowday", GameMode::SNOWDAY);
}

void BindGae(nb::module_& m) {
	m.def("gae", [](
		nb::ndarray<float, nb::ndim<1>, nb::c_contig, nb::device::cpu> rews,
		nb::ndarray<int8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> terminals,
		nb::ndarray<float, nb::ndim<1>, nb::c_contig, nb::device::cpu> values,
		nb::ndarray<float, nb::ndim<1>, nb::c_contig, nb::device::cpu> truncValues,
		float gamma, float lambda, float returnStd, float clipRange) {

		size_t n = rews.shape(0);
		if (terminals.shape(0) != n || values.shape(0) != n || truncValues.shape(0) != n)
			RG_ERR_CLOSE("gae(): all inputs need the same length");

		std::vector<float> advantages(n), returns(n);
		float clipPortion = GAE::Compute(
			n, rews.data(), terminals.data(), values.data(), truncValues.data(),
			advantages.data(), returns.data(),
			gamma, lambda, returnStd, clipRange
		);
		return nb::make_tuple(ToArray(std::move(advantages), { n }), ToArray(std::move(returns), { n }), clipPortion);
	}, "rews"_a, "terminals"_a, "values"_a, "truncValues"_a, "gamma"_a, "lam"_a, "returnStd"_a, "clipRange"_a);
}
