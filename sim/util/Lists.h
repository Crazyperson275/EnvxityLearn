#pragma once
#include "Framework.h"
#include <algorithm>
#include <cstring>
#include <vector>

namespace RLGC {
	typedef std::vector<float> FList;
	typedef std::vector<int> IList;
}

// Vector append operator
template <typename T>
inline std::vector<T>& operator +=(std::vector<T>& vecA, const std::vector<T>& vecB) {
	vecA.insert(vecA.end(), vecB.begin(), vecB.end());
	return vecA;
}

inline RLGC::FList& operator +=(RLGC::FList& list, float val) {
	list.push_back(val);
	return list;
}

inline RLGC::FList& operator +=(RLGC::FList& list, const Vec& val) {
	list.push_back(val.x);
	list.push_back(val.y);
	list.push_back(val.z);
	return list;
}

///////////////

namespace RLGC {
	template <typename T>
	struct DimList2 {
		size_t size[2];
		std::vector<T> data;

		DimList2() {
			memset(size, 0, sizeof(size));
		}

		DimList2(size_t size0, size_t size1) {
			size[0] = size0;
			size[1] = size1;
			data.resize(size0 * size1);
		}

		void Set(size_t idx0, const std::vector<T>& newRow) {
			RG_ASSERT(size[1] == newRow.size());
			std::copy(newRow.begin(), newRow.end(), data.begin() + idx0 * size[1]);
		}
	};
}