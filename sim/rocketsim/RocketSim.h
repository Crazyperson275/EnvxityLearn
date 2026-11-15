#pragma once
#include "Arena.h"
#include "GameEventTracker.h"

RS_NS_START

enum class RocketSimStage : byte {
	UNINITIALIZED,
	INITIALIZING,
	INITIALIZED
};

void Init(std::filesystem::path collisionMeshesFolder, bool silent = false);

// Broadphase memory/perf mode for new arenas: 0 = Balanced (default), 1 = Light, 2 = Heavy
void SetMemWeightMode(uint8_t mode);

// Shares per-step solver/contact scratch per worker thread instead of growing it per arena
void SetStepBuffersEnabled(bool enabled);

RocketSimStage GetStage();

RS_NS_END
