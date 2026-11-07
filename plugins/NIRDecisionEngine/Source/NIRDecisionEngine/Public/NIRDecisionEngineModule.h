// Copyright (c) 2026 NIR Project. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include "Modules/ModuleManager.h"

NIRDECISIONENGINE_API DECLARE_LOG_CATEGORY_EXTERN(LogNIRDecisionEngine, Log, All);

/**
 * NIR Decision Engine Unreal Engine Module Interface.
 */
class INIRDecisionEngineModule : public IModuleInterface
{
public:
	/**
	 * Singleton-like access to this module's interface.
	 */
	static inline INIRDecisionEngineModule& Get()
	{
		return FModuleManager::LoadModuleChecked<INIRDecisionEngineModule>("NIRDecisionEngine");
	}

	/**
	 * Checks if module is loaded.
	 */
	static inline bool IsAvailable()
	{
		return FModuleManager::Get().IsModuleLoaded("NIRDecisionEngine");
	}
};

