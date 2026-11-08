#pragma once
#include "CoreMinimal.h"

class IModuleInterface
{
public:
	virtual ~IModuleInterface() = default;
	virtual void StartupModule() {}
	virtual void ShutdownModule() {}
};

class FModuleManager
{
public:
	template<typename T>
	static T& LoadModuleChecked(const char*)
	{
		static T Instance;
		return Instance;
	}
	static FModuleManager& Get()
	{
		static FModuleManager Instance;
		return Instance;
	}
	bool IsModuleLoaded(const char*) const { return true; }
};
