#pragma once
#include "CoreMinimal.h"

class FNonAbandonableTask {};

template<typename TTask>
class FAutoDeleteAsyncTask
{
public:
	template<typename... TArgs>
	FAutoDeleteAsyncTask(TArgs&&...) {}
	void StartBackgroundTask() {}
};

using TStatId = int;
#define RETURN_QUICK_DECLARE_CYCLE_STAT(...) return TStatId()
#define STATGROUP_ThreadPoolAsyncTasks 0
