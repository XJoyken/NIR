#pragma once
#include "CoreMinimal.h"
#include <utility>

class FNonAbandonableTask {};

template<typename TTask>
class FAutoDeleteAsyncTask
{
public:
	TTask Task;
	template<typename... TArgs>
	FAutoDeleteAsyncTask(TArgs&&... Args) : Task(std::forward<TArgs>(Args)...) {}
	void StartBackgroundTask()
	{
		Task.DoWork();
		delete this;
	}
};


using TStatId = int;
#define RETURN_QUICK_DECLARE_CYCLE_STAT(...) return TStatId()
#define STATGROUP_ThreadPoolAsyncTasks 0
