#pragma once
#include "CoreMinimal.h"

enum class ENamedThreads { GameThread };

class FFunctionGraphTask
{
public:
	template<typename TLambda>
	static void CreateAndDispatchWhenReady(TLambda&& Func, TStatId, void*, ENamedThreads)
	{
		Func();
	}
};
