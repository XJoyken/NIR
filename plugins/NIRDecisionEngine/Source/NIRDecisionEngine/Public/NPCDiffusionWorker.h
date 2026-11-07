// Copyright (c) 2026 NIR Project. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include "Async/AsyncWork.h"
#include "NPCDecisionTypes.h"
#include "NPCTransitionValidator.h"

DECLARE_DELEGATE_OneParam(FOnDiffusionPlanCompleted, const FNPCPlan&);

/**
 * Asynchronous background worker executing unrolled 6-step Decision Diffuser inference on CPU thread pool.
 * Guaranteed zero frame drops on the Unreal Engine GameThread.
 */
class NIRDECISIONENGINE_API FNPCDiffusionWorker : public FNonAbandonableTask
{
public:
	FNPCDiffusionWorker(
		const FNPCConditionVector& InConditionVector,
		const FNPCGameState& InGameState,
		float InNLUConfidence,
		ENPCIntent InIntent,
		ENPCSentiment InSentiment,
		const FString& InModelPath,
		FOnDiffusionPlanCompleted InCallback
	);

	~FNPCDiffusionWorker();

	/** Mandatory Unreal Engine TaskGraph Stat definition */
	FORCEINLINE TStatId GetStatId() const
	{
		RETURN_QUICK_DECLARE_CYCLE_STAT(FNPCDiffusionWorker, STATGROUP_ThreadPoolAsyncTasks);
	}

	/** Executed on a background thread pool worker */
	void DoWork();

private:
	FNPCConditionVector ConditionVector;
	FNPCGameState GameState;
	float NLUConfidence;
	ENPCIntent DetectedIntent;
	ENPCSentiment DetectedSentiment;
	FString ModelPath;
	FOnDiffusionPlanCompleted OnCompleted;

	/** Fallback internal neural evaluator when external ONNX dll is not dynamically linked */
	FNPCPlan ComputeTrajectoryInternal();
};

