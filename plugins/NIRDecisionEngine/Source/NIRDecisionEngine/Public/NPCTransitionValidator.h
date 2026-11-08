// Copyright (c) 2026 NIR Project. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include "NPCDecisionTypes.h"
#include "NPCTransitionValidator.generated.h"

/**
 * Post-processing validator, Confidence Guard, and Action Masking layer
 * to ensure 100% physically and logically valid NPC behaviors.
 */
UCLASS(BlueprintType)
class NIRDECISIONENGINE_API UNPCTransitionValidator : public UObject
{
	GENERATED_BODY()

public:
	/**
	 * Validates, post-processes, and applies safety action masks to a raw generated trajectory plan.
	 *
	 * @param RawPlan The initial 4-step plan from the Decision Diffuser model
	 * @param GameState Current situational context of the NPC and player
	 * @param ConfidenceThreshold Minimum NLU confidence required (default: 0.45f)
	 * @return Validated and masked 4-step plan guaranteed to be executable
	 */
	UFUNCTION(BlueprintCallable, Category = "NIR|Validation")
	static FNPCPlan ValidateAndMaskPlan(
		const FNPCPlan& RawPlan,
		const FNPCGameState& GameState,
		float ConfidenceThreshold = 0.45f
	);

	/**
	 * Generates a safe fallback plan when dialogue confidence is low or corrupted (matches Python TransitionValidator.build_safe_fallback).
	 */
	UFUNCTION(BlueprintCallable, Category = "NIR|Validation")
	static FNPCPlan BuildSafeFallback(const FNPCGameState& GameState);

	/**
	 * Generates a safe fallback plan when dialogue confidence is low or corrupted (alias for BuildSafeFallback).
	 */
	UFUNCTION(BlueprintCallable, Category = "NIR|Validation")
	static FNPCPlan BuildSafeFallbackPlan(const FNPCGameState& GameState);

	/**
	 * Returns canonical estimated execution duration in seconds for an action type.
	 */
	UFUNCTION(BlueprintPure, Category = "NIR|Validation")
	static float GetActionDuration(ENPCActionType Action);

private:
	static ENPCActionType RemapUnarmedAction(
		ENPCActionType ForbiddenAction,
		const FNPCGameState& GameState,
		int32 StepIndex,
		bool bIsThreat
	);
};

