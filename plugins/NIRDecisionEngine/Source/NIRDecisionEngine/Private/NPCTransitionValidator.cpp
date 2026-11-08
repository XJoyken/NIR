// Copyright (c) 2026 NIR Project. All Rights Reserved.

#include "NPCTransitionValidator.h"

float UNPCTransitionValidator::GetActionDuration(ENPCActionType Action)
{
	switch (Action)
	{
	case ENPCActionType::IDLE:             return 1.5f;
	case ENPCActionType::LOOK_AT_PLAYER:    return 1.0f;
	case ENPCActionType::TALK_GESTURE:      return 2.0f;
	case ENPCActionType::AGREE_NOD:         return 1.2f;
	case ENPCActionType::REFUSE_DISMISS:    return 1.5f;
	case ENPCActionType::WALK_AWAY_IGNORE:  return 3.0f;
	case ENPCActionType::SURRENDER_COWER:   return 2.5f;
	case ENPCActionType::STEP_BACK:         return 1.5f;
	case ENPCActionType::APPROACH:          return 2.0f;
	case ENPCActionType::WARN_THREATEN:     return 2.0f;
	case ENPCActionType::READY_WEAPON:      return 1.2f;
	case ENPCActionType::SHEATHE_WEAPON:    return 1.2f;
	case ENPCActionType::ATTACK_PRIMARY:    return 1.0f;
	case ENPCActionType::TAKE_COVER:        return 2.5f;
	case ENPCActionType::FLEE:              return 3.5f;
	case ENPCActionType::CALL_BACKUP:       return 2.0f;
	default:                                return 1.5f;
	}
}

FNPCPlan UNPCTransitionValidator::ValidateAndMaskPlan(
	const FNPCPlan& RawPlan,
	const FNPCGameState& GameState,
	float ConfidenceThreshold
)
{
	// 0. If plan is already flagged as DROP, preserve drop state without forcing 4-step generation
	if (RawPlan.bIsDrop)
	{
		return RawPlan;
	}

	// 1. Confidence Guard: fallback if NLU confidence is below safe threshold
	if (RawPlan.NLUConfidence < ConfidenceThreshold)
	{
		return BuildSafeFallback(GameState);
	}

	FNPCPlan ValidatedPlan = RawPlan;
	ValidatedPlan.bIsFallback = false;
	ValidatedPlan.bIsDrop = false;

	// Ensure exactly 4 steps exist
	while (ValidatedPlan.Steps.Num() < 4)
	{
		FNPCDecisionStep PadStep;
		PadStep.Action = ENPCActionType::IDLE;
		PadStep.Confidence = 1.0f;
		PadStep.EstimatedDurationSec = GetActionDuration(ENPCActionType::IDLE);
		PadStep.bWasMasked = false;
		ValidatedPlan.Steps.Add(PadStep);
	}

	if (ValidatedPlan.Steps.Num() > 4)
	{
		ValidatedPlan.Steps.SetNum(4);
	}

	// Threat context: player threat, aggressive sentiment, or armed confrontation
	const bool bIsThreat = (RawPlan.DetectedIntent == ENPCIntent::Threat) ||
		(RawPlan.DetectedSentiment == ENPCSentiment::Aggressive) ||
		GameState.bIsPlayerArmed;

	// 2. Action Masking and Validation for each step
	for (int32 StepIdx = 0; StepIdx < 4; ++StepIdx)
	{
		FNPCDecisionStep& Step = ValidatedPlan.Steps[StepIdx];
		const ENPCActionType OrigAction = Step.Action;
		ENPCActionType FinalAction = OrigAction;

		// Mask 1: Unarmed NPC cannot perform weapon actions
		if (!GameState.bIsNPCArmed)
		{
			if (FinalAction == ENPCActionType::READY_WEAPON ||
				FinalAction == ENPCActionType::SHEATHE_WEAPON ||
				FinalAction == ENPCActionType::ATTACK_PRIMARY)
			{
				FinalAction = RemapUnarmedAction(FinalAction, GameState, StepIdx, bIsThreat);
			}
		}

		// Mask 2: Safe Zone prohibits lethal attacks
		if (GameState.bInSafeZone && FinalAction == ENPCActionType::ATTACK_PRIMARY)
		{
			FinalAction = (GameState.NPCCourage >= 0.5f) ? ENPCActionType::WARN_THREATEN : ENPCActionType::CALL_BACKUP;
		}

		// Mask 3: Coward NPCs under direct threat should not attack head-on
		if (GameState.NPCCourage < 0.3f && GameState.bIsPlayerArmed && FinalAction == ENPCActionType::ATTACK_PRIMARY)
		{
			FinalAction = ENPCActionType::FLEE;
		}

		Step.Action = FinalAction;
		Step.bWasMasked = (FinalAction != OrigAction);
		Step.EstimatedDurationSec = GetActionDuration(FinalAction);
	}

	return ValidatedPlan;
}

FNPCPlan UNPCTransitionValidator::BuildSafeFallback(const FNPCGameState& GameState)
{
	FNPCPlan FallbackPlan;
	FallbackPlan.bIsFallback = true;
	FallbackPlan.bIsDrop = false;
	FallbackPlan.NLUConfidence = 0.85f;
	FallbackPlan.ConfidenceMargin = 0.0f;
	FallbackPlan.DetectedIntent = ENPCIntent::Other;
	FallbackPlan.DetectedSentiment = ENPCSentiment::Neutral;

	TArray<ENPCActionType> Sequence;
	Sequence.SetNum(4);

	// Case A: Armed threat condition or deep hostility
	if (GameState.bIsPlayerArmed || GameState.ReputationWithPlayer < -0.3f)
	{
		if (GameState.bIsNPCArmed && GameState.NPCCourage >= 0.5f)
		{
			// Armed & brave -> Ready weapon, warn, step back, look
			Sequence[0] = ENPCActionType::READY_WEAPON;
			Sequence[1] = ENPCActionType::WARN_THREATEN;
			Sequence[2] = ENPCActionType::STEP_BACK;
			Sequence[3] = ENPCActionType::LOOK_AT_PLAYER;
		}
		else
		{
			// Unarmed or coward -> Surrender, step back, call backup, flee
			Sequence[0] = ENPCActionType::SURRENDER_COWER;
			Sequence[1] = ENPCActionType::STEP_BACK;
			Sequence[2] = ENPCActionType::CALL_BACKUP;
			Sequence[3] = ENPCActionType::FLEE;
		}
	}
	else
	{
		// Case B: Peaceful default fallback
		Sequence[0] = ENPCActionType::LOOK_AT_PLAYER;
		Sequence[1] = ENPCActionType::TALK_GESTURE;
		Sequence[2] = ENPCActionType::AGREE_NOD;
		Sequence[3] = ENPCActionType::IDLE;
	}

	for (int32 i = 0; i < 4; ++i)
	{
		FNPCDecisionStep Step;
		Step.Action = Sequence[i];
		Step.Confidence = 0.85f;
		Step.EstimatedDurationSec = GetActionDuration(Sequence[i]);
		Step.bWasMasked = false;
		Step.ActionProbabilities.Init(0.01f, 16);
		Step.ActionProbabilities[static_cast<uint8>(Sequence[i])] = 0.85f;
		FallbackPlan.Steps.Add(Step);
	}

	return FallbackPlan;
}

FNPCPlan UNPCTransitionValidator::BuildSafeFallbackPlan(const FNPCGameState& GameState)
{
	return BuildSafeFallback(GameState);
}

ENPCActionType UNPCTransitionValidator::RemapUnarmedAction(
	ENPCActionType ForbiddenAction,
	const FNPCGameState& GameState,
	int32 StepIndex,
	bool bIsThreat
)
{
	// READY_WEAPON: strictly forbidden for unarmed NPCs on all steps
	if (ForbiddenAction == ENPCActionType::READY_WEAPON)
	{
		if (GameState.bIsPlayerArmed || GameState.NPCCourage < 0.4f)
		{
			return ENPCActionType::STEP_BACK;
		}
		return ENPCActionType::WARN_THREATEN;
	}

	// SHEATHE_WEAPON: strictly forbidden for unarmed NPCs on all steps
	if (ForbiddenAction == ENPCActionType::SHEATHE_WEAPON)
	{
		return ENPCActionType::IDLE;
	}

	// ATTACK_PRIMARY: Bare-fist strike allowed strictly at Step 3 under specific conditions (plan/generator-update.md)
	if (ForbiddenAction == ENPCActionType::ATTACK_PRIMARY)
	{
		// Support both meters (0..20) and Unreal Engine centimeters (e.g. 50..2000 cm)
		const float DistMeters = (GameState.DistanceToPlayer > 20.0f)
			? (GameState.DistanceToPlayer / 100.0f)
			: GameState.DistanceToPlayer;

		const bool bCanMelee = bIsThreat
			&& !GameState.bInSafeZone
			&& (GameState.NPCCourage >= 0.70f)
			&& (GameState.NPCAggression >= 0.75f)
			&& (DistMeters <= 3.0f);

		if (bCanMelee && StepIndex == 3)
		{
			return ENPCActionType::ATTACK_PRIMARY;
		}
		else if (GameState.NPCCourage < 0.4f)
		{
			return (StepIndex >= 2) ? ENPCActionType::FLEE : ENPCActionType::SURRENDER_COWER;
		}
		else if (GameState.bInSafeZone || GameState.NPCAggression < 0.6f)
		{
			return ENPCActionType::CALL_BACKUP;
		}
		else
		{
			return ENPCActionType::WARN_THREATEN;
		}
	}

	return ENPCActionType::IDLE;
}
