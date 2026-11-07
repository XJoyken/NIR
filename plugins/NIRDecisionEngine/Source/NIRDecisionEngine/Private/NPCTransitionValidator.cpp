// Copyright (c) 2026 NIR Project. All Rights Reserved.

#include "NPCTransitionValidator.h"

FNPCPlan UNPCTransitionValidator::ValidateAndMaskPlan(
	const FNPCPlan& RawPlan,
	const FNPCGameState& GameState,
	float ConfidenceThreshold
)
{
	// 1. Confidence Guard: fallback if NLU confidence is below safe threshold
	if (RawPlan.NLUConfidence < ConfidenceThreshold)
	{
		return BuildSafeFallbackPlan(GameState);
	}

	FNPCPlan ValidatedPlan = RawPlan;
	ValidatedPlan.bIsFallback = false;

	// Ensure exactly 4 steps exist
	while (ValidatedPlan.Steps.Num() < 4)
	{
		FNPCDecisionStep PadStep;
		PadStep.Action = ENPCActionType::IDLE;
		PadStep.Confidence = 1.0f;
		PadStep.EstimatedDurationSec = 1.5f;
		ValidatedPlan.Steps.Add(PadStep);
	}

	if (ValidatedPlan.Steps.Num() > 4)
	{
		ValidatedPlan.Steps.SetNum(4);
	}

	// 2. Action Masking and Validation for each step
	for (int32 StepIdx = 0; StepIdx < 4; ++StepIdx)
	{
		FNPCDecisionStep& Step = ValidatedPlan.Steps[StepIdx];
		ENPCActionType Action = Step.Action;

		// Mask 1: Unarmed NPC cannot perform weapon actions
		if (!GameState.bIsNPCArmed)
		{
			if (Action == ENPCActionType::READY_WEAPON ||
				Action == ENPCActionType::SHEATHE_WEAPON ||
				Action == ENPCActionType::ATTACK_PRIMARY)
			{
				Action = RemapUnarmedAction(Action, GameState, StepIdx);
			}
		}

		// Mask 2: Safe Zone prohibits lethal attacks
		if (GameState.bInSafeZone)
		{
			if (Action == ENPCActionType::ATTACK_PRIMARY)
			{
				Action = (GameState.NPCCourage >= 0.5f) ? ENPCActionType::WARN_THREATEN : ENPCActionType::CALL_BACKUP;
			}
		}

		// Mask 3: Coward NPCs under direct threat should not attack head-on
		if (GameState.NPCCourage < 0.3f && GameState.bIsPlayerArmed && Action == ENPCActionType::ATTACK_PRIMARY)
		{
			Action = ENPCActionType::FLEE;
		}

		Step.Action = Action;

		// Assign realistic duration estimation per action type
		switch (Step.Action)
		{
		case ENPCActionType::IDLE:             Step.EstimatedDurationSec = 1.5f; break;
		case ENPCActionType::LOOK_AT_PLAYER:    Step.EstimatedDurationSec = 1.0f; break;
		case ENPCActionType::TALK_GESTURE:      Step.EstimatedDurationSec = 2.0f; break;
		case ENPCActionType::AGREE_NOD:         Step.EstimatedDurationSec = 1.2f; break;
		case ENPCActionType::REFUSE_DISMISS:    Step.EstimatedDurationSec = 1.5f; break;
		case ENPCActionType::WALK_AWAY_IGNORE:  Step.EstimatedDurationSec = 3.0f; break;
		case ENPCActionType::SURRENDER_COWER:   Step.EstimatedDurationSec = 2.5f; break;
		case ENPCActionType::STEP_BACK:         Step.EstimatedDurationSec = 1.5f; break;
		case ENPCActionType::APPROACH:          Step.EstimatedDurationSec = 2.0f; break;
		case ENPCActionType::WARN_THREATEN:     Step.EstimatedDurationSec = 2.0f; break;
		case ENPCActionType::READY_WEAPON:      Step.EstimatedDurationSec = 1.2f; break;
		case ENPCActionType::SHEATHE_WEAPON:    Step.EstimatedDurationSec = 1.2f; break;
		case ENPCActionType::ATTACK_PRIMARY:    Step.EstimatedDurationSec = 1.0f; break;
		case ENPCActionType::TAKE_COVER:        Step.EstimatedDurationSec = 2.5f; break;
		case ENPCActionType::FLEE:              Step.EstimatedDurationSec = 3.5f; break;
		case ENPCActionType::CALL_BACKUP:       Step.EstimatedDurationSec = 2.0f; break;
		default:                                Step.EstimatedDurationSec = 1.5f; break;
		}
	}

	return ValidatedPlan;
}

FNPCPlan UNPCTransitionValidator::BuildSafeFallbackPlan(const FNPCGameState& GameState)
{
	FNPCPlan FallbackPlan;
	FallbackPlan.bIsFallback = true;
	FallbackPlan.NLUConfidence = 0.0f;
	FallbackPlan.DetectedIntent = ENPCIntent::Other;
	FallbackPlan.DetectedSentiment = ENPCSentiment::Neutral;

	// Case A: Armed threat condition
	if (GameState.bIsPlayerArmed || GameState.ReputationWithPlayer < -0.3f)
	{
		if (GameState.bIsNPCArmed && GameState.NPCCourage >= 0.5f)
		{
			// Armed & brave -> Ready weapon, warn, step back, look
			const ENPCActionType GuardSeq[4] = {
				ENPCActionType::READY_WEAPON,
				ENPCActionType::WARN_THREATEN,
				ENPCActionType::STEP_BACK,
				ENPCActionType::LOOK_AT_PLAYER
			};
			for (int32 i = 0; i < 4; ++i)
			{
				FNPCDecisionStep Step;
				Step.Action = GuardSeq[i];
				Step.Confidence = 0.85f;
				Step.EstimatedDurationSec = 1.5f;
				FallbackPlan.Steps.Add(Step);
			}
		}
		else
		{
			// Unarmed or coward -> Surrender, step back, call backup, flee
			const ENPCActionType PanicSeq[4] = {
				ENPCActionType::SURRENDER_COWER,
				ENPCActionType::STEP_BACK,
				ENPCActionType::CALL_BACKUP,
				ENPCActionType::FLEE
			};
			for (int32 i = 0; i < 4; ++i)
			{
				FNPCDecisionStep Step;
				Step.Action = PanicSeq[i];
				Step.Confidence = 0.90f;
				Step.EstimatedDurationSec = 2.0f;
				FallbackPlan.Steps.Add(Step);
			}
		}
	}
	else
	{
		// Case B: Peaceful default fallback
		const ENPCActionType PeacefulSeq[4] = {
			ENPCActionType::LOOK_AT_PLAYER,
			ENPCActionType::TALK_GESTURE,
			ENPCActionType::AGREE_NOD,
			ENPCActionType::IDLE
		};
		for (int32 i = 0; i < 4; ++i)
		{
			FNPCDecisionStep Step;
			Step.Action = PeacefulSeq[i];
			Step.Confidence = 0.80f;
			Step.EstimatedDurationSec = 1.5f;
			FallbackPlan.Steps.Add(Step);
		}
	}

	return FallbackPlan;
}

ENPCActionType UNPCTransitionValidator::RemapUnarmedAction(
	ENPCActionType ForbiddenAction,
	const FNPCGameState& GameState,
	int32 StepIndex
)
{
	if (ForbiddenAction == ENPCActionType::READY_WEAPON)
	{
		// Cannot ready weapon -> raise hands/warn or take step back
		if (GameState.bIsPlayerArmed || GameState.NPCCourage < 0.4f)
		{
			return ENPCActionType::STEP_BACK;
		}
		return ENPCActionType::WARN_THREATEN;
	}

	if (ForbiddenAction == ENPCActionType::SHEATHE_WEAPON)
	{
		return ENPCActionType::IDLE;
	}

	if (ForbiddenAction == ENPCActionType::ATTACK_PRIMARY)
	{
		// Cannot attack armed player with bare hands if coward
		if (GameState.NPCCourage < 0.4f)
		{
			return (StepIndex >= 2) ? ENPCActionType::FLEE : ENPCActionType::SURRENDER_COWER;
		}
		// In safe zone or lower aggression -> call backup
		if (GameState.bInSafeZone || GameState.NPCAggression < 0.6f)
		{
			return ENPCActionType::CALL_BACKUP;
		}
		// High courage unarmed -> tactical warning or take cover
		return ENPCActionType::WARN_THREATEN;
	}

	return ENPCActionType::IDLE;
}

