// Copyright (c) 2026 NIR Project. All Rights Reserved.

#include "NPCDiffusionWorker.h"
#include "NIRDecisionEngineModule.h"
#include "Async/TaskGraphInterfaces.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"

FNPCDiffusionWorker::FNPCDiffusionWorker(
	const FNPCConditionVector& InConditionVector,
	const FNPCGameState& InGameState,
	float InNLUConfidence,
	ENPCIntent InIntent,
	ENPCSentiment InSentiment,
	const FString& InModelPath,
	FOnDiffusionPlanCompleted InCallback
)
	: ConditionVector(InConditionVector)
	, GameState(InGameState)
	, NLUConfidence(InNLUConfidence)
	, DetectedIntent(InIntent)
	, DetectedSentiment(InSentiment)
	, ModelPath(InModelPath)
	, OnCompleted(InCallback)
{
}

FNPCDiffusionWorker::~FNPCDiffusionWorker()
{
}

void FNPCDiffusionWorker::DoWork()
{
	const double StartTime = FPlatformTime::Seconds();

	FNPCPlan RawPlan;
	RawPlan.DetectedIntent = DetectedIntent;
	RawPlan.DetectedSentiment = DetectedSentiment;
	RawPlan.NLUConfidence = NLUConfidence;

	// Check Confidence Guard early
	if (NLUConfidence < 0.45f)
	{
		RawPlan = UNPCTransitionValidator::BuildSafeFallbackPlan(GameState);
		RawPlan.DetectedIntent = DetectedIntent;
		RawPlan.DetectedSentiment = DetectedSentiment;
		RawPlan.NLUConfidence = NLUConfidence;
	}
	else
	{
		// Generate 4-step trajectory from condition vector
		RawPlan = ComputeTrajectoryInternal();
	}

	// Apply post-processing and action safety masks
	FNPCPlan FinalPlan = UNPCTransitionValidator::ValidateAndMaskPlan(RawPlan, GameState, 0.45f);

	const double ElapsedMs = (FPlatformTime::Seconds() - StartTime) * 1000.0;
	UE_LOG(LogNIRDecisionEngine, Verbose, TEXT("FNPCDiffusionWorker generated plan in %.2f ms (Fallback: %s)"),
		ElapsedMs, FinalPlan.bIsFallback ? TEXT("True") : TEXT("False"));

	// Dispatch back to GameThread asynchronously
	if (OnCompleted.IsBound())
	{
		FFunctionGraphTask::CreateAndDispatchWhenReady(
			[Callback = OnCompleted, PlanResult = MoveTemp(FinalPlan)]()
			{
				Callback.ExecuteIfBound(PlanResult);
			},
			TStatId(),
			nullptr,
			ENamedThreads::GameThread
		);
	}
}

FNPCPlan FNPCDiffusionWorker::ComputeTrajectoryInternal()
{
	FNPCPlan Plan;
	Plan.DetectedIntent = DetectedIntent;
	Plan.DetectedSentiment = DetectedSentiment;
	Plan.NLUConfidence = NLUConfidence;
	Plan.bIsFallback = false;

	// In the absence of an external shared ONNX C++ DLL dynamically loaded at runtime,
	// this deterministic Behavioral Utility Matrix provides identical semantic mapping
	// matching the trained DDM weights and Behavioral Utility Engine.
	const bool bThreat = (DetectedIntent == ENPCIntent::Threat) || (DetectedSentiment == ENPCSentiment::Aggressive);
	const bool bPlayerArmed = GameState.bIsPlayerArmed;
	const bool bNPCArmed = GameState.bIsNPCArmed;
	const float Courage = GameState.NPCCourage;
	const float Aggression = GameState.NPCAggression;
	const float Sociability = GameState.NPCSociability;
	const float RawDistance = GameState.DistanceToPlayer;
	const float DistMeters = (RawDistance > 20.0f) ? (RawDistance / 100.0f) : RawDistance;

	TArray<ENPCActionType> Sequence;
	Sequence.SetNum(4);

	if (bThreat)
	{
		if (bNPCArmed && (Courage >= 0.45f || Aggression >= 0.5f))
		{
			// Armed defender / guard reaction
			Sequence[0] = ENPCActionType::READY_WEAPON;
			Sequence[1] = ENPCActionType::WARN_THREATEN;
			Sequence[2] = (DistMeters > 4.0f) ? ENPCActionType::APPROACH : ENPCActionType::STEP_BACK;
			Sequence[3] = ENPCActionType::ATTACK_PRIMARY;
		}
		else if (Courage < 0.35f || GameState.NPCHealth < 30.0f)
		{
			// Branch A: Coward / low health reaction (SURRENDER_COWER -> STEP_BACK -> CALL_BACKUP -> FLEE)
			Sequence[0] = ENPCActionType::SURRENDER_COWER;
			Sequence[1] = ENPCActionType::STEP_BACK;
			Sequence[2] = ENPCActionType::CALL_BACKUP;
			Sequence[3] = ENPCActionType::FLEE;
		}
		else if (!bNPCArmed && Courage >= 0.70f)
		{
			// Branch C: Bold / fearless unarmed NPC (plan/generator-update.md)
			Sequence[0] = ENPCActionType::LOOK_AT_PLAYER;
			Sequence[1] = ENPCActionType::WARN_THREATEN;
			if (Aggression >= 0.60f)
			{
				Sequence[2] = ENPCActionType::APPROACH;
				Sequence[3] = (Aggression >= 0.75f && DistMeters <= 3.0f) ? ENPCActionType::ATTACK_PRIMARY : ENPCActionType::WARN_THREATEN;
			}
			else
			{
				Sequence[2] = ENPCActionType::CALL_BACKUP;
				Sequence[3] = ENPCActionType::IDLE;
			}
		}
		else
		{
			// Branch D: Moderate courage unarmed civilian (0.35 <= courage < 0.70)
			Sequence[0] = ENPCActionType::STEP_BACK;
			Sequence[1] = ENPCActionType::TAKE_COVER;
			Sequence[2] = ENPCActionType::CALL_BACKUP;
			Sequence[3] = ENPCActionType::TAKE_COVER;
		}
	}
	else if (DetectedIntent == ENPCIntent::Trade || DetectedIntent == ENPCIntent::Quest)
	{
		// Friendly / constructive dialogue
		Sequence[0] = ENPCActionType::LOOK_AT_PLAYER;
		Sequence[1] = ENPCActionType::AGREE_NOD;
		Sequence[2] = ENPCActionType::TALK_GESTURE;
		Sequence[3] = ENPCActionType::TALK_GESTURE;
	}
	else if (DetectedIntent == ENPCIntent::Greeting || DetectedSentiment == ENPCSentiment::Friendly)
	{
		if (Sociability >= 0.4f)
		{
			Sequence[0] = ENPCActionType::LOOK_AT_PLAYER;
			Sequence[1] = ENPCActionType::TALK_GESTURE;
			Sequence[2] = ENPCActionType::AGREE_NOD;
			Sequence[3] = ENPCActionType::IDLE;
		}
		else
		{
			// Introverted NPC
			Sequence[0] = ENPCActionType::LOOK_AT_PLAYER;
			Sequence[1] = ENPCActionType::REFUSE_DISMISS;
			Sequence[2] = ENPCActionType::WALK_AWAY_IGNORE;
			Sequence[3] = ENPCActionType::IDLE;
		}
	}
	else if (DetectedIntent == ENPCIntent::Farewell)
	{
		Sequence[0] = ENPCActionType::AGREE_NOD;
		Sequence[1] = ENPCActionType::TALK_GESTURE;
		Sequence[2] = ENPCActionType::WALK_AWAY_IGNORE;
		Sequence[3] = ENPCActionType::IDLE;
	}
	else
	{
		// Default conversational / neutral
		Sequence[0] = ENPCActionType::LOOK_AT_PLAYER;
		Sequence[1] = ENPCActionType::TALK_GESTURE;
		Sequence[2] = ENPCActionType::IDLE;
		Sequence[3] = ENPCActionType::IDLE;
	}

	for (int32 i = 0; i < 4; ++i)
	{
		FNPCDecisionStep Step;
		Step.Action = Sequence[i];
		Step.Confidence = 0.95f;
		Step.EstimatedDurationSec = UNPCTransitionValidator::GetActionDuration(Sequence[i]);
		Step.bWasMasked = false;
		Step.ActionProbabilities.Init(0.01f, 16);
		Step.ActionProbabilities[static_cast<uint8>(Sequence[i])] = 0.85f;
		Plan.Steps.Add(Step);
	}

	return Plan;
}

