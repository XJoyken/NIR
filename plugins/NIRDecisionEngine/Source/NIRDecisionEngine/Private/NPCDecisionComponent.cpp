// Copyright (c) 2026 NIR Project. All Rights Reserved.

#include "NPCDecisionComponent.h"
#include "NPCDiffusionWorker.h"
#include "NIRDecisionEngineModule.h"

UNPCDecisionComponent::UNPCDecisionComponent()
{
	PrimaryComponentTick.bCanEverTick = true;
	CurrentStepIndex = 0;
	bIsThinking = false;
	ConfidenceThreshold = 0.45f;
}

void UNPCDecisionComponent::BeginPlay()
{
	Super::BeginPlay();
	CurrentStepIndex = 0;
	bIsThinking = false;
}

void UNPCDecisionComponent::TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction)
{
	Super::TickComponent(DeltaTime, TickType, ThisTickFunction);
}

void UNPCDecisionComponent::RequestDecisionFromSpeech(
	const FString& UtteranceText,
	ENPCIntent Intent,
	ENPCSentiment Sentiment,
	float NLUConfidence
)
{
	UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCDecisionComponent: Speech received: '%s' (Intent: %d, Sent: %d, Conf: %.2f)"),
		*UtteranceText, static_cast<int32>(Intent), static_cast<int32>(Sentiment), NLUConfidence);

	// Construct condition vector c in R^21: [Intent(8), Sentiment(3), GameState(10)]
	const FNPCConditionVector Condition = FNPCConditionVector::Build(Intent, Sentiment, GameState);

	RequestDecisionFromCondition(Condition, Intent, Sentiment, NLUConfidence);
}

void UNPCDecisionComponent::RequestDecisionFromCondition(
	const FNPCConditionVector& Condition,
	ENPCIntent Intent,
	ENPCSentiment Sentiment,
	float NLUConfidence
)
{
	bIsThinking = true;

	FOnDiffusionPlanCompleted Callback;
	Callback.BindUObject(this, &UNPCDecisionComponent::HandleWorkerCompleted);

	// Launch async background task pool job
	(new FAutoDeleteAsyncTask<FNPCDiffusionWorker>(
		Condition,
		GameState,
		NLUConfidence,
		Intent,
		Sentiment,
		DDMModelPath,
		Callback
	))->StartBackgroundTask();
}

void UNPCDecisionComponent::HandleWorkerCompleted(const FNPCPlan& GeneratedPlan)
{
	bIsThinking = false;
	CurrentPlan = GeneratedPlan;
	CurrentStepIndex = 0;

	UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCDecisionComponent: Plan generated with %d steps. Fallback: %s"),
		CurrentPlan.Steps.Num(), CurrentPlan.bIsFallback ? TEXT("True") : TEXT("False"));

	OnPlanGenerated.Broadcast(CurrentPlan);

	if (CurrentPlan.Steps.Num() > 0)
	{
		OnActionExecuted.Broadcast(CurrentPlan.Steps[0].Action);
	}
}

bool UNPCDecisionComponent::GetCurrentAction(ENPCActionType& OutAction, float& OutEstimatedDuration) const
{
	if (CurrentPlan.Steps.IsValidIndex(CurrentStepIndex))
	{
		OutAction = CurrentPlan.Steps[CurrentStepIndex].Action;
		OutEstimatedDuration = CurrentPlan.Steps[CurrentStepIndex].EstimatedDurationSec;
		return true;
	}

	OutAction = ENPCActionType::IDLE;
	OutEstimatedDuration = 1.0f;
	return false;
}

bool UNPCDecisionComponent::AdvanceToNextStep()
{
	CurrentStepIndex++;

	if (CurrentPlan.Steps.IsValidIndex(CurrentStepIndex))
	{
		OnActionExecuted.Broadcast(CurrentPlan.Steps[CurrentStepIndex].Action);
		return true;
	}

	UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCDecisionComponent: All steps in plan completed."));
	return false;
}

void UNPCDecisionComponent::AbortCurrentPlan()
{
	CurrentPlan.Steps.Empty();
	CurrentStepIndex = 0;
	bIsThinking = false;
	UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCDecisionComponent: Current plan aborted."));
}

