// Copyright (c) 2026 NIR Project. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "NPCDecisionTypes.h"
#include "NPCDecisionComponent.generated.h"

DECLARE_DYNAMIC_MULTICAST_DELEGATE_OneParam(FOnNPCPlanGenerated, const FNPCPlan&, GeneratedPlan);
DECLARE_DYNAMIC_MULTICAST_DELEGATE_OneParam(FOnNPCActionExecuted, ENPCActionType, Action);
DECLARE_DYNAMIC_MULTICAST_DELEGATE_ThreeParams(FOnNPCSpeechDropped, const FString&, Utterance, const FString&, Reason, const FString&, IncomprehensionReply);

/**
 * Unreal Engine 5 Actor Component enabling autonomous NPC intent processing
 * and Decision Diffuser generative trajectory execution.
 */
UCLASS(ClassGroup = (AI), meta = (BlueprintSpawnableComponent))
class NIRDECISIONENGINE_API UNPCDecisionComponent : public UActorComponent
{
	GENERATED_BODY()

public:
	UNPCDecisionComponent();

	virtual void BeginPlay() override;
	virtual void TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction) override;

	/** Fires when a new 4-step trajectory plan has been generated and validated */
	UPROPERTY(BlueprintAssignable, Category = "NIR|Decision")
	FOnNPCPlanGenerated OnPlanGenerated;

	/** Fires when an action step starts executing */
	UPROPERTY(BlueprintAssignable, Category = "NIR|Decision")
	FOnNPCActionExecuted OnActionExecuted;

	/** Fires when player speech is dropped due to pre-gate filtering or NLU confidence failure */
	UPROPERTY(BlueprintAssignable, Category = "NIR|Decision")
	FOnNPCSpeechDropped OnSpeechDropped;

	/** Current live character and world state of this NPC */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Decision")
	FNPCGameState GameState;

	/** Active 4-step tactical plan */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Decision")
	FNPCPlan CurrentPlan;

	/** Current step index (0..3) within the 4-step plan */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Decision")
	int32 CurrentStepIndex = 0;

	/** Minimum confidence threshold below which safe fallback is triggered */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Decision", meta = (ClampMin = "0.0", ClampMax = "1.0"))
	float ConfidenceThreshold = 0.45f;

	/** Relative or absolute path to the INT8 ONNX unrolled DDM model */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Decision")
	FString DDMModelPath = TEXT("code/model-versions/ddm/nir_diffuser_unrolled_int8.onnx");

	/** True while an asynchronous background task is generating a decision */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Decision")
	bool bIsThinking = false;

	/** NPC name or archetype identifier for contextual in-character replies (e.g. "Стражник", "Бандит", "Торговец", "Горожанин") */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Decision")
	FString NPCName = TEXT("Горожанин");

	/** Default dialogue language for replies ("ru" or "en") */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Decision")
	FString PreferredLanguage = TEXT("ru");

	/** Action executed when speech is dropped (e.g. dismissive gesture, refusal) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Decision")
	ENPCActionType IncomprehensionAction = ENPCActionType::REFUSE_DISMISS;

	/**
	 * Initiates asynchronous plan generation using pre-classified NLU intent & sentiment.
	 * Evaluates Tier 1 Pre-Gate and Sentiment-Aware DROP logic before launching DDM.
	 */
	UFUNCTION(BlueprintCallable, Category = "NIR|Decision")
	void RequestDecisionFromSpeech(
		const FString& UtteranceText,
		ENPCIntent Intent,
		ENPCSentiment Sentiment,
		float NLUConfidence,
		float ConfidenceMargin = 1.0f,
		bool bIsNLUAlreadyDrop = false
	);

	/**
	 * Initiates asynchronous plan generation using an explicit condition vector.
	 */
	UFUNCTION(BlueprintCallable, Category = "NIR|Decision")
	void RequestDecisionFromCondition(
		const FNPCConditionVector& Condition,
		ENPCIntent Intent,
		ENPCSentiment Sentiment,
		float NLUConfidence
	);

	/**
	 * Tier 1 Pre-Gate: Fast character-level detection of noise, empty text, or keyboard mash (plan/spell-check.md).
	 * Returns true if the speech should be DROPPED, and populates OutDropReason.
	 */
	UFUNCTION(BlueprintPure, Category = "NIR|Decision")
	static bool ValidateSpeechPreGate(const FString& UtteranceText, FString& OutDropReason);

	/**
	 * Generates in-character spoken incomprehension reply according to NPC archetype.
	 */
	UFUNCTION(BlueprintPure, Category = "NIR|Decision")
	static FString GetIncomprehensionReply(const FString& InNPCName, const FString& InLanguage = TEXT("ru"));

	/**
	 * Detects presence of direct physical violence keywords/phrases in Russian and English.
	 */
	UFUNCTION(BlueprintPure, Category = "NIR|Decision")
	static bool HasDirectViolenceWords(const FString& UtteranceText);

	/**
	 * Retrieves the current action step to execute.
	 * @return True if a valid action is available, false if the plan is completed or empty.
	 */
	UFUNCTION(BlueprintCallable, Category = "NIR|Decision")
	bool GetCurrentAction(ENPCActionType& OutAction, float& OutEstimatedDuration) const;

	/**
	 * Advances execution to the next tactical action step.
	 * @return True if another step is available, false if the plan is finished.
	 */
	UFUNCTION(BlueprintCallable, Category = "NIR|Decision")
	bool AdvanceToNextStep();

	/**
	 * Immediately aborts the current plan and returns to IDLE.
	 */
	UFUNCTION(BlueprintCallable, Category = "NIR|Decision")
	void AbortCurrentPlan();

	/**
	 * Handles a dropped speech event: cancels DDM, sets up DROP state, and fires delegates.
	 */
	UFUNCTION(BlueprintCallable, Category = "NIR|Decision")
	void HandleSpeechDropped(const FString& UtteranceText, const FString& Reason);

private:
	/** Callback invoked on GameThread when FNPCDiffusionWorker finishes */
	void HandleWorkerCompleted(const FNPCPlan& GeneratedPlan);
};
