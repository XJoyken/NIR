// Copyright (c) 2026 NIR Project. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "NPCDialogueTypes.h"
#include "NPCDialogueComponent.generated.h"

class UNPCDecisionComponent;

DECLARE_DYNAMIC_MULTICAST_DELEGATE_TwoParams(FOnNPCDialogueLineSpoken, const FNPCDialogueLine&, Line, ENPCSpeechEvent, Event);
DECLARE_DYNAMIC_MULTICAST_DELEGATE(FOnNPCDialogueLineFinished);

/**
 * Data-driven NPC dialogue component (Phase 3).
 * Decouples WHAT the NPC says from WHAT the NPC decides.
 * Supports explicit ENPCCharacterClass catalogs, UNPCArchetypeData, UNPCDialogueData,
 * anti-repeat history, per-event cooldowns, priority interrupts, and automatic binding to UNPCDecisionComponent.
 */
UCLASS(ClassGroup = (AI), meta = (BlueprintSpawnableComponent))
class NIRDECISIONENGINE_API UNPCDialogueComponent : public UActorComponent
{
	GENERATED_BODY()

public:
	UNPCDialogueComponent();

	virtual void BeginPlay() override;
	virtual void TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction) override;

	// ---- Configuration ----

	/** Explicit character class (automatically synced from ArchetypeData or DecisionComponent) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Dialogue")
	ENPCCharacterClass CharacterClass = ENPCCharacterClass::Civilian;

	/** Optional Data Asset with prepared lines for this NPC class (overrides built-in defaults) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Dialogue")
	UNPCDialogueData* DialogueData = nullptr;

	/** Sibling DecisionComponent (auto-discovered on BeginPlay if left null) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Dialogue")
	UNPCDecisionComponent* DecisionComponent = nullptr;

	/** Automatically speak in response to DecisionComponent plans, actions, drops, and panic */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Dialogue")
	bool bAutoSpeak = true;

	/** Use built-in medieval class dialogue lines when DialogueData is null or lacks an event */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Dialogue")
	bool bUseBuiltInClassLines = true;

	/** Language code ("ru" or "en") */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Dialogue")
	FString Language = TEXT("ru");

	/** Automatically switch NPC speech language & generic nameplate to match the player's spoken/typed language ("en" vs "ru") */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Dialogue")
	bool bAutoMatchPlayerLanguage = true;

	/** Display name shown in the speech bubble header */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Dialogue")
	FText DisplayName;

	/** Nameplate accent color for this class in WBP_NPCSpeechBubble */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Dialogue")
	FLinearColor NameplateColor = FLinearColor(0.95f, 0.85f, 0.35f, 1.0f);

	/** Editable NPC identity profile used for "Кто ты?" / "Как тебя зовут?" ({Name}, {Role}, {Job}, {Bio}) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Dialogue|Identity")
	FNPCIdentityProfile Identity;

	/** Minimum seconds between low/equal-priority spoken lines (anti-spam) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Dialogue", meta = (ClampMin = "0.0", ClampMax = "10.0"))
	float MinSecondsBetweenLines = 1.0f;

	/** Number of recent lines per event to avoid repeating back-to-back */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Dialogue", meta = (ClampMin = "0", ClampMax = "10"))
	int32 NoRepeatHistory = 3;

	/** Seconds after a closed NPC question (bExpectsShortAnswer = true) during which a short player reply triggers Question_Acknowledge ("Понятно." / "Ясно.") */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Dialogue", meta = (ClampMin = "0.0", ClampMax = "30.0"))
	float ShortAnswerWindowSeconds = 10.0f;

	// ---- Live State ----

	/** Currently displayed line */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Dialogue")
	FNPCDialogueLine CurrentLine;

	/** True while a speech bubble should be visible */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Dialogue")
	bool bIsSpeaking = false;

	/** True when the last spoken line had bExpectsShortAnswer = true and the short-answer window is still active */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Dialogue")
	bool bAwaitingShortAnswer = false;

	// ---- Delegates ----

	/** Bind WBP_NPCSpeechBubble::ShowLine to this event */
	UPROPERTY(BlueprintAssignable, Category = "NIR|Dialogue")
	FOnNPCDialogueLineSpoken OnLineSpoken;

	/** Bind WBP_NPCSpeechBubble::HideLine to this event */
	UPROPERTY(BlueprintAssignable, Category = "NIR|Dialogue")
	FOnNPCDialogueLineFinished OnLineFinished;

	// ---- Blueprint API ----

	/** Applies class archetype profile (CharacterClass, DisplayName, NameplateColor, DialogueData) */
	UFUNCTION(BlueprintCallable, Category = "NIR|Dialogue")
	void ApplyArchetype(UNPCArchetypeData* InArchetype);

	/** Synchronizes CharacterClass, DisplayName, and NameplateColor from a DecisionComponent */
	UFUNCTION(BlueprintCallable, Category = "NIR|Dialogue")
	void SyncFromDecisionComponent(UNPCDecisionComponent* InDecision);

	/** Picks and speaks a contextual line for the given event */
	UFUNCTION(BlueprintCallable, Category = "NIR|Dialogue")
	bool Say(ENPCSpeechEvent Event, ENPCSentiment ToneContext = ENPCSentiment::Neutral);

	/** Speaks an arbitrary custom text line (great for scripted moments & Blueprint tests) */
	UFUNCTION(BlueprintCallable, Category = "NIR|Dialogue")
	void SayCustom(const FText& Text, float DurationSeconds = 3.0f, FName MoodTag = FName(TEXT("Neutral")));

	/** Immediately hides the active speech bubble */
	UFUNCTION(BlueprintCallable, Category = "NIR|Dialogue")
	void StopSpeaking();

	/** Selects a line for the given event without speaking (for preview/testing) */
	UFUNCTION(BlueprintCallable, Category = "NIR|Dialogue")
	bool PickLine(ENPCSpeechEvent Event, FNPCDialogueLine& OutLine, ENPCSentiment ToneContext = ENPCSentiment::Neutral);

	/** Substitutes {Name}, {Role}, {Job}, and {Bio} placeholders using Identity (falling back to class defaults) */
	UFUNCTION(BlueprintPure, Category = "NIR|Dialogue")
	FString FormatIdentityTokens(const FString& TemplateText) const;

	/** Returns default medieval Russian identity profile for a character class */
	UFUNCTION(BlueprintPure, Category = "NIR|Dialogue")
	static FNPCIdentityProfile GetDefaultIdentityForClass(ENPCCharacterClass InClass);

	/** Returns default medieval identity profile for a character class in the specified language ("ru" or "en") */
	UFUNCTION(BlueprintPure, Category = "NIR|Dialogue")
	static FNPCIdentityProfile GetDefaultIdentityForClassLocalized(ENPCCharacterClass InClass, const FString& InLanguage);

	/** Automatically updates Language (and generic DisplayName) from a player utterance when bAutoMatchPlayerLanguage is true */
	UFUNCTION(BlueprintCallable, Category = "NIR|Dialogue")
	void UpdateLanguageFromUtterance(const FString& Utterance);

	/**
	 * Checks whether the NPC is currently awaiting a short answer to its last closed question (bExpectsShortAnswer).
	 * If the incoming utterance is a short non-aggressive reply (Other or valid Tier-2 DROP), speaks Question_Acknowledge ("Понятно." / "Ясно.") and returns true.
	 * Always consumes/clears the awaiting flag on any player utterance so explicit intents (Threat, Trade, etc.) work normally.
	 */
	UFUNCTION(BlueprintCallable, Category = "NIR|Dialogue")
	bool TryHandlePendingShortAnswer(
		const FString& Utterance,
		ENPCIntent Intent,
		ENPCSentiment Sentiment,
		bool bIsDrop = false
	);

	/** Returns default accent color for a character class */
	UFUNCTION(BlueprintPure, Category = "NIR|Dialogue")
	static FLinearColor GetDefaultClassColor(ENPCCharacterClass InClass);

	/** Returns automatic display duration for a text string: clamp(0.06 * len, 2.0, 7.0) */
	UFUNCTION(BlueprintPure, Category = "NIR|Dialogue")
	static float ComputeAutoDisplayDuration(const FString& TextStr);

	/** Returns priority level for an event (Flee/Threat/Backup = 10, Warning/Refuse = 7, Dialogue = 5, Idle = 1) */
	UFUNCTION(BlueprintPure, Category = "NIR|Dialogue")
	static int32 GetDefaultEventPriority(ENPCSpeechEvent Event);

	/** Maps a generated FNPCPlan to its primary ENPCSpeechEvent */
	UFUNCTION(BlueprintPure, Category = "NIR|Dialogue")
	static bool MapPlanToSpeechEvent(const FNPCPlan& Plan, bool bHasGreetedBefore, ENPCSpeechEvent& OutEvent);

	/** Maps an executed ENPCActionType to an optional action-specific ENPCSpeechEvent */
	UFUNCTION(BlueprintPure, Category = "NIR|Dialogue")
	static bool MapActionToSpeechEvent(ENPCActionType Action, bool bIsThreatContext, ENPCSpeechEvent& OutEvent);

	/** Advances internal speech timer and cooldown clock (called in TickComponent, exposed for deterministic testing) */
	void AdvanceClock(float DeltaTime);

private:
	// Bound callbacks (UFUNCTION required for UE AddDynamic)
	UFUNCTION()
	void HandlePlanGenerated(const FNPCPlan& Plan);

	UFUNCTION()
	void HandleActionExecuted(ENPCActionType Action);

	UFUNCTION()
	void HandleSpeechDropped(const FString& Utterance, const FString& Reason, const FString& IncomprehensionReply);

	UFUNCTION()
	void HandlePanicIgnoredSpeech(const FString& IgnoredUtterance);

	UFUNCTION()
	void HandleAskPlayerCloser(const FString& Utterance, float DistanceMeters);

	UFUNCTION()
	void HandlePlayerWeaponDrawnNear(bool bInSafeZone);

	bool GetBuiltInLinesForClass(ENPCCharacterClass InClass, ENPCSpeechEvent Event, TArray<FNPCDialogueLine>& OutLines) const;
	bool FindDataAssetSet(ENPCSpeechEvent Event, FNPCDialogueSet& OutSet) const;

	float ElapsedClockSec = 0.0f;
	float LastLineSpokenTimeSec = -100.0f;
	float RemainingDisplaySec = 0.0f;
	float AwaitingShortAnswerRemainingSec = 0.0f;
	int32 ActiveLinePriority = 0;
	bool bHasGreetedPlayer = false;
	bool bLastPlanWasThreat = false;
	bool bSpokeForCurrentPlan = false;

	// Simple flat arrays for 100% MockUE compatibility (no TMap needed)
	TArray<int32> EventCooldownKeys;
	TArray<float> EventLastSpokenTimes;
	TArray<int32> HistoryEventKeys;
	TArray<FString> HistoryLineTexts;
};
