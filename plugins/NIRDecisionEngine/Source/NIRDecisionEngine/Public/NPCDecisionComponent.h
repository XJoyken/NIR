// Copyright (c) 2026 NIR Project. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "NPCDecisionTypes.h"
#include "NPCDecisionComponent.generated.h"

class UNPCArchetypeData;

DECLARE_DYNAMIC_MULTICAST_DELEGATE_OneParam(FOnNPCPlanGenerated, const FNPCPlan&, GeneratedPlan);
DECLARE_DYNAMIC_MULTICAST_DELEGATE_OneParam(FOnNPCActionExecuted, ENPCActionType, Action);
DECLARE_DYNAMIC_MULTICAST_DELEGATE_ThreeParams(FOnNPCSpeechDropped, const FString&, Utterance, const FString&, Reason, const FString&, IncomprehensionReply);
DECLARE_DYNAMIC_MULTICAST_DELEGATE_TwoParams(FOnNPCEmotionalStateChanged, ENPCEmotionalState, NewState, ENPCEmotionalState, OldState);
DECLARE_DYNAMIC_MULTICAST_DELEGATE_OneParam(FOnNPCPanicIgnoredSpeech, const FString&, IgnoredUtterance);
DECLARE_DYNAMIC_MULTICAST_DELEGATE_OneParam(FOnNPCWeaponDrawRequested, bool, bDrawWeapon);
DECLARE_DYNAMIC_MULTICAST_DELEGATE_OneParam(FOnNPCPlayerWeaponDrawnNear, bool, bInSafeZone);
DECLARE_DYNAMIC_MULTICAST_DELEGATE_TwoParams(FOnNPCBackupAlarmRaised, FVector, AlarmLocation, AActor*, ThreatActor);
DECLARE_DYNAMIC_MULTICAST_DELEGATE_TwoParams(FOnNPCAskPlayerCloser, const FString&, Utterance, float, DistanceMeters);

/**
 * Unreal Engine 5 Actor Component enabling autonomous NPC intent processing,
 * Decision Diffuser generative trajectory execution, character class archetypes,
 * world state sync (SafeZone + Weapon), and emotional inertia (85% gate + 20m panic lock).
 */
UCLASS(ClassGroup = (AI), meta = (BlueprintSpawnableComponent))
class NIRDECISIONENGINE_API UNPCDecisionComponent : public UActorComponent
{
	GENERATED_BODY()

public:
	UNPCDecisionComponent();

	virtual void BeginPlay() override;
	virtual void TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction) override;

	// ---- Delegates ----

	/** Fires when a new 4-step trajectory plan has been generated and validated */
	UPROPERTY(BlueprintAssignable, Category = "NIR|Decision")
	FOnNPCPlanGenerated OnPlanGenerated;

	/** Fires when an action step starts executing */
	UPROPERTY(BlueprintAssignable, Category = "NIR|Decision")
	FOnNPCActionExecuted OnActionExecuted;

	/** Fires when player speech is dropped due to pre-gate filtering or NLU confidence failure */
	UPROPERTY(BlueprintAssignable, Category = "NIR|Decision")
	FOnNPCSpeechDropped OnSpeechDropped;

	/** Fires when NPC transitions between emotional states (Calm / Alert / Hostile / Panicked / Surrendered) */
	UPROPERTY(BlueprintAssignable, Category = "NIR|Emotion")
	FOnNPCEmotionalStateChanged OnEmotionalStateChanged;

	/** Fires when a panicked/fleeing NPC ignores a peaceful command like "Stop!" (triggers Flee_Refuse_Stop bark) */
	UPROPERTY(BlueprintAssignable, Category = "NIR|Emotion")
	FOnNPCPanicIgnoredSpeech OnPanicIgnoredSpeech;

	/** Fires when DDM executes READY_WEAPON (true) or SHEATHE_WEAPON (false) */
	UPROPERTY(BlueprintAssignable, Category = "NIR|Weapon")
	FOnNPCWeaponDrawRequested OnWeaponDrawRequested;

	/** Fires when the Player draws a weapon within WeaponReactionRadiusMeters (6m) of this NPC */
	UPROPERTY(BlueprintAssignable, Category = "NIR|Weapon")
	FOnNPCPlayerWeaponDrawnNear OnPlayerWeaponDrawnNear;

	/** Fires when this NPC executes CALL_BACKUP so nearby Guards can respond */
	UPROPERTY(BlueprintAssignable, Category = "NIR|World")
	FOnNPCBackupAlarmRaised OnBackupAlarmRaised;

	/** Fires when player addresses NPC peacefully from farther than ConversationMaxDistanceMeters (3.0m) */
	UPROPERTY(BlueprintAssignable, Category = "NIR|Dialogue")
	FOnNPCAskPlayerCloser OnAskPlayerCloser;

	// ---- Character Class & Archetype (Phase 3.0) ----

	/** Explicit character class determining default stats, weapons, and dialogue catalog */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Class")
	ENPCCharacterClass CharacterClass = ENPCCharacterClass::Civilian;

	/** Optional Data Asset defining full class archetype profile (applied automatically on BeginPlay) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Class")
	UNPCArchetypeData* ArchetypeData = nullptr;

	/** If true and ArchetypeData is null, applies built-in medieval class stats on BeginPlay */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Class")
	bool bApplyClassPresetOnBeginPlay = false;

	/** If true, this NPC responds to nearby CALL_BACKUP alarms (true for Guard class) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Class")
	bool bRespondsToBackupAlarm = false;

	// ---- World & Weapon State (Phase 5) ----

	/** Current live character and world state of this NPC */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Decision")
	FNPCGameState GameState;

	/** Whether this NPC owns a weapon at all (maps to GameState.bIsNPCArmed so READY_WEAPON is allowed) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Weapon")
	bool bHasWeapon = false;

	/** Whether this NPC's weapon is currently drawn in hand (false = holstered on belt/back) */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Weapon")
	bool bWeaponDrawn = false;

	/** If true, NPC automatically reacts when the Player draws a weapon within WeaponReactionRadiusMeters */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Weapon")
	bool bReactToPlayerWeaponDraw = true;

	/** Distance (meters) within which an NPC notices and reacts to the Player drawing a weapon */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Weapon", meta = (ClampMin = "1.0", ClampMax = "20.0"))
	float WeaponReactionRadiusMeters = 6.0f;

	/** Cooldown (seconds) between automatic weapon-draw reactions */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Weapon", meta = (ClampMin = "1.0", ClampMax = "30.0"))
	float WeaponReactionCooldownSec = 5.0f;

	/** Reference counter for overlapping SafeZone volumes */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|World")
	int32 SafeZoneOverlapCount = 0;

	// ---- Brain & Plan State (Phase 2A) ----

	/** If true, RequestDecisionFromUtterance queries UNIRBrainSubsystem (FastAPI NLU v5 + DDM) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Brain")
	bool bUseBrainSubsystem = true;

	/** Active 4-step tactical plan */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Decision")
	FNPCPlan CurrentPlan;

	/** Current step index (0..3) within the 4-step plan */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Decision")
	int32 CurrentStepIndex = 0;

	/** Minimum confidence threshold below which safe fallback is triggered */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Decision", meta = (ClampMin = "0.0", ClampMax = "1.0"))
	float ConfidenceThreshold = 0.45f;

	/** Tier 2 DROP minimum Top-1 NLU intent probability (0.75 = 75% balanced for live voice) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Decision|DROP", meta = (ClampMin = "0.5", ClampMax = "0.95"))
	float DropConfidenceThreshold = 0.75f;

	/** Tier 2 DROP minimum Top1 - Top2 probability margin (0.45 = 45% balanced for live voice) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Decision|DROP", meta = (ClampMin = "0.1", ClampMax = "0.9"))
	float DropMarginThreshold = 0.45f;

	/** Relative or absolute path to the INT8 ONNX unrolled DDM model */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Decision")
	FString DDMModelPath = TEXT("code/model-versions/ddm/nir_diffuser_unrolled_int8.onnx");

	/** True while an asynchronous background task or HTTP call is generating a decision */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Decision")
	bool bIsThinking = false;

	/** NPC display name shown in speech bubbles and logs */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Decision")
	FString NPCName = TEXT("Горожанин");

	/** Default dialogue language for replies ("ru" or "en") */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Decision")
	FString PreferredLanguage = TEXT("ru");

	/** Action executed when speech is dropped (e.g. dismissive gesture, refusal) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Decision")
	ENPCActionType IncomprehensionAction = ENPCActionType::REFUSE_DISMISS;

	// ---- Emotional Inertia, 85% Gate & 20m Panic Lock (Phase 7) ----

	/** Current emotional state of this NPC */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Emotion")
	ENPCEmotionalState EmotionalState = ENPCEmotionalState::Calm;

	/** Normalized fear level (0.0 calm .. 1.0 full panic) */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Emotion")
	float FearLevel = 0.0f;

	/** Normalized hostility level (0.0 calm .. 1.0 combat aggro) */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Emotion")
	float HostilityLevel = 0.0f;

	/** Enable emotional inertia (85% threat gate + 20m panic lock against "Stop!" commands) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Emotion")
	bool bEnableEmotionalInertia = true;

	/** High-confidence threshold (approved: 0.85 = 85%) required to trigger panic/combat lock */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Emotion", meta = (ClampMin = "0.5", ClampMax = "0.99"))
	float HighConfidenceThreshold = 0.85f;

	/** Minimum NLU top1-top2 margin required for high-confidence emotional state transitions */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Emotion", meta = (ClampMin = "0.1", ClampMax = "0.95"))
	float HighConfidenceMargin = 0.55f;

	/** Panic lock distance in meters (approved: 20m). While player is closer, peaceful phrases cannot stop FLEE. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Emotion", meta = (ClampMin = "5.0", ClampMax = "50.0"))
	float PanicLockDistanceMeters = 20.0f;

	/** Seconds the NPC must stay beyond PanicLockDistanceMeters before fear starts decaying */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Emotion", meta = (ClampMin = "0.0", ClampMax = "30.0"))
	float MinPostEscapeCalmSec = 5.0f;

	// ---- Close-Range Dialogue Distance Gate (Phase 4.5) ----

	/** If true, non-threat speech farther than ConversationMaxDistanceMeters asks the player to come closer */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Dialogue")
	bool bRequireCloseDistanceForDialogue = true;

	/** Maximum distance (meters) for full peaceful dialogue; beyond this NPC turns and says "Come closer" */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Dialogue", meta = (ClampMin = "1.0", ClampMax = "15.0"))
	float ConversationMaxDistanceMeters = 3.0f;

	// ---- Main Decision API ----

	/**
	 * Primary entry point (Phase 2A): sends raw utterance to UNIRBrainSubsystem (FastAPI NLU v5 + DDM ONNX),
	 * evaluates emotional inertia & 85% / 20m panic lock, and executes the resulting trajectory.
	 */
	UFUNCTION(BlueprintCallable, Category = "NIR|Decision")
	void RequestDecisionFromUtterance(const FString& UtteranceText);

	/**
	 * Initiates asynchronous plan generation using pre-classified NLU intent & sentiment.
	 * Evaluates Tier 1 Pre-Gate, Phase 7 Emotional Inertia Gate, and Sentiment-Aware DROP logic.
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

	// ---- Character Class, World & Emotion API ----

	/** Applies an explicit UNPCArchetypeData asset to this component */
	UFUNCTION(BlueprintCallable, Category = "NIR|Class")
	void ApplyArchetype(UNPCArchetypeData* InArchetype);

	/** Applies built-in medieval default stats for the given character class */
	UFUNCTION(BlueprintCallable, Category = "NIR|Class")
	void ApplyDefaultClassPreset(ENPCCharacterClass InClass);

	/** Call when entering a BP_SafeZoneVolume (overlap-safe counter) */
	UFUNCTION(BlueprintCallable, Category = "NIR|World")
	void EnterSafeZone();

	/** Call when leaving a BP_SafeZoneVolume (overlap-safe counter) */
	UFUNCTION(BlueprintCallable, Category = "NIR|World")
	void ExitSafeZone();

	/** Sets whether this NPC carries a weapon (updates GameState.bIsNPCArmed) */
	UFUNCTION(BlueprintCallable, Category = "NIR|Weapon")
	void SetHasWeapon(bool bNewHasWeapon);

	/** Updates whether this NPC's weapon is currently drawn in hand */
	UFUNCTION(BlueprintCallable, Category = "NIR|Weapon")
	void SetWeaponDrawn(bool bNewWeaponDrawn);

	/** Syncs live world parameters from BP_NPC (call on a 0.2s timer) */
	UFUNCTION(BlueprintCallable, Category = "NIR|World")
	void SyncWorldState(float DistanceMeters, bool bPlayerArmed, float PlayerHP = 100.0f, float NPCHP = 100.0f);

	/** Returns true when NPC is panicked AND player is still within PanicLockDistanceMeters (20m) */
	UFUNCTION(BlueprintPure, Category = "NIR|Emotion")
	bool IsPanicLocked() const;

	/** Immediately resets emotional state to Calm (for debugging / respawn) */
	UFUNCTION(BlueprintCallable, Category = "NIR|Emotion")
	void ForceCalmDown();

	/** Advances emotional decay logic (called automatically in TickComponent, exposed for deterministic testing) */
	UFUNCTION(BlueprintCallable, Category = "NIR|Emotion")
	void UpdateEmotionalDecay(float DeltaTime);

	/** Notifies this NPC (typically a Guard) that another NPC called for backup */
	UFUNCTION(BlueprintCallable, Category = "NIR|World")
	void NotifyBackupAlarm(FVector AlarmLocation, AActor* ThreatActor);

	// ---- Pure Validation & Class Helpers ----

	/**
	 * Tier 1 Pre-Gate: Fast character-level detection of noise, empty text, or keyboard mash (plan/spell-check.md).
	 */
	UFUNCTION(BlueprintPure, Category = "NIR|Decision")
	static bool ValidateSpeechPreGate(const FString& UtteranceText, FString& OutDropReason);

	/**
	 * Generates in-character spoken incomprehension reply by explicit ENPCCharacterClass (Phase 3.0).
	 */
	UFUNCTION(BlueprintPure, Category = "NIR|Class")
	static FString GetIncomprehensionReplyByClass(ENPCCharacterClass InClass, const FString& InLanguage = TEXT("ru"));

	/**
	 * Generates in-character spoken incomprehension reply according to NPC name (backward-compatible wrapper).
	 */
	UFUNCTION(BlueprintPure, Category = "NIR|Decision")
	static FString GetIncomprehensionReply(const FString& InNPCName, const FString& InLanguage = TEXT("ru"));

	/**
	 * Detects presence of direct physical violence keywords/phrases in Russian and English.
	 */
	UFUNCTION(BlueprintPure, Category = "NIR|Decision")
	static bool HasDirectViolenceWords(const FString& UtteranceText);

	// ---- Step Execution API ----

	UFUNCTION(BlueprintCallable, Category = "NIR|Decision")
	bool GetCurrentAction(ENPCActionType& OutAction, float& OutEstimatedDuration) const;

	UFUNCTION(BlueprintCallable, Category = "NIR|Decision")
	bool AdvanceToNextStep();

	UFUNCTION(BlueprintCallable, Category = "NIR|Decision")
	void AbortCurrentPlan();

	UFUNCTION(BlueprintCallable, Category = "NIR|Decision")
	void HandleSpeechDropped(const FString& UtteranceText, const FString& Reason);

private:
	/** Callback invoked on GameThread when FNPCDiffusionWorker finishes */
	void HandleWorkerCompleted(const FNPCPlan& GeneratedPlan);

	/** Callback invoked when UNIRBrainSubsystem finishes NLU + DDM prediction */
	void HandleBrainPlanReceived(bool bSuccess, const FNPCPlan& ReceivedPlan);

	/** Evaluates Phase 7 panic lock before accepting new speech */
	bool ShouldBlockSpeechDueToEmotionLock(
		const FString& UtteranceText,
		ENPCIntent Intent,
		ENPCSentiment Sentiment,
		float NLUConfidence,
		float ConfidenceMargin
	);

	/** Evaluates Phase 4.5 close-range dialogue distance gate (non-threats beyond 3m ask player to come closer) */
	bool ShouldAskPlayerCloser(
		const FString& UtteranceText,
		ENPCIntent Intent,
		ENPCSentiment Sentiment
	) const;

	/** Handles peaceful speech from too far: turns NPC toward player and emits OnAskPlayerCloser */
	void HandleTooFarForDialogue(const FString& UtteranceText);

	/** Updates FearLevel, HostilityLevel, Reputation, and EmotionalState when a plan is accepted */
	void UpdateEmotionalStateFromPlan(const FNPCPlan& AcceptedPlan);

	/** Transitions EmotionalState and broadcasts OnEmotionalStateChanged */
	void SetEmotionalState(ENPCEmotionalState NewState);

	/** Triggers side-effect delegates for weapon draw/sheathe and backup alarm on step execution */
	void BroadcastActionSideEffects(ENPCActionType Action);

	/** Evaluates automatic per-class reaction when the Player draws a weapon nearby */
	void EvaluatePlayerWeaponReaction(float DistMeters, bool bNowPlayerArmed);

	float SafeEscapeElapsedSec = 0.0f;
	float PanicBarkCooldownRemainingSec = 0.0f;
	float WeaponReactionCooldownRemainingSec = 0.0f;
	bool bPrevPlayerArmed = false;
#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
	float AutoDistanceSyncAccumSec = 0.0f;
#endif
	FString PendingUtteranceText;
};
