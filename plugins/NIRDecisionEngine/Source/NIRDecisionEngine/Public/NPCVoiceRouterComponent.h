// Copyright (c) 2026 NIR Project. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "NPCDecisionTypes.h"
#include "NPCVoiceRouterComponent.generated.h"

class UNPCDecisionComponent;
class UNPCVoiceCaptureComponent;

DECLARE_DYNAMIC_MULTICAST_DELEGATE_TwoParams(FOnVoiceFocusNPCChanged, UNPCDecisionComponent*, NewFocusedNPC, float, DistanceMeters);
DECLARE_DYNAMIC_MULTICAST_DELEGATE_TwoParams(FOnVoiceRoutedToNPC, UNPCDecisionComponent*, TargetNPC, const FString&, RecognizedText);
DECLARE_DYNAMIC_MULTICAST_DELEGATE_OneParam(FOnVoiceNoTargetFound, const FString&, RecognizedText);

/**
 * Placed on the Player actor alongside the single UNPCVoiceCaptureComponent (Phase 4).
 * Routes recognized player speech to the right NPC using:
 *   1. Dynamic hearing radius based on microphone voice energy (SpeechRMS: 3.5m / 7.5m / 14m) + Wall Occlusion LineTrace.
 *   2. Hybrid 60-degree addressing cone (±30° player camera cone; back-facing NPCs hear within 4m or on shout).
 *   3. Multi-NPC disambiguation scoring (angle + distance + recent partner + class keyword bonus).
 */
UCLASS(ClassGroup = (AI), meta = (BlueprintSpawnableComponent))
class NIRDECISIONENGINE_API UNPCVoiceRouterComponent : public UActorComponent
{
	GENERATED_BODY()

public:
	UNPCVoiceRouterComponent();

	virtual void BeginPlay() override;
	virtual void TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction) override;

	// ---- Hearing Radius Settings (Approved: Dynamic by Voice RMS) ----

	/** Hearing radius in meters when whispering (RMS < WhisperRMSThreshold) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|VoiceRouter|Hearing", meta = (ClampMin = "1.0", ClampMax = "20.0"))
	float WhisperRadiusMeters = 4.0f;

	/** Hearing radius in meters for normal speech */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|VoiceRouter|Hearing", meta = (ClampMin = "2.0", ClampMax = "30.0"))
	float NormalRadiusMeters = 8.0f;

	/** Hearing radius in meters when shouting (RMS >= ShoutRMSThreshold) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|VoiceRouter|Hearing", meta = (ClampMin = "4.0", ClampMax = "40.0"))
	float ShoutRadiusMeters = 15.0f;

	/** RMS below this threshold counts as whisper (calibrated for Mac mic levels) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|VoiceRouter|Hearing", meta = (ClampMin = "0.005", ClampMax = "0.2"))
	float WhisperRMSThreshold = 0.016f;

	/** RMS at or above this threshold counts as shout */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|VoiceRouter|Hearing", meta = (ClampMin = "0.03", ClampMax = "0.5"))
	float ShoutRMSThreshold = 0.065f;

	/** Radius multiplier when a solid wall blocks line-of-sight (LineTrace hit) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|VoiceRouter|Hearing", meta = (ClampMin = "0.0", ClampMax = "1.0"))
	float WallOcclusionMultiplier = 0.35f;

	// ---- Hybrid 60° Addressing Cone Settings ----

	/** Half-angle of player's addressing cone in degrees (30° = 60° full cone) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|VoiceRouter|Cone", meta = (ClampMin = "10.0", ClampMax = "90.0"))
	float AddressingConeHalfAngleDeg = 30.0f;

	/** Close-range comfort radius (meters) where 3rd-person camera framing widens the horizontal cone to CloseProximityHalfAngleDeg */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|VoiceRouter|Cone", meta = (ClampMin = "0.0", ClampMax = "8.0"))
	float CloseProximityRadiusMeters = 3.5f;

	/** Horizontal half-angle (degrees) allowed within CloseProximityRadiusMeters (75° = wide front arc for close 3rd-person dialogue) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|VoiceRouter|Cone", meta = (ClampMin = "30.0", ClampMax = "120.0"))
	float CloseProximityHalfAngleDeg = 75.0f;

	/** Maximum vertical height difference (meters) allowed so players don't address NPCs on another floor */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|VoiceRouter|Cone", meta = (ClampMin = "1.0", ClampMax = "20.0"))
	float MaxVerticalDeltaMeters = 4.0f;

	/** Hybrid rule: if NPC faces away from player, they hear within this distance (meters) on normal speech, or anywhere in ShoutRadius on shout */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|VoiceRouter|Cone", meta = (ClampMin = "1.0", ClampMax = "20.0"))
	float BackFacingMaxDistanceMeters = 8.0f;

	/** Interval in seconds between focus-target UI refreshes */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|VoiceRouter", meta = (ClampMin = "0.05", ClampMax = "1.0"))
	float FocusUpdateIntervalSec = 0.15f;

	/** Sibling UNPCVoiceCaptureComponent on the Player (auto-discovered on BeginPlay) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|VoiceRouter")
	UNPCVoiceCaptureComponent* VoiceCaptureComponent = nullptr;

	// ---- Live State ----

	/** NPC currently in player's 60° cone and hearing range (for HUD "[V] Говорить: ...") */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|VoiceRouter")
	UNPCDecisionComponent* FocusedNPC = nullptr;

	/** Distance in meters to FocusedNPC */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|VoiceRouter")
	float FocusedNPCDistanceMeters = 0.0f;

	// ---- Delegates ----

	UPROPERTY(BlueprintAssignable, Category = "NIR|VoiceRouter")
	FOnVoiceFocusNPCChanged OnFocusedNPCChanged;

	UPROPERTY(BlueprintAssignable, Category = "NIR|VoiceRouter")
	FOnVoiceRoutedToNPC OnVoiceRoutedToNPC;

	UPROPERTY(BlueprintAssignable, Category = "NIR|VoiceRouter")
	FOnVoiceNoTargetFound OnVoiceNoTargetFound;

	// ---- API ----

	/** Manually routes recognized text + voice RMS to the best NPC in cone & range */
	UFUNCTION(BlueprintCallable, Category = "NIR|VoiceRouter")
	UNPCDecisionComponent* RouteSpeechToBestNPC(const FString& RecognizedText, float SpeechRMS = 0.08f);

	/** Refreshes FocusedNPC for UI indicator */
	UFUNCTION(BlueprintCallable, Category = "NIR|VoiceRouter")
	void RefreshFocusTarget();

	/** Computes effective hearing radius in meters from voice RMS and wall occlusion */
	UFUNCTION(BlueprintPure, Category = "NIR|VoiceRouter")
	static float ComputeEffectiveHearingRadiusMeters(
		float SpeechRMS,
		bool bBlockedByWall,
		float InWhisperRadius = 4.0f,
		float InNormalRadius = 8.0f,
		float InShoutRadius = 15.0f,
		float InWhisperRMS = 0.016f,
		float InShoutRMS = 0.065f,
		float InWallMultiplier = 0.35f
	);

	/**
	 * Pure hybrid 2D-horizontal addressing evaluator (backward-compatible wrapper).
	 */
	UFUNCTION(BlueprintPure, Category = "NIR|VoiceRouter")
	static bool EvaluateAddressingCandidate(
		FVector PlayerBodyLoc,
		FVector PlayerCamLoc,
		FVector PlayerCamFwd,
		FVector NPCLoc,
		FVector NPCFwd,
		float EffectiveHearingRadiusMeters,
		bool bIsShout,
		float ConeHalfAngleDeg,
		float BackFacingMaxMeters,
		bool bIsRecentPartner,
		bool bMatchesClassKeyword,
		float& OutScore,
		float& OutDistanceMeters
	);

	/**
	 * Full 3rd-person horizontal (2D XY) addressing evaluator considering BOTH camera yaw AND player character facing,
	 * plus close-range comfort arc (CloseProximityRadiusMeters / CloseProximityHalfAngleDeg) and vertical floor gate.
	 */
	UFUNCTION(BlueprintPure, Category = "NIR|VoiceRouter")
	static bool EvaluateAddressingCandidateWithBodyFacing(
		FVector PlayerBodyLoc,
		FVector PlayerBodyFwd,
		FVector PlayerCamLoc,
		FVector PlayerCamFwd,
		FVector NPCLoc,
		FVector NPCFwd,
		float EffectiveHearingRadiusMeters,
		bool bIsShout,
		float ConeHalfAngleDeg,
		float CloseProximityRadiusM,
		float CloseProximityHalfAngle,
		float MaxVerticalDeltaM,
		float BackFacingMaxMeters,
		bool bIsRecentPartner,
		bool bMatchesClassKeyword,
		float& OutScore,
		float& OutDistanceMeters
	);

	/** Checks whether player's utterance directly addresses a character class by role keyword */
	UFUNCTION(BlueprintPure, Category = "NIR|VoiceRouter")
	static bool UtteranceMentionsCharacterClass(const FString& UtteranceText, ENPCCharacterClass CharClass);

private:
	UFUNCTION()
	void HandlePlayerVoiceTranscribed(const FString& RecognizedText);

	UNPCDecisionComponent* FindBestNPCInternal(const FString& OptionalUtterance, float SpeechRMS, float& OutBestDistMeters) const;

	float FocusTimerAccum = 0.0f;
	UNPCDecisionComponent* LastConversationNPC = nullptr;
	float LastConversationTimeSec = -100.0f;
	float RouterClockSec = 0.0f;
};
