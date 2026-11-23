// Copyright (c) 2026 NIR Project. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "Async/AsyncWork.h"
#include "NPCDecisionTypes.h"

#if __has_include("Voice.h")
#include "Voice.h"
#include "VoiceModule.h"
#define NIR_HAS_VOICE_CAPTURE 1
#else
#define NIR_HAS_VOICE_CAPTURE 0
#endif

#include "NPCVoiceCaptureComponent.generated.h"

// Forward declarations
class UNPCDecisionComponent;

/** Voice input recording modes for player voice control */
UENUM(BlueprintType)
enum class EVoiceInputMode : uint8
{
	PushToTalk UMETA(DisplayName = "Push-to-Talk (Hold)"),
	ToggleRecord UMETA(DisplayName = "Toggle (Click-to-Record)")
};

/** Snapshot of anti-hallucination settings passed safely into the background Whisper worker */
struct FNIRWhisperFilterSettings
{
	bool bEnableAntiHallucination = true;
	float MinSpeechRMS = 0.015f;
	float MinActiveSpeechSeconds = 0.16f;
	float EdgeKeyClickTrimSeconds = 0.035f;
	float MinVoiceZCR = 0.01f;
	float MaxVoiceZCR = 0.42f;
	bool bEnableSileroVAD = true;
	FString VadModelPath = TEXT("code/model-versions/whisper/ggml-silero-v5.1.2.bin");
	float SileroVadThreshold = 0.55f;
	float MaxNoSpeechProb = 0.50f;
	float MinAvgTokenProb = 0.45f;
};

/** Full diagnostic result returned from FNPCWhisperWorker */
struct FNIRWhisperResult
{
	FString RecognizedText;
	float SpeechRMS = 0.0f;
	float NoSpeechProb = 0.0f;
	float AvgTokenProb = 1.0f;
	bool bRejected = false;
	FString RejectReason;
};

DECLARE_DYNAMIC_MULTICAST_DELEGATE_OneParam(FOnVoiceTranscribed, const FString&, RecognizedText);
DECLARE_DYNAMIC_MULTICAST_DELEGATE_OneParam(FOnVoiceRejected, const FString&, RejectReason);
DECLARE_DYNAMIC_MULTICAST_DELEGATE_OneParam(FOnVoiceCaptureStateChanged, bool, bIsCapturing);
DECLARE_DELEGATE_OneParam(FOnWhisperWorkerCompleted, const FNIRWhisperResult&);

/**
 * Asynchronous background worker executing whisper.cpp ASR + 5-layer anti-hallucination filter on CPU thread pool.
 * Guaranteed zero FPS drops and zero hitching on the Unreal Engine GameThread.
 */
class NIRDECISIONENGINE_API FNPCWhisperWorker : public FNonAbandonableTask
{
public:
	FNPCWhisperWorker(
		const TArray<float>& InPCMBuffer,
		const FString& InModelPath,
		const FString& InLanguage,
		const FNIRWhisperFilterSettings& InFilterSettings,
		FOnWhisperWorkerCompleted InCallback
	);

	FORCEINLINE TStatId GetStatId() const
	{
		RETURN_QUICK_DECLARE_CYCLE_STAT(FNPCWhisperWorker, STATGROUP_ThreadPoolAsyncTasks);
	}

	void DoWork();

private:
	TArray<float> AudioBuffer;
	FString ModelPath;
	FString Language;
	FNIRWhisperFilterSettings FilterSettings;
	FOnWhisperWorkerCompleted Callback;

	/** Internal in-memory transcriber with 5-layer anti-hallucination validation */
	FNIRWhisperResult TranscribeAudioInternal();
};

/**
 * Component providing low-latency player microphone capture, ring buffering,
 * whisper.cpp transcription with anti-hallucination filtering, and automatic routing to NPCDecisionComponent.
 */
UCLASS(ClassGroup = (AI), meta = (BlueprintSpawnableComponent))
class NIRDECISIONENGINE_API UNPCVoiceCaptureComponent : public UActorComponent
{
	GENERATED_BODY()

public:
	UNPCVoiceCaptureComponent();

	virtual void BeginPlay() override;
	virtual void TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction) override;

	/** Active voice input mode (PTT vs Toggle) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Voice")
	EVoiceInputMode VoiceInputMode = EVoiceInputMode::PushToTalk;

	/** Path to GGML model file (default: ggml-base.bin for clean Russian recognition) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Voice")
	FString ModelPath = TEXT("code/model-versions/whisper/ggml-base.bin");

	/** Desired speech language code ("ru", "en", or "auto") */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Voice")
	FString Language = TEXT("ru");

	/** Automatically forward recognized speech to target NPCDecisionComponent */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Voice")
	bool bAutoForwardToDecision = true;

	/** Reference to the decision component for direct intent evaluation */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Voice")
	UNPCDecisionComponent* TargetDecisionComponent = nullptr;

	// ---- Anti-Hallucination & VAD Settings (Phase 1) ----

	/** Master toggle for the 5-layer anti-hallucination pipeline */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Voice|AntiHallucination")
	bool bEnableAntiHallucination = true;

	/** Minimum RMS energy per 20ms frame to count as speech (filters ambient noise & breathing) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Voice|AntiHallucination", meta = (ClampMin = "0.001", ClampMax = "0.2"))
	float MinSpeechRMS = 0.015f;

	/** Minimum cumulative active speech duration in seconds (rejects brief clicks/taps) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Voice|AntiHallucination", meta = (ClampMin = "0.05", ClampMax = "2.0"))
	float MinActiveSpeechSeconds = 0.16f;

	/** Trim edge duration (sec) from start & end to remove mechanical PTT key click */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Voice|AntiHallucination", meta = (ClampMin = "0.0", ClampMax = "0.15"))
	float EdgeKeyClickTrimSeconds = 0.035f;

	/** Valid zero-crossing rate lower bound for human voice frames */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Voice|AntiHallucination", meta = (ClampMin = "0.0", ClampMax = "0.2"))
	float MinVoiceZCR = 0.01f;

	/** Valid zero-crossing rate upper bound for human voice frames (rejects pure hiss/static) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Voice|AntiHallucination", meta = (ClampMin = "0.1", ClampMax = "0.9"))
	float MaxVoiceZCR = 0.42f;

	/** Enable built-in whisper.cpp Silero VAD when ggml-silero model is available */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Voice|AntiHallucination")
	bool bEnableSileroVAD = true;

	/** Path to GGML Silero VAD model file */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Voice|AntiHallucination")
	FString VadModelPath = TEXT("code/model-versions/whisper/ggml-silero-v5.1.2.bin");

	/** Silero VAD probability threshold (0.0..1.0; higher = stricter speech detection) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Voice|AntiHallucination", meta = (ClampMin = "0.1", ClampMax = "0.95"))
	float SileroVadThreshold = 0.55f;

	/** Reject Whisper segments whose no_speech_prob exceeds this threshold */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Voice|AntiHallucination", meta = (ClampMin = "0.1", ClampMax = "0.95"))
	float MaxNoSpeechProb = 0.50f;

	/** Reject Whisper segments whose average non-special token probability is below this threshold */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Voice|AntiHallucination", meta = (ClampMin = "0.05", ClampMax = "0.95"))
	float MinAvgTokenProb = 0.45f;

	// ---- Delegates ----

	/** Fires when whisper.cpp produces clean, validated recognized text */
	UPROPERTY(BlueprintAssignable, Category = "NIR|Voice")
	FOnVoiceTranscribed OnVoiceTranscribed;

	/** Fires when audio or Whisper output is silently rejected (silence, noise, or hallucination) */
	UPROPERTY(BlueprintAssignable, Category = "NIR|Voice")
	FOnVoiceRejected OnVoiceRejected;

	/** Fires when microphone recording starts or stops */
	UPROPERTY(BlueprintAssignable, Category = "NIR|Voice")
	FOnVoiceCaptureStateChanged OnCaptureStateChanged;

	// ---- Control API ----

	/** Starts capturing microphone audio into the PCM buffer */
	UFUNCTION(BlueprintCallable, Category = "NIR|Voice")
	void StartVoiceCapture();

	/** Stops audio capture and launches asynchronous whisper.cpp transcription */
	UFUNCTION(BlueprintCallable, Category = "NIR|Voice")
	void StopVoiceCapture();

	/** Toggles voice recording on or off (primarily for ToggleRecord mode) */
	UFUNCTION(BlueprintCallable, Category = "NIR|Voice")
	void ToggleVoiceCapture();

	/** Query whether audio is actively being captured */
	UFUNCTION(BlueprintPure, Category = "NIR|Voice")
	bool IsCapturingVoice() const { return bIsCapturing; }

	/** Get active voice input mode */
	UFUNCTION(BlueprintPure, Category = "NIR|Voice")
	EVoiceInputMode GetInputMode() const { return VoiceInputMode; }

	/** Set active voice input mode */
	UFUNCTION(BlueprintCallable, Category = "NIR|Voice")
	void SetInputMode(EVoiceInputMode InMode) { VoiceInputMode = InMode; }

	/** Ingest incoming 16000 Hz mono float32 PCM samples into the capture buffer */
	UFUNCTION(BlueprintCallable, Category = "NIR|Voice")
	void IngestAudioSamples(const TArray<float>& Samples);

	/** Clear active audio ring buffer */
	UFUNCTION(BlueprintCallable, Category = "NIR|Voice")
	void ClearAudioBuffer();

	/** Returns current sample count in the capture buffer */
	UFUNCTION(BlueprintPure, Category = "NIR|Voice")
	int32 GetBufferedSampleCount() const;

	// ---- Anti-Hallucination Static Helpers (BlueprintPure & Unit-Testable) ----

	/**
	 * Layer 1: Energy + ZCR frame VAD, PTT edge-click trim, DC offset removal, and silence trimming.
	 * @return True if valid speech activity was found and OutTrimmedPCM is ready for ASR; false if noise/silence.
	 */
	UFUNCTION(BlueprintPure, Category = "NIR|Voice|AntiHallucination")
	static bool AnalyzeAndTrimSpeechAudio(
		const TArray<float>& InPCM,
		TArray<float>& OutTrimmedPCM,
		float& OutActiveRMS,
		FString& OutRejectReason,
		float InMinSpeechRMS = 0.015f,
		float InMinActiveSeconds = 0.16f,
		float InEdgeTrimSeconds = 0.035f,
		float InMinZCR = 0.01f,
		float InMaxZCR = 0.42f
	);

	/**
	 * Layer 5: Text-level Whisper hallucination filter (brackets, subtitle stamps, repetitions, wrong script).
	 * @return True if the text was REJECTED as a hallucination/empty; false if clean (OutCleanedText populated).
	 */
	UFUNCTION(BlueprintPure, Category = "NIR|Voice|AntiHallucination")
	static bool FilterWhisperHallucination(
		const FString& InRawText,
		const FString& InLanguage,
		FString& OutCleanedText,
		FString& OutRejectReason
	);

	/** Called on the GameThread when background transcription finishes with full diagnostics */
	void OnTranscriptionResult(const FNIRWhisperResult& Result);

	/** Called on the GameThread with recognized text (kept for direct invocation & compatibility) */
	void OnTranscriptionCompleted(const FString& RecognizedText);

	// ---- Diagnostics (ReadOnly in Blueprint & Debug HUD) ----

	/** Diagnostic last recognized text */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Voice")
	FString LastRecognizedText;

	/** Active speech RMS energy of the last utterance (used for volume HUD & dynamic hearing radius) */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Voice")
	float LastSpeechRMS = 0.0f;

	/** Whisper no_speech_prob of the last transcription */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Voice")
	float LastNoSpeechProb = 0.0f;

	/** Whisper average token probability of the last transcription */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Voice")
	float LastAvgTokenProb = 1.0f;

	/** Reason why the last utterance was rejected (empty if accepted) */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Voice")
	FString LastRejectReason;

private:
	bool EnsureVoiceDevice();
	void PumpVoiceData();
	FNIRWhisperFilterSettings BuildFilterSettings() const;

	bool bIsCapturing = false;
	TArray<float> PCMBuffer;
	static const int32 MaxBufferCapacity = 16000 * 30; // 30 seconds max ring buffer

#if NIR_HAS_VOICE_CAPTURE
	TSharedPtr<IVoiceCapture> VoiceCaptureDevice;
#endif
};
