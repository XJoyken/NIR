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

DECLARE_DYNAMIC_MULTICAST_DELEGATE_OneParam(FOnVoiceTranscribed, const FString&, RecognizedText);
DECLARE_DYNAMIC_MULTICAST_DELEGATE_OneParam(FOnVoiceCaptureStateChanged, bool, bIsCapturing);
DECLARE_DELEGATE_OneParam(FOnWhisperWorkerCompleted, const FString&);

/**
 * Asynchronous background worker executing whisper.cpp ASR on CPU thread pool.
 * Guaranteed zero FPS drops and zero hitching on the Unreal Engine GameThread.
 */
class NIRDECISIONENGINE_API FNPCWhisperWorker : public FNonAbandonableTask
{
public:
	FNPCWhisperWorker(
		const TArray<float>& InPCMBuffer,
		const FString& InModelPath,
		const FString& InLanguage,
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
	FOnWhisperWorkerCompleted Callback;

	/** Internal in-memory fallback transcriber / validator */
	FString TranscribeAudioInternal();
};

/**
 * Component providing low-latency player microphone capture, ring buffering,
 * whisper.cpp transcription, and automatic routing to NPCDecisionComponent.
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

	/** Path to GGML model file */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Voice")
	FString ModelPath = TEXT("code/model-versions/whisper/ggml-tiny.bin");

	/** Desired speech language code ("auto", "ru", "en") */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Voice")
	FString Language = TEXT("auto");

	/** Automatically forward recognized speech to target NPCDecisionComponent */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Voice")
	bool bAutoForwardToDecision = true;

	/** Reference to the decision component for direct intent evaluation */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Voice")
	UNPCDecisionComponent* TargetDecisionComponent = nullptr;

	/** Fires when whisper.cpp transcription successfully finishes */
	UPROPERTY(BlueprintAssignable, Category = "NIR|Voice")
	FOnVoiceTranscribed OnVoiceTranscribed;

	/** Fires when microphone recording starts or stops */
	UPROPERTY(BlueprintAssignable, Category = "NIR|Voice")
	FOnVoiceCaptureStateChanged OnCaptureStateChanged;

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

	/** Called on the GameThread when background transcription finishes */
	void OnTranscriptionCompleted(const FString& RecognizedText);

	/** Diagnostic last recognized text */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Voice")
	FString LastRecognizedText;

private:
	bool EnsureVoiceDevice();
	void PumpVoiceData();

	bool bIsCapturing = false;
	TArray<float> PCMBuffer;
	static const int32 MaxBufferCapacity = 16000 * 30; // 30 seconds max ring buffer

#if NIR_HAS_VOICE_CAPTURE
	TSharedPtr<IVoiceCapture> VoiceCaptureDevice;
#endif
};
