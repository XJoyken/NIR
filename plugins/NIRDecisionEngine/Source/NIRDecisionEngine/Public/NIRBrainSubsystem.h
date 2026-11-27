// Copyright (c) 2026 NIR Project. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include "Subsystems/GameInstanceSubsystem.h"
#include "NPCDecisionTypes.h"
#include "NIRBrainSubsystem.generated.h"

DECLARE_DELEGATE_TwoParams(FOnNIRBrainPredictionCompleted, bool /*bSuccess*/, const FNPCPlan& /*Plan*/);
DECLARE_DYNAMIC_MULTICAST_DELEGATE_OneParam(FOnNIRBrainReadyChanged, bool, bAreNativeModelsReady);

/**
 * Shared GameInstanceSubsystem providing 100% native, offline, in-engine NLU v5 + DDM inference
 * via ONNX Runtime C API (zero HTTP, zero Python server, ~31 MB RAM shared across all NPCs, ~3-6 ms/call).
 */
UCLASS(BlueprintType)
class NIRDECISIONENGINE_API UNIRBrainSubsystem : public UGameInstanceSubsystem
{
	GENERATED_BODY()

public:
#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
	virtual void Initialize(FSubsystemCollectionBase& Collection) override;
	virtual void Deinitialize() override;
#endif

	/** Active inference backend (default: NativeONNX directly inside UE5) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Brain")
	ENIRInferenceBackend InferenceBackend = ENIRInferenceBackend::NativeONNX;

	/** Path to Russian NLU v5 INT8 ONNX model */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Brain|Models")
	FString NLUModelPathRU = TEXT("code/model-versions/v5/nir_nlu_ru_int8.onnx");

	/** Path to Russian WordPiece vocabulary file (vocab_ru.txt) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Brain|Models")
	FString NLUVocabPathRU = TEXT("code/model-versions/v5/vocab_ru.txt");

	/** Path to English NLU v5 INT8 ONNX model (optional) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Brain|Models")
	FString NLUModelPathEN = TEXT("code/model-versions/v5/nir_nlu_en_int8.onnx");

	/** Path to English WordPiece vocabulary file (vocab_en.txt, optional) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Brain|Models")
	FString NLUVocabPathEN = TEXT("code/model-versions/v5/vocab_en.txt");

	/** Path to Unrolled 6-step Decision Diffuser INT8 ONNX model */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Brain|Models")
	FString DDMModelPath = TEXT("code/model-versions/ddm/nir_diffuser_unrolled_int8.onnx");

	/** If true, falls back to local heuristic when ONNX models or library are missing */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Brain")
	bool bFallbackToHeuristicOnMissingModels = true;

	/** Tier 2 DROP minimum Top-1 NLU intent probability (75% balanced for live voice) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Brain|DROP", meta = (ClampMin = "0.5", ClampMax = "0.95"))
	float DropConfidenceThreshold = 0.75f;

	/** Tier 2 DROP minimum probability margin (Top1 - Top2) (45% balanced for live voice) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Brain|DROP", meta = (ClampMin = "0.1", ClampMax = "0.9"))
	float DropMarginThreshold = 0.45f;

	/** True once native ONNX NLU v5 + DDM sessions are loaded in RAM */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Brain")
	bool bNativeModelsReady = false;

	/** Last reported end-to-end NLU + DDM latency in milliseconds */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Brain")
	float LastInferenceLatencyMs = 0.0f;

	/** Fires when native ONNX models finish loading in background */
	UPROPERTY(BlueprintAssignable, Category = "NIR|Brain")
	FOnNIRBrainReadyChanged OnBrainReadyChanged;

	/** Preloads ONNX Runtime + NLU v5 + DDM models on a background thread */
	UFUNCTION(BlueprintCallable, Category = "NIR|Brain")
	void PreloadNativeModelsAsync();

	/**
	 * Asynchronously runs native in-engine NLU v5 + DDM ONNX inference on background thread.
	 * Callback is guaranteed to execute on the GameThread.
	 */
	void RequestPrediction(
		const FString& UtteranceText,
		const FString& NPCName,
		const FNPCGameState& GameState,
		FOnNIRBrainPredictionCompleted OnCompleted
	);

	/**
	 * Offline keyword-based RU/EN intent & sentiment classifier (fallback if ONNX models are missing).
	 */
	UFUNCTION(BlueprintPure, Category = "NIR|Brain")
	static void ClassifySpeechLocalHeuristic(
		const FString& UtteranceText,
		ENPCIntent& OutIntent,
		ENPCSentiment& OutSentiment,
		float& OutConfidence,
		float& OutMargin
	);

private:
	void RunLocalFallbackPrediction(
		const FString& UtteranceText,
		const FNPCGameState& GameState,
		FOnNIRBrainPredictionCompleted OnCompleted
	);
};
