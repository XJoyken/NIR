// Copyright (c) 2026 NIR Project. All Rights Reserved.

#include "NIRBrainSubsystem.h"
#include "NIRWordPieceTokenizer.h"
#include "NPCDecisionComponent.h"
#include "NPCDiffusionWorker.h"
#include "NPCTransitionValidator.h"
#include "NIRDecisionEngineModule.h"

#include <cmath>
#include <vector>
#include <string>

#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
#include "Async/Async.h"
#include "Async/AsyncWork.h"
#include "HAL/PlatformProcess.h"
#include "HAL/PlatformTime.h"
#include "HAL/FileManager.h"
#include "HAL/CriticalSection.h"
#include "Misc/Paths.h"
#include "Misc/ScopeLock.h"
#include "Interfaces/IPluginManager.h"
#endif

#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST) && defined(WITH_ONNXRUNTIME_LIB) && __has_include("onnxruntime_c_api.h")
#include "onnxruntime_c_api.h"
#define NIR_HAS_ORT_HEADER 1
#else
#define NIR_HAS_ORT_HEADER 0
#endif

#if NIR_HAS_ORT_HEADER
namespace NIRNativeONNX
{
	typedef const OrtApiBase* (*FOrtGetApiBaseFn)();

	struct FEngineState
	{
		void* DllHandle = nullptr;
		const OrtApi* Ort = nullptr;
		OrtEnv* Env = nullptr;
		OrtSessionOptions* SessOpts = nullptr;
		OrtMemoryInfo* MemInfo = nullptr;

		OrtSession* NluSessionRU = nullptr;
		OrtSession* NluSessionEN = nullptr;
		OrtSession* DdmSession = nullptr;

		FNIRWordPieceTokenizer TokenizerRU;
		FNIRWordPieceTokenizer TokenizerEN;

		bool bTriedLoad = false;
		bool bModelsLoaded = false;

		bool IsReady() const
		{
			return Ort != nullptr && Env != nullptr && MemInfo != nullptr
				&& NluSessionRU != nullptr && TokenizerRU.IsLoaded()
				&& DdmSession != nullptr;
		}
	};

	static FEngineState GState;
	static FCriticalSection GStateLock;

	static bool CheckOrt(const OrtApi* Ort, OrtStatus* Status, const TCHAR* Context)
	{
		if (Status == nullptr)
		{
			return true;
		}
		const char* Msg = Ort ? Ort->GetErrorMessage(Status) : "Unknown ORT error";
		UE_LOG(LogNIRDecisionEngine, Error, TEXT("NIRNativeONNX [%s]: %s"), Context, UTF8_TO_TCHAR(Msg));
		if (Ort)
		{
			Ort->ReleaseStatus(Status);
		}
		return false;
	}

	static FString ResolveModelFile(const FString& InPath, const FString& ContentSubDir, bool bLogIfMissing)
	{
		if (InPath.IsEmpty())
		{
			return FString();
		}

		TArray<FString> Candidates;
		if (!FPaths::IsRelative(InPath))
		{
			Candidates.Add(InPath);
		}
		else
		{
			const FString FileName = FPaths::GetCleanFilename(InPath);
			Candidates.Add(FPaths::Combine(FPaths::ProjectContentDir(), TEXT("NIR/Models"), ContentSubDir, FileName));
			Candidates.Add(FPaths::Combine(FPaths::ProjectContentDir(), TEXT("NIR/Models"), FileName));
			Candidates.Add(FPaths::Combine(FPaths::ProjectDir(), InPath));
			Candidates.Add(FPaths::Combine(FPaths::ProjectDir(), TEXT("../"), InPath));
			if (TSharedPtr<IPlugin> Plugin = IPluginManager::Get().FindPlugin(TEXT("NIRDecisionEngine")))
			{
				Candidates.Add(FPaths::Combine(Plugin->GetBaseDir(), TEXT("../../"), InPath));
				Candidates.Add(FPaths::Combine(Plugin->GetBaseDir(), TEXT("Resources/Models"), ContentSubDir, FileName));
			}
		}

		for (const FString& Candidate : Candidates)
		{
			const FString Full = FPaths::ConvertRelativePathToFull(Candidate);
			if (IFileManager::Get().FileExists(*Full))
			{
				return Full;
			}
		}

		if (bLogIfMissing)
		{
			UE_LOG(LogNIRDecisionEngine, Warning, TEXT("NIRNativeONNX: file '%s' not found. Run ./scripts/sync_plugin_to_ue.sh --copy-models. Tried:"), *InPath);
			for (const FString& Candidate : Candidates)
			{
				UE_LOG(LogNIRDecisionEngine, Warning, TEXT("   %s"), *FPaths::ConvertRelativePathToFull(Candidate));
			}
		}
		return FString();
	}

	static OrtSession* CreateSessionFromPath(const FString& FullPath, const TCHAR* Label)
	{
		if (FullPath.IsEmpty() || !GState.Ort || !GState.Env || !GState.SessOpts)
		{
			return nullptr;
		}

		OrtSession* OutSess = nullptr;
#if PLATFORM_WINDOWS
		OrtStatus* Status = GState.Ort->CreateSession(GState.Env, *FullPath, GState.SessOpts, &OutSess);
#else
		FTCHARToUTF8 PathUtf8(*FullPath);
		OrtStatus* Status = GState.Ort->CreateSession(GState.Env, PathUtf8.Get(), GState.SessOpts, &OutSess);
#endif
		if (!CheckOrt(GState.Ort, Status, Label))
		{
			return nullptr;
		}
		return OutSess;
	}

	static bool EnsureInitialized(
		const FString& NluRuPath,
		const FString& VocabRuPath,
		const FString& NluEnPath,
		const FString& VocabEnPath,
		const FString& DdmPath
	)
	{
		FScopeLock Lock(&GStateLock);
		if (GState.bModelsLoaded)
		{
			return GState.IsReady();
		}

		if (!GState.bTriedLoad)
		{
			GState.bTriedLoad = true;

			FString BaseDir;
			if (TSharedPtr<IPlugin> Plugin = IPluginManager::Get().FindPlugin(TEXT("NIRDecisionEngine")))
			{
				BaseDir = Plugin->GetBaseDir();
			}
			if (BaseDir.IsEmpty())
			{
				UE_LOG(LogNIRDecisionEngine, Error, TEXT("NIRNativeONNX: plugin NIRDecisionEngine not found."));
				return false;
			}

#if PLATFORM_WINDOWS
			const FString LibDir = FPaths::Combine(BaseDir, TEXT("Source/ThirdParty/onnxruntime/lib/Win64"));
			const FString LibFile = FPaths::Combine(LibDir, TEXT("onnxruntime.dll"));
#elif PLATFORM_MAC
			const FString LibDir = FPaths::Combine(BaseDir, TEXT("Source/ThirdParty/onnxruntime/lib/Mac"));
			const FString LibFile = FPaths::Combine(LibDir, TEXT("libonnxruntime.1.31.1.dylib"));
#else
			const FString LibDir = FPaths::Combine(BaseDir, TEXT("Source/ThirdParty/onnxruntime/lib/Linux"));
			const FString LibFile = FPaths::Combine(LibDir, TEXT("libonnxruntime.so"));
#endif

			if (!IFileManager::Get().FileExists(*LibFile))
			{
				UE_LOG(LogNIRDecisionEngine, Error, TEXT("NIRNativeONNX: library not found: %s"), *LibFile);
				return false;
			}

			FPlatformProcess::PushDllDirectory(*LibDir);
			GState.DllHandle = FPlatformProcess::GetDllHandle(*LibFile);
			FPlatformProcess::PopDllDirectory(*LibDir);
			if (!GState.DllHandle)
			{
				UE_LOG(LogNIRDecisionEngine, Error, TEXT("NIRNativeONNX: failed to load %s"), *LibFile);
				return false;
			}

			FOrtGetApiBaseFn GetApiBase = (FOrtGetApiBaseFn)FPlatformProcess::GetDllExport(GState.DllHandle, TEXT("OrtGetApiBase"));
			if (!GetApiBase)
			{
				UE_LOG(LogNIRDecisionEngine, Error, TEXT("NIRNativeONNX: OrtGetApiBase export missing."));
				return false;
			}

			const OrtApiBase* ApiBase = GetApiBase();
			GState.Ort = ApiBase ? ApiBase->GetApi(ORT_API_VERSION) : nullptr;
			if (!GState.Ort)
			{
				UE_LOG(LogNIRDecisionEngine, Error, TEXT("NIRNativeONNX: failed to acquire OrtApi v%d."), ORT_API_VERSION);
				return false;
			}

			if (!CheckOrt(GState.Ort, GState.Ort->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "NIRDecisionEngine", &GState.Env), TEXT("CreateEnv")) ||
				!CheckOrt(GState.Ort, GState.Ort->CreateSessionOptions(&GState.SessOpts), TEXT("CreateSessionOptions")) ||
				!CheckOrt(GState.Ort, GState.Ort->SetIntraOpNumThreads(GState.SessOpts, 2), TEXT("SetIntraOpNumThreads")) ||
				!CheckOrt(GState.Ort, GState.Ort->SetSessionGraphOptimizationLevel(GState.SessOpts, ORT_ENABLE_ALL), TEXT("SetOptLevel")) ||
				!CheckOrt(GState.Ort, GState.Ort->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &GState.MemInfo), TEXT("CreateCpuMemoryInfo")))
			{
				return false;
			}

			UE_LOG(LogNIRDecisionEngine, Log, TEXT("NIRNativeONNX: loaded ONNX Runtime from %s"), *LibFile);
		}

		if (!GState.Ort || !GState.Env)
		{
			return false;
		}

		const double T0 = FPlatformTime::Seconds();

		// Load RU NLU v5 + vocab (required)
		const FString ResolvedNluRu = ResolveModelFile(NluRuPath, TEXT("v5"), true);
		const FString ResolvedVocabRu = ResolveModelFile(VocabRuPath, TEXT("v5"), true);
		const FString ResolvedDdm = ResolveModelFile(DdmPath, TEXT("ddm"), true);

		if (ResolvedNluRu.IsEmpty() || ResolvedVocabRu.IsEmpty() || ResolvedDdm.IsEmpty())
		{
			return false;
		}

		{
			FTCHARToUTF8 VocabUtf8(*ResolvedVocabRu);
			if (!GState.TokenizerRU.LoadVocabFromFile(std::string(VocabUtf8.Get()), /*bInLowercase=*/false))
			{
				UE_LOG(LogNIRDecisionEngine, Error, TEXT("NIRNativeONNX: failed to load RU vocab '%s'."), *ResolvedVocabRu);
				return false;
			}
		}

		GState.NluSessionRU = CreateSessionFromPath(ResolvedNluRu, TEXT("CreateSession NLU_RU"));
		GState.DdmSession = CreateSessionFromPath(ResolvedDdm, TEXT("CreateSession DDM"));

		// Load optional EN NLU v5 + vocab
		const FString ResolvedNluEn = ResolveModelFile(NluEnPath, TEXT("v5"), false);
		const FString ResolvedVocabEn = ResolveModelFile(VocabEnPath, TEXT("v5"), false);
		if (!ResolvedNluEn.IsEmpty() && !ResolvedVocabEn.IsEmpty())
		{
			FTCHARToUTF8 VocabEnUtf8(*ResolvedVocabEn);
			if (GState.TokenizerEN.LoadVocabFromFile(std::string(VocabEnUtf8.Get()), /*bInLowercase=*/true))
			{
				GState.NluSessionEN = CreateSessionFromPath(ResolvedNluEn, TEXT("CreateSession NLU_EN"));
			}
		}

		GState.bModelsLoaded = GState.IsReady();
		if (GState.bModelsLoaded)
		{
			UE_LOG(LogNIRDecisionEngine, Log, TEXT("NIRNativeONNX: NLU v5 (RU=%d tok, EN=%s) + DDM INT8 ready in %.0f ms (100%% offline in-engine)!"),
				GState.TokenizerRU.GetVocabSize(),
				GState.NluSessionEN ? TEXT("YES") : TEXT("NO"),
				(FPlatformTime::Seconds() - T0) * 1000.0);
		}

		return GState.bModelsLoaded;
	}

	static bool DetectIsEnglish(const FString& Text)
	{
		int32 Cyrillic = 0;
		int32 Latin = 0;
		for (int32 i = 0; i < Text.Len(); ++i)
		{
			const TCHAR Ch = Text[i];
			if (Ch >= 0x0400 && Ch <= 0x04FF)
			{
				Cyrillic++;
			}
			else if ((Ch >= TEXT('a') && Ch <= TEXT('z')) || (Ch >= TEXT('A') && Ch <= TEXT('Z')))
			{
				Latin++;
			}
		}
		return (Cyrillic == 0 && Latin > 0);
	}

	static void ComputeSoftmax(const float* Logits, int32 Count, TArray<float>& OutProbs)
	{
		OutProbs.SetNum(Count);
		float MaxVal = Logits[0];
		for (int32 i = 1; i < Count; ++i)
		{
			if (Logits[i] > MaxVal)
			{
				MaxVal = Logits[i];
			}
		}
		double SumExp = 0.0;
		for (int32 i = 0; i < Count; ++i)
		{
			const float Val = std::exp(Logits[i] - MaxVal);
			OutProbs[i] = Val;
			SumExp += static_cast<double>(Val);
		}
		for (int32 i = 0; i < Count; ++i)
		{
			OutProbs[i] = static_cast<float>(static_cast<double>(OutProbs[i]) / SumExp);
		}
	}

	static bool RunNativePipeline(
		const FString& UtteranceText,
		const FString& NPCName,
		const FNPCGameState& GameState,
		float DropConfThreshold,
		float DropMarginThreshold,
		FNPCPlan& OutPlan,
		float& OutLatencyMs
	)
	{
		FScopeLock Lock(&GStateLock);
		if (!GState.IsReady())
		{
			return false;
		}

		const double T0 = FPlatformTime::Seconds();
		OutPlan = FNPCPlan();
		OutPlan.SourceUtterance = UtteranceText;

		// 1. Tier 1 Pre-Gate (instant)
		FString PreGateReason;
		if (UNPCDecisionComponent::ValidateSpeechPreGate(UtteranceText, PreGateReason))
		{
			OutPlan.bIsDrop = true;
			OutPlan.bIsFallback = true;
			OutPlan.DropReason = PreGateReason;
			OutPlan.IncomprehensionReply = UNPCDecisionComponent::GetIncomprehensionReply(NPCName, DetectIsEnglish(UtteranceText) ? TEXT("en") : TEXT("ru"));
			OutLatencyMs = static_cast<float>((FPlatformTime::Seconds() - T0) * 1000.0);
			return true;
		}

		// 2. Select RU vs EN NLU session & WordPiece tokenizer
		const bool bUseEN = DetectIsEnglish(UtteranceText) && GState.NluSessionEN != nullptr && GState.TokenizerEN.IsLoaded();
		OrtSession* ActiveNlu = bUseEN ? GState.NluSessionEN : GState.NluSessionRU;
		const FNIRWordPieceTokenizer& ActiveTok = bUseEN ? GState.TokenizerEN : GState.TokenizerRU;

		FTCHARToUTF8 UttUtf8(*UtteranceText);
		std::vector<int64_t> InputIds;
		std::vector<int64_t> AttMask;
		ActiveTok.EncodeUTF8(std::string(UttUtf8.Get()), InputIds, AttMask, 64);

		int64_t NluShape[2] = { 1, static_cast<int64_t>(InputIds.size()) };
		OrtValue* TensorIds = nullptr;
		OrtValue* TensorMask = nullptr;

		if (!CheckOrt(GState.Ort, GState.Ort->CreateTensorWithDataAsOrtValue(
				GState.MemInfo, InputIds.data(), InputIds.size() * sizeof(int64_t),
				NluShape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &TensorIds), TEXT("CreateIdsTensor")) ||
			!CheckOrt(GState.Ort, GState.Ort->CreateTensorWithDataAsOrtValue(
				GState.MemInfo, AttMask.data(), AttMask.size() * sizeof(int64_t),
				NluShape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &TensorMask), TEXT("CreateMaskTensor")))
		{
			if (TensorIds) GState.Ort->ReleaseValue(TensorIds);
			if (TensorMask) GState.Ort->ReleaseValue(TensorMask);
			return false;
		}

		const char* NluInNames[2] = { "input_ids", "attention_mask" };
		const OrtValue* NluInVals[2] = { TensorIds, TensorMask };
		const char* NluOutNames[2] = { "intent_logits", "sent_logits" };
		OrtValue* NluOutVals[2] = { nullptr, nullptr };

		const bool bNluOk = CheckOrt(GState.Ort, GState.Ort->Run(
			ActiveNlu, nullptr, NluInNames, NluInVals, 2, NluOutNames, 2, NluOutVals), TEXT("RunNLU"));

		GState.Ort->ReleaseValue(TensorIds);
		GState.Ort->ReleaseValue(TensorMask);

		if (!bNluOk || !NluOutVals[0] || !NluOutVals[1])
		{
			if (NluOutVals[0]) GState.Ort->ReleaseValue(NluOutVals[0]);
			if (NluOutVals[1]) GState.Ort->ReleaseValue(NluOutVals[1]);
			return false;
		}

		float* IntentLogits = nullptr;
		float* SentLogits = nullptr;
		const bool bGotData =
			CheckOrt(GState.Ort, GState.Ort->GetTensorMutableData(NluOutVals[0], (void**)&IntentLogits), TEXT("GetIntentData")) &&
			CheckOrt(GState.Ort, GState.Ort->GetTensorMutableData(NluOutVals[1], (void**)&SentLogits), TEXT("GetSentData"));

		if (!bGotData || !IntentLogits || !SentLogits)
		{
			GState.Ort->ReleaseValue(NluOutVals[0]);
			GState.Ort->ReleaseValue(NluOutVals[1]);
			return false;
		}

		TArray<float> IntentProbs;
		TArray<float> SentProbs;
		ComputeSoftmax(IntentLogits, 8, IntentProbs);
		ComputeSoftmax(SentLogits, 3, SentProbs);

		GState.Ort->ReleaseValue(NluOutVals[0]);
		GState.Ort->ReleaseValue(NluOutVals[1]);

		// Top-1 and Top-2 Intent probabilities
		int32 BestIntentIdx = 0;
		float Top1Intent = IntentProbs[0];
		float Top2Intent = 0.0f;
		for (int32 i = 1; i < 8; ++i)
		{
			if (IntentProbs[i] > Top1Intent)
			{
				Top2Intent = Top1Intent;
				Top1Intent = IntentProbs[i];
				BestIntentIdx = i;
			}
			else if (IntentProbs[i] > Top2Intent)
			{
				Top2Intent = IntentProbs[i];
			}
		}

		int32 BestSentIdx = 0;
		float Top1Sent = SentProbs[0];
		for (int32 i = 1; i < 3; ++i)
		{
			if (SentProbs[i] > Top1Sent)
			{
				Top1Sent = SentProbs[i];
				BestSentIdx = i;
			}
		}

		ENPCIntent DetectedIntent = static_cast<ENPCIntent>(BestIntentIdx);
		ENPCSentiment DetectedSent = static_cast<ENPCSentiment>(BestSentIdx);
		float Margin = Top1Intent - Top2Intent;
		float IntentProb = Top1Intent;
		float SentProb = Top1Sent;

		// 3. Tier 2 Sentiment-Aware DROP check (exact parity with demo_e2e_pipeline.py & plan/spell-check.md)
		bool bSentimentOverridden = false;
		if (DetectedSent == ENPCSentiment::Aggressive && SentProb >= 0.75f)
		{
			if (DetectedIntent == ENPCIntent::Other || DetectedIntent == ENPCIntent::Threat)
			{
				DetectedIntent = UNPCDecisionComponent::HasDirectViolenceWords(UtteranceText)
					? ENPCIntent::Threat
					: ENPCIntent::Other;
				bSentimentOverridden = true;
			}
			else if (IntentProb >= 0.40f)
			{
				bSentimentOverridden = true;
			}
		}

		// 3b. Peaceful topic rescue for "Кто ты?" / "Как тебя зовут?" and short call-outs ("Алло!", "Эй!")
		// Never overrides direct violence words or high-confidence aggressive threats!
		if (!bSentimentOverridden &&
			DetectedIntent != ENPCIntent::Threat &&
			!UNPCDecisionComponent::HasDirectViolenceWords(UtteranceText))
		{
			if (NIRTypeHelpers::IsIdentityQuestionUtterance(UtteranceText))
			{
				DetectedIntent = ENPCIntent::Lore;
				DetectedSent = ENPCSentiment::Neutral;
				IntentProb = FMath::Max(IntentProb, 0.88f);
				Margin = FMath::Max(Margin, 0.70f);
			}
			else if (NIRTypeHelpers::IsAttentionCallUtterance(UtteranceText))
			{
				DetectedIntent = ENPCIntent::Greeting;
				DetectedSent = ENPCSentiment::Neutral;
				IntentProb = FMath::Max(IntentProb, 0.88f);
				Margin = FMath::Max(Margin, 0.70f);
			}
		}

		if (!bSentimentOverridden && (IntentProb < DropConfThreshold || Margin < DropMarginThreshold))
		{
			OutPlan.bIsDrop = true;
			OutPlan.bIsFallback = true;
			OutPlan.DetectedIntent = DetectedIntent;
			OutPlan.DetectedSentiment = DetectedSent;
			OutPlan.NLUConfidence = IntentProb;
			OutPlan.SentimentConfidence = SentProb;
			OutPlan.ConfidenceMargin = Margin;
			OutPlan.DropReason = FString::Printf(TEXT("DROP: Непонятная речь (уверенность %.1f%% < %.0f%% или отрыв %.1f%% < %.0f%%)"),
				IntentProb * 100.0f, DropConfThreshold * 100.0f, Margin * 100.0f, DropMarginThreshold * 100.0f);
			OutPlan.IncomprehensionReply = UNPCDecisionComponent::GetIncomprehensionReply(NPCName, bUseEN ? TEXT("en") : TEXT("ru"));
			OutLatencyMs = static_cast<float>((FPlatformTime::Seconds() - T0) * 1000.0f);
			return true;
		}

		// Effective NLU confidence (use IntentProb as primary, preserving real probability for Phase 7 85% gate!)
		const float EffectiveNluConf = bSentimentOverridden
			? FMath::Max(IntentProb, SentProb)
			: IntentProb;
		const float EffectiveMargin = bSentimentOverridden
			? FMath::Max(Margin, 0.55f)
			: Margin;

		// 4. Build 21-dim conditioning vector & run DDM Unrolled INT8 ONNX
		FNPCConditionVector Cond = FNPCConditionVector::Build(DetectedIntent, DetectedSent, GameState);
		std::vector<float> InitialNoise(64, 0.0f);

		int64_t CondShape[2] = { 1, 21 };
		int64_t NoiseShape[3] = { 1, 4, 16 };
		OrtValue* TensorCond = nullptr;
		OrtValue* TensorNoise = nullptr;

		if (!CheckOrt(GState.Ort, GState.Ort->CreateTensorWithDataAsOrtValue(
				GState.MemInfo, Cond.Values.GetData(), 21 * sizeof(float),
				CondShape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &TensorCond), TEXT("CreateCondTensor")) ||
			!CheckOrt(GState.Ort, GState.Ort->CreateTensorWithDataAsOrtValue(
				GState.MemInfo, InitialNoise.data(), 64 * sizeof(float),
				NoiseShape, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &TensorNoise), TEXT("CreateNoiseTensor")))
		{
			if (TensorCond) GState.Ort->ReleaseValue(TensorCond);
			if (TensorNoise) GState.Ort->ReleaseValue(TensorNoise);
			return false;
		}

		const char* DdmInNames[2] = { "condition", "initial_noise" };
		const OrtValue* DdmInVals[2] = { TensorCond, TensorNoise };
		const char* DdmOutNames[1] = { "trajectory" };
		OrtValue* DdmOutVal = nullptr;

		const bool bDdmOk = CheckOrt(GState.Ort, GState.Ort->Run(
			GState.DdmSession, nullptr, DdmInNames, DdmInVals, 2, DdmOutNames, 1, &DdmOutVal), TEXT("RunDDM"));

		GState.Ort->ReleaseValue(TensorCond);
		GState.Ort->ReleaseValue(TensorNoise);

		if (!bDdmOk || !DdmOutVal)
		{
			if (DdmOutVal) GState.Ort->ReleaseValue(DdmOutVal);
			return false;
		}

		float* TrajData = nullptr;
		const bool bGotTraj = CheckOrt(GState.Ort, GState.Ort->GetTensorMutableData(DdmOutVal, (void**)&TrajData), TEXT("GetTrajData"));
		if (!bGotTraj || !TrajData)
		{
			GState.Ort->ReleaseValue(DdmOutVal);
			return false;
		}

		OutPlan.DetectedIntent = DetectedIntent;
		OutPlan.DetectedSentiment = DetectedSent;
		OutPlan.NLUConfidence = EffectiveNluConf;
		OutPlan.SentimentConfidence = SentProb;
		OutPlan.ConfidenceMargin = EffectiveMargin;
		OutPlan.bIsDrop = false;
		OutPlan.bIsFallback = false;

		for (int32 StepIdx = 0; StepIdx < 4; ++StepIdx)
		{
			const float* Row = TrajData + (StepIdx * 16);
			int32 BestActIdx = 0;
			float BestScore = Row[0];
			for (int32 a = 1; a < 16; ++a)
			{
				if (Row[a] > BestScore)
				{
					BestScore = Row[a];
					BestActIdx = a;
				}
			}

			FNPCDecisionStep Step;
			Step.Action = static_cast<ENPCActionType>(BestActIdx);
			Step.Confidence = FMath::Clamp(BestScore, 0.0f, 1.0f);
			Step.EstimatedDurationSec = UNPCTransitionValidator::GetActionDuration(Step.Action);
			Step.bWasMasked = false;
			Step.ActionProbabilities.SetNum(16);
			for (int32 a = 0; a < 16; ++a)
			{
				Step.ActionProbabilities[a] = Row[a];
			}
			OutPlan.Steps.Add(Step);
		}

		GState.Ort->ReleaseValue(DdmOutVal);

		// 5. Apply TransitionValidator safety action masks
		OutPlan = UNPCTransitionValidator::ValidateAndMaskPlan(OutPlan, GameState, 0.45f);
		OutLatencyMs = static_cast<float>((FPlatformTime::Seconds() - T0) * 1000.0);

		UE_LOG(LogNIRDecisionEngine, Log,
			TEXT("NIRNativeONNX [%.1f ms]: '%s' -> Intent=%d(%.2f) Sent=%d(%.2f) Margin=%.2f -> [%s, %s, %s, %s]"),
			OutLatencyMs, *UtteranceText,
			static_cast<int32>(OutPlan.DetectedIntent), OutPlan.NLUConfidence,
			static_cast<int32>(OutPlan.DetectedSentiment), OutPlan.SentimentConfidence,
			OutPlan.ConfidenceMargin,
			*NIRTypeHelpers::ActionToString(OutPlan.Steps[0].Action),
			*NIRTypeHelpers::ActionToString(OutPlan.Steps[1].Action),
			*NIRTypeHelpers::ActionToString(OutPlan.Steps[2].Action),
			*NIRTypeHelpers::ActionToString(OutPlan.Steps[3].Action));

		return true;
	}
}
#endif


// ==============================================================================
// UNIRBrainSubsystem Implementation
// ==============================================================================

#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
void UNIRBrainSubsystem::Initialize(FSubsystemCollectionBase& Collection)
{
	Super::Initialize(Collection);
	UE_LOG(LogNIRDecisionEngine, Log, TEXT("NIRBrainSubsystem initialized (Backend=NativeONNX, zero HTTP)."));

	if (InferenceBackend == ENIRInferenceBackend::NativeONNX)
	{
		PreloadNativeModelsAsync();
	}
}

void UNIRBrainSubsystem::Deinitialize()
{
	Super::Deinitialize();
}
#endif

void UNIRBrainSubsystem::PreloadNativeModelsAsync()
{
#if NIR_HAS_ORT_HEADER
	const FString NluRu = NLUModelPathRU;
	const FString VocabRu = NLUVocabPathRU;
	const FString NluEn = NLUModelPathEN;
	const FString VocabEn = NLUVocabPathEN;
	const FString Ddm = DDMModelPath;
	TWeakObjectPtr<UNIRBrainSubsystem> WeakThis(this);

	AsyncTask(ENamedThreads::AnyBackgroundThreadNormalTask, [WeakThis, NluRu, VocabRu, NluEn, VocabEn, Ddm]()
	{
		const bool bReady = NIRNativeONNX::EnsureInitialized(NluRu, VocabRu, NluEn, VocabEn, Ddm);
		AsyncTask(ENamedThreads::GameThread, [WeakThis, bReady]()
		{
			if (WeakThis.IsValid())
			{
				WeakThis->bNativeModelsReady = bReady;
				WeakThis->OnBrainReadyChanged.Broadcast(bReady);
			}
		});
	});
#else
	bNativeModelsReady = false;
#endif
}

void UNIRBrainSubsystem::ClassifySpeechLocalHeuristic(
	const FString& UtteranceText,
	ENPCIntent& OutIntent,
	ENPCSentiment& OutSentiment,
	float& OutConfidence,
	float& OutMargin
)
{
	const FString Lower = NIRTypeHelpers::ToLowerUnicode(UtteranceText);
	OutIntent = ENPCIntent::Lore;
	OutSentiment = ENPCSentiment::Neutral;
	OutConfidence = 0.86f;
	OutMargin = 0.65f;

	if (UNPCDecisionComponent::HasDirectViolenceWords(UtteranceText))
	{
		OutIntent = ENPCIntent::Threat;
		OutSentiment = ENPCSentiment::Aggressive;
		OutConfidence = 0.94f;
		OutMargin = 0.82f;
		return;
	}

	static const TCHAR* ThreatSoftKeywords[] = {
		TEXT("отдай"), TEXT("кошелек"), TEXT("кошелёк"), TEXT("ограблен"), TEXT("пожалеешь"),
		TEXT("убирайся"), TEXT("вали отсюда"), TEXT("пошел вон"), TEXT("пошёл вон"),
		TEXT("hand over"), TEXT("robbery"), TEXT("or else"), TEXT("get lost"), TEXT("threat")
	};
	for (const TCHAR* Kw : ThreatSoftKeywords)
	{
		if (Lower.Contains(Kw))
		{
			OutIntent = ENPCIntent::Threat;
			OutSentiment = ENPCSentiment::Aggressive;
			OutConfidence = 0.88f;
			OutMargin = 0.68f;
			return;
		}
	}

	static const TCHAR* InsultKeywords[] = {
		TEXT("идиот"), TEXT("дурак"), TEXT("тупой"), TEXT("тварь"), TEXT("урод"),
		TEXT("мерзавец"), TEXT("сволочь"), TEXT("трус"), TEXT("кретин"),
		TEXT("idiot"), TEXT("fool"), TEXT("stupid"), TEXT("coward"), TEXT("bastard")
	};
	for (const TCHAR* Kw : InsultKeywords)
	{
		if (Lower.Contains(Kw))
		{
			OutIntent = ENPCIntent::Other;
			OutSentiment = ENPCSentiment::Aggressive;
			OutConfidence = 0.87f;
			OutMargin = 0.62f;
			return;
		}
	}

	if (NIRTypeHelpers::IsIdentityQuestionUtterance(UtteranceText))
	{
		OutIntent = ENPCIntent::Lore;
		OutSentiment = ENPCSentiment::Neutral;
		OutConfidence = 0.90f;
		OutMargin = 0.74f;
		return;
	}

	if (NIRTypeHelpers::IsAttentionCallUtterance(UtteranceText))
	{
		OutIntent = ENPCIntent::Greeting;
		OutSentiment = ENPCSentiment::Neutral;
		OutConfidence = 0.90f;
		OutMargin = 0.74f;
		return;
	}

	static const TCHAR* TradeKeywords[] = {
		TEXT("товар"), TEXT("купить"), TEXT("продать"), TEXT("цена"), TEXT("скидк"),
		TEXT("золот"), TEXT("монет"), TEXT("серебр"), TEXT("торг"), TEXT("лавк"),
		TEXT("trade"), TEXT("buy"), TEXT("sell"), TEXT("price"), TEXT("cost"), TEXT("shop"), TEXT("wares")
	};
	for (const TCHAR* Kw : TradeKeywords)
	{
		if (Lower.Contains(Kw))
		{
			OutIntent = ENPCIntent::Trade;
			OutSentiment = ENPCSentiment::Neutral;
			OutConfidence = 0.91f;
			OutMargin = 0.75f;
			return;
		}
	}

	static const TCHAR* QuestKeywords[] = {
		TEXT("задани"), TEXT("квест"), TEXT("работа"), TEXT("поручени"), TEXT("помощь"),
		TEXT("помочь"), TEXT("найти"), TEXT("пропал"), TEXT("quest"), TEXT("job"), TEXT("task"), TEXT("help")
	};
	for (const TCHAR* Kw : QuestKeywords)
	{
		if (Lower.Contains(Kw))
		{
			OutIntent = ENPCIntent::Quest;
			OutSentiment = ENPCSentiment::Neutral;
			OutConfidence = 0.89f;
			OutMargin = 0.70f;
			return;
		}
	}

	static const TCHAR* FarewellKeywords[] = {
		TEXT("пока"), TEXT("до свидан"), TEXT("прощай"), TEXT("бывай"), TEXT("увидимся"),
		TEXT("bye"), TEXT("farewell"), TEXT("goodbye"), TEXT("see you")
	};
	for (const TCHAR* Kw : FarewellKeywords)
	{
		if (Lower.Contains(Kw))
		{
			OutIntent = ENPCIntent::Farewell;
			OutSentiment = ENPCSentiment::Friendly;
			OutConfidence = 0.92f;
			OutMargin = 0.78f;
			return;
		}
	}

	static const TCHAR* GratitudeKeywords[] = {
		TEXT("спасибо"), TEXT("благодар"), TEXT("выручил"), TEXT("признател"),
		TEXT("thanks"), TEXT("thank you"), TEXT("appreciate")
	};
	for (const TCHAR* Kw : GratitudeKeywords)
	{
		if (Lower.Contains(Kw))
		{
			OutIntent = ENPCIntent::Gratitude;
			OutSentiment = ENPCSentiment::Friendly;
			OutConfidence = 0.93f;
			OutMargin = 0.80f;
			return;
		}
	}

	static const TCHAR* GreetingKeywords[] = {
		TEXT("привет"), TEXT("здравств"), TEXT("добрый день"), TEXT("доброе утро"),
		TEXT("добрый вечер"), TEXT("здорово"), TEXT("салют"), TEXT("хай"),
		TEXT("hello"), TEXT("hi "), TEXT("greetings"), TEXT("good morning")
	};
	for (const TCHAR* Kw : GreetingKeywords)
	{
		if (Lower.Contains(Kw))
		{
			OutIntent = ENPCIntent::Greeting;
			OutSentiment = ENPCSentiment::Friendly;
			OutConfidence = 0.93f;
			OutMargin = 0.80f;
			return;
		}
	}

	static const TCHAR* OtherKeywords[] = {
		TEXT("стой"), TEXT("подожди"), TEXT("остановись"), TEXT("постой"), TEXT("слушай"),
		TEXT("извини"), TEXT("прости"), TEXT("stop"), TEXT("wait"), TEXT("sorry")
	};
	for (const TCHAR* Kw : OtherKeywords)
	{
		if (Lower.Contains(Kw))
		{
			OutIntent = ENPCIntent::Other;
			OutSentiment = (Lower.Contains(TEXT("извини")) || Lower.Contains(TEXT("прости")) || Lower.Contains(TEXT("sorry")))
				? ENPCSentiment::Friendly
				: ENPCSentiment::Neutral;
			OutConfidence = 0.88f;
			OutMargin = 0.65f;
			return;
		}
	}
}

void UNIRBrainSubsystem::RunLocalFallbackPrediction(
	const FString& UtteranceText,
	const FNPCGameState& GameState,
	FOnNIRBrainPredictionCompleted OnCompleted
)
{
	FString DropReason;
	if (UNPCDecisionComponent::ValidateSpeechPreGate(UtteranceText, DropReason))
	{
		FNPCPlan DropPlan;
		DropPlan.bIsDrop = true;
		DropPlan.DropReason = DropReason;
		DropPlan.SourceUtterance = UtteranceText;
		OnCompleted.ExecuteIfBound(true, DropPlan);
		return;
	}

	ENPCIntent Intent = ENPCIntent::Lore;
	ENPCSentiment Sentiment = ENPCSentiment::Neutral;
	float Conf = 0.86f;
	float Margin = 0.65f;
	ClassifySpeechLocalHeuristic(UtteranceText, Intent, Sentiment, Conf, Margin);

	const FNPCConditionVector Cond = FNPCConditionVector::Build(Intent, Sentiment, GameState);

#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
	FOnDiffusionPlanCompleted WorkerCb;
	WorkerCb.BindLambda([UtteranceText, Margin, OnCompleted](const FNPCPlan& GeneratedPlan)
	{
		FNPCPlan FinalPlan = GeneratedPlan;
		FinalPlan.SourceUtterance = UtteranceText;
		FinalPlan.ConfidenceMargin = Margin;
		OnCompleted.ExecuteIfBound(true, FinalPlan);
	});

	(new FAutoDeleteAsyncTask<FNPCDiffusionWorker>(
		Cond,
		GameState,
		Conf,
		Intent,
		Sentiment,
		TEXT(""),
		WorkerCb
	))->StartBackgroundTask();
#else
	FNPCPlan MockPlan = UNPCTransitionValidator::BuildSafeFallback(GameState);
	MockPlan.bIsFallback = false;
	MockPlan.DetectedIntent = Intent;
	MockPlan.DetectedSentiment = Sentiment;
	MockPlan.NLUConfidence = Conf;
	MockPlan.ConfidenceMargin = Margin;
	MockPlan.SourceUtterance = UtteranceText;
	MockPlan = UNPCTransitionValidator::ValidateAndMaskPlan(MockPlan, GameState, 0.45f);
	OnCompleted.ExecuteIfBound(true, MockPlan);
#endif
}

void UNIRBrainSubsystem::RequestPrediction(
	const FString& UtteranceText,
	const FString& NPCName,
	const FNPCGameState& GameState,
	FOnNIRBrainPredictionCompleted OnCompleted
)
{
	if (InferenceBackend != ENIRInferenceBackend::NativeONNX)
	{
		RunLocalFallbackPrediction(UtteranceText, GameState, OnCompleted);
		return;
	}

#if NIR_HAS_ORT_HEADER
	const FString NluRu = NLUModelPathRU;
	const FString VocabRu = NLUVocabPathRU;
	const FString NluEn = NLUModelPathEN;
	const FString VocabEn = NLUVocabPathEN;
	const FString Ddm = DDMModelPath;
	const bool bAllowFallback = bFallbackToHeuristicOnMissingModels;
	const float DropConfThresh = DropConfidenceThreshold;
	const float DropMarginThresh = DropMarginThreshold;
	TWeakObjectPtr<UNIRBrainSubsystem> WeakThis(this);

	AsyncTask(ENamedThreads::AnyBackgroundThreadNormalTask,
		[WeakThis, UtteranceText, NPCName, GameState, OnCompleted, NluRu, VocabRu, NluEn, VocabEn, Ddm, bAllowFallback, DropConfThresh, DropMarginThresh]()
		{
			FNPCPlan NativePlan;
			float LatencyMs = 0.0f;
			bool bNativeOk = false;

			if (NIRNativeONNX::EnsureInitialized(NluRu, VocabRu, NluEn, VocabEn, Ddm))
			{
				bNativeOk = NIRNativeONNX::RunNativePipeline(UtteranceText, NPCName, GameState, DropConfThresh, DropMarginThresh, NativePlan, LatencyMs);
			}

			AsyncTask(ENamedThreads::GameThread,
				[WeakThis, bNativeOk, NativePlan, LatencyMs, UtteranceText, GameState, OnCompleted, bAllowFallback]()
				{
					if (!WeakThis.IsValid())
					{
						return;
					}

					if (bNativeOk)
					{
						WeakThis->bNativeModelsReady = true;
						WeakThis->LastInferenceLatencyMs = LatencyMs;
						OnCompleted.ExecuteIfBound(true, NativePlan);
					}
					else if (bAllowFallback)
					{
						UE_LOG(LogNIRDecisionEngine, Warning, TEXT("NIRBrainSubsystem: Native ONNX unavailable; using offline heuristic fallback."));
						WeakThis->RunLocalFallbackPrediction(UtteranceText, GameState, OnCompleted);
					}
					else
					{
						FNPCPlan EmptyPlan;
						OnCompleted.ExecuteIfBound(false, EmptyPlan);
					}
				}
			);
		}
	);
#else
	RunLocalFallbackPrediction(UtteranceText, GameState, OnCompleted);
#endif
}
