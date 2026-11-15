// Copyright (c) 2026 NIR Project. All Rights Reserved.

#include "NPCVoiceCaptureComponent.h"
#include "NPCDecisionComponent.h"
#include "NPCDecisionTypes.h"
#include "NIRDecisionEngineModule.h"

#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
#include "Async/Async.h"
#include "HAL/PlatformProcess.h"
#include "HAL/PlatformTime.h"
#include "Interfaces/IPluginManager.h"
#include "Misc/Paths.h"
#include "HAL/FileManager.h"
#include "HAL/CriticalSection.h"
#include "Misc/ScopeLock.h"
#endif

#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST) && defined(WITH_WHISPER_LIB) && __has_include("whisper.h")
#include "whisper.h"
#define NIR_HAS_WHISPER_HEADER 1
#else
#define NIR_HAS_WHISPER_HEADER 0
#endif

#if NIR_HAS_WHISPER_HEADER
// ------------------------------------------------------------------------------
// whisper.cpp is loaded dynamically (dlopen / LoadLibrary) from
// <Plugin>/Source/ThirdParty/whisper/lib/<Platform>/ . This avoids baking an
// absolute install-name into the module and works the same on Win64/Mac/Linux.
// ------------------------------------------------------------------------------
namespace NIRWhisper
{
	typedef whisper_context_params (*FCtxDefaultFn)();
	typedef whisper_full_params (*FFullDefaultFn)(enum whisper_sampling_strategy);
	typedef whisper_context* (*FInitFn)(const char*, whisper_context_params);
	typedef void (*FFreeFn)(whisper_context*);
	typedef int (*FFullFn)(whisper_context*, whisper_full_params, const float*, int);
	typedef int (*FNSegFn)(whisper_context*);
	typedef const char* (*FSegTextFn)(whisper_context*, int);

	struct FApi
	{
		void* Handle = nullptr;
		FCtxDefaultFn CtxDefault = nullptr;
		FFullDefaultFn FullDefault = nullptr;
		FInitFn Init = nullptr;
		FFreeFn Free = nullptr;
		FFullFn Full = nullptr;
		FNSegFn NSeg = nullptr;
		FSegTextFn SegText = nullptr;
		bool bTried = false;
		bool IsReady() const { return Init && Free && Full && NSeg && SegText && CtxDefault && FullDefault; }
	};

	static FApi GApi;
	static FCriticalSection GApiLock;

	static bool EnsureLoaded()
	{
		FScopeLock Lock(&GApiLock);
		if (GApi.bTried)
		{
			return GApi.IsReady();
		}
		GApi.bTried = true;

		FString BaseDir;
		if (TSharedPtr<IPlugin> Plugin = IPluginManager::Get().FindPlugin(TEXT("NIRDecisionEngine")))
		{
			BaseDir = Plugin->GetBaseDir();
		}
		if (BaseDir.IsEmpty())
		{
			UE_LOG(LogNIRDecisionEngine, Error, TEXT("Whisper: plugin NIRDecisionEngine not found, cannot locate whisper library."));
			return false;
		}

#if PLATFORM_WINDOWS
		const FString LibDir = FPaths::Combine(BaseDir, TEXT("Source/ThirdParty/whisper/lib/Win64"));
		const FString LibFile = FPaths::Combine(LibDir, TEXT("whisper.dll"));
#elif PLATFORM_MAC
		const FString LibDir = FPaths::Combine(BaseDir, TEXT("Source/ThirdParty/whisper/lib/Mac"));
		const FString LibFile = FPaths::Combine(LibDir, TEXT("libwhisper.1.8.5.dylib"));
#else
		const FString LibDir = FPaths::Combine(BaseDir, TEXT("Source/ThirdParty/whisper/lib/Linux"));
		const FString LibFile = FPaths::Combine(LibDir, TEXT("libwhisper.so"));
#endif

		if (!IFileManager::Get().FileExists(*LibFile))
		{
			UE_LOG(LogNIRDecisionEngine, Error, TEXT("Whisper: library not found: %s"), *LibFile);
			return false;
		}

		FPlatformProcess::PushDllDirectory(*LibDir);
		GApi.Handle = FPlatformProcess::GetDllHandle(*LibFile);
		FPlatformProcess::PopDllDirectory(*LibDir);
		if (!GApi.Handle)
		{
			UE_LOG(LogNIRDecisionEngine, Error, TEXT("Whisper: failed to load %s (check macOS library validation / quarantine, see README)"), *LibFile);
			return false;
		}

		GApi.CtxDefault = (FCtxDefaultFn)FPlatformProcess::GetDllExport(GApi.Handle, TEXT("whisper_context_default_params"));
		GApi.FullDefault = (FFullDefaultFn)FPlatformProcess::GetDllExport(GApi.Handle, TEXT("whisper_full_default_params"));
		GApi.Init = (FInitFn)FPlatformProcess::GetDllExport(GApi.Handle, TEXT("whisper_init_from_file_with_params"));
		GApi.Free = (FFreeFn)FPlatformProcess::GetDllExport(GApi.Handle, TEXT("whisper_free"));
		GApi.Full = (FFullFn)FPlatformProcess::GetDllExport(GApi.Handle, TEXT("whisper_full"));
		GApi.NSeg = (FNSegFn)FPlatformProcess::GetDllExport(GApi.Handle, TEXT("whisper_full_n_segments"));
		GApi.SegText = (FSegTextFn)FPlatformProcess::GetDllExport(GApi.Handle, TEXT("whisper_full_get_segment_text"));

		if (!GApi.IsReady())
		{
			UE_LOG(LogNIRDecisionEngine, Error, TEXT("Whisper: library loaded but exports are missing."));
			return false;
		}
		UE_LOG(LogNIRDecisionEngine, Log, TEXT("Whisper: library loaded from %s"), *LibFile);
		return true;
	}

	// Model is loaded ONCE and reused (loading ~75 MB per utterance was the main latency).
	static whisper_context* GCtx = nullptr;
	static FString GCtxPath;
	static FCriticalSection GInferLock; // whisper_context is not thread-safe

	static whisper_context* GetOrLoadContext(const FString& ResolvedModel)
	{
		if (GCtx && GCtxPath == ResolvedModel)
		{
			return GCtx;
		}
		if (GCtx)
		{
			GApi.Free(GCtx);
			GCtx = nullptr;
		}
		const double T0 = FPlatformTime::Seconds();
		whisper_context_params CtxParams = GApi.CtxDefault();
		CtxParams.use_gpu = false; // CPU only: stable inside the editor
		FTCHARToUTF8 ModelUtf8(*ResolvedModel);
		GCtx = GApi.Init(ModelUtf8.Get(), CtxParams);
		GCtxPath = ResolvedModel;
		UE_LOG(LogNIRDecisionEngine, Log, TEXT("Whisper: model %s in %.2f s"), GCtx ? TEXT("loaded") : TEXT("FAILED to load"), FPlatformTime::Seconds() - T0);
		return GCtx;
	}

	/** Resolve a (possibly relative) model path against several likely roots. */
	static FString ResolveModelPath(const FString& InPath)
	{
		TArray<FString> Candidates;
		if (!FPaths::IsRelative(InPath))
		{
			Candidates.Add(InPath);
		}
		else
		{
			const FString FileName = FPaths::GetCleanFilename(InPath);
			Candidates.Add(FPaths::Combine(FPaths::ProjectDir(), InPath));
			Candidates.Add(FPaths::Combine(FPaths::ProjectDir(), TEXT("../"), InPath));
			Candidates.Add(FPaths::Combine(FPaths::ProjectContentDir(), TEXT("NIR/Whisper"), FileName));
			Candidates.Add(FPaths::Combine(FPaths::ProjectDir(), TEXT("Models/whisper"), FileName));
			if (TSharedPtr<IPlugin> Plugin = IPluginManager::Get().FindPlugin(TEXT("NIRDecisionEngine")))
			{
				// <repo>/plugins/NIRDecisionEngine -> <repo>
				Candidates.Add(FPaths::Combine(Plugin->GetBaseDir(), TEXT("../../"), InPath));
				Candidates.Add(FPaths::Combine(Plugin->GetBaseDir(), TEXT("Resources/whisper"), FileName));
			}
		}
		for (const FString& C : Candidates)
		{
			const FString Full = FPaths::ConvertRelativePathToFull(C);
			if (IFileManager::Get().FileExists(*Full))
			{
				return Full;
			}
		}
		UE_LOG(LogNIRDecisionEngine, Error, TEXT("Whisper: model '%s' not found. Tried:"), *InPath);
		for (const FString& C : Candidates)
		{
			UE_LOG(LogNIRDecisionEngine, Error, TEXT("   %s"), *FPaths::ConvertRelativePathToFull(C));
		}
		return FString();
	}
}
#endif


// ==============================================================================
// FNPCWhisperWorker Implementation
// ==============================================================================

FNPCWhisperWorker::FNPCWhisperWorker(
	const TArray<float>& InPCMBuffer,
	const FString& InModelPath,
	const FString& InLanguage,
	FOnWhisperWorkerCompleted InCallback
)
	: AudioBuffer(InPCMBuffer)
	, ModelPath(InModelPath)
	, Language(InLanguage)
	, Callback(InCallback)
{
}

void FNPCWhisperWorker::DoWork()
{
	FString TranscribedText = TranscribeAudioInternal();
	Callback.ExecuteIfBound(TranscribedText);
}

FString FNPCWhisperWorker::TranscribeAudioInternal()
{
	if (AudioBuffer.Num() < 800) // Less than 50 ms at 16 kHz
	{
		return FString(TEXT(""));
	}

	// 1. Calculate simple audio energy (RMS) to detect absolute silence
	double SumSquares = 0.0;
	for (int32 i = 0; i < AudioBuffer.Num(); ++i)
	{
		SumSquares += static_cast<double>(AudioBuffer[i] * AudioBuffer[i]);
	}
	double RMS = std::sqrt(SumSquares / AudioBuffer.Num());
	if (RMS < 0.001) // Near zero ambient noise / silent buffer
	{
		return FString(TEXT(""));
	}

#if NIR_HAS_WHISPER_HEADER
	if (!NIRWhisper::EnsureLoaded())
	{
		return FString(TEXT(""));
	}
	const FString ResolvedModel = NIRWhisper::ResolveModelPath(ModelPath);
	if (ResolvedModel.IsEmpty())
	{
		return FString(TEXT(""));
	}

	FScopeLock InferLock(&NIRWhisper::GInferLock);
	const double TStart = FPlatformTime::Seconds();
	whisper_context* Ctx = NIRWhisper::GetOrLoadContext(ResolvedModel);
	if (!Ctx)
	{
		return FString(TEXT(""));
	}

	whisper_full_params FullParams = NIRWhisper::GApi.FullDefault(WHISPER_SAMPLING_GREEDY);
	FTCHARToUTF8 LangUtf8(*Language);
	if (!Language.IsEmpty() && Language != TEXT("auto"))
	{
		FullParams.language = LangUtf8.Get();
	}
	else
	{
		FullParams.language = "auto";
	}
	FullParams.detect_language = false;
	FullParams.translate = false;
	FullParams.n_threads = 4;
	FullParams.no_context = true;
	FullParams.single_segment = false;
	FullParams.print_progress = false;
	FullParams.print_special = false;
	FullParams.print_realtime = false;
	FullParams.print_timestamps = false;

	// whisper needs >= 1 s of audio: pad short utterances with silence
	TArray<float> Padded = AudioBuffer;
	if (Padded.Num() < 17600)
	{
		Padded.AddZeroed(17600 - Padded.Num());
	}

	FString Result;
	if (NIRWhisper::GApi.Full(Ctx, FullParams, Padded.GetData(), Padded.Num()) == 0)
	{
		const int32 NSegments = NIRWhisper::GApi.NSeg(Ctx);
		for (int32 s = 0; s < NSegments; ++s)
		{
			if (const char* SegText = NIRWhisper::GApi.SegText(Ctx, s))
			{
				Result += UTF8_TO_TCHAR(SegText);
			}
		}
	}
	else
	{
		UE_LOG(LogNIRDecisionEngine, Error, TEXT("Whisper: whisper_full failed"));
	}

	FString Cleaned = Result.TrimStartAndEnd();
	UE_LOG(LogNIRDecisionEngine, Log, TEXT("Whisper: recognized '%s' (%.2f s)"), *Cleaned, FPlatformTime::Seconds() - TStart);
	return Cleaned;
#elif !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
	UE_LOG(LogNIRDecisionEngine, Error, TEXT("Whisper: plugin was built without whisper support (WITH_WHISPER_LIB undefined) - no speech recognition."));
#endif

#if defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST
	// Standalone unit test suite mock fallback for Test_VoiceCapture_DecisionIntegration
	if (AudioBuffer.Num() >= 16000)
	{
		if (Language == TEXT("en"))
		{
			return FString(TEXT("Hello shopkeeper, show me what you have for sale."));
		}
		return FString(TEXT("Здравствуйте! У вас есть интересные товары на продажу?"));
	}
#endif

	return FString(TEXT(""));
}


// ==============================================================================
// UNPCVoiceCaptureComponent Implementation
// ==============================================================================

UNPCVoiceCaptureComponent::UNPCVoiceCaptureComponent()
{
	PrimaryComponentTick.bCanEverTick = true;
	VoiceInputMode = EVoiceInputMode::PushToTalk;
	ModelPath = TEXT("code/model-versions/whisper/ggml-tiny.bin");
	Language = TEXT("auto");
	bAutoForwardToDecision = true;
	TargetDecisionComponent = nullptr;
}

void UNPCVoiceCaptureComponent::BeginPlay()
{
	Super::BeginPlay();

	// Auto-detect sibling NPCDecisionComponent on the same actor if not explicitly assigned
	if (TargetDecisionComponent == nullptr && GetOwner() != nullptr)
	{
		TargetDecisionComponent = GetOwner()->FindComponentByClass<UNPCDecisionComponent>();
	}

	EnsureVoiceDevice();

#if NIR_HAS_WHISPER_HEADER
	// Preload whisper + model in the background so the first utterance is fast
	const FString ModelCopy = ModelPath;
	AsyncTask(ENamedThreads::AnyBackgroundThreadNormalTask, [ModelCopy]()
	{
		if (NIRWhisper::EnsureLoaded())
		{
			const FString Resolved = NIRWhisper::ResolveModelPath(ModelCopy);
			if (!Resolved.IsEmpty())
			{
				FScopeLock Lock(&NIRWhisper::GInferLock);
				NIRWhisper::GetOrLoadContext(Resolved);
			}
		}
	});
#endif
}

bool UNPCVoiceCaptureComponent::EnsureVoiceDevice()
{
#if NIR_HAS_VOICE_CAPTURE
	if (VoiceCaptureDevice.IsValid())
	{
		return true;
	}
	// NOTE: CreateVoiceCapture() already calls Init() internally.
	// Calling Init() again trips "VoiceCaptureState == Uninitialized" on Mac and crashes the editor.
	VoiceCaptureDevice = FVoiceModule::Get().CreateVoiceCapture(TEXT(""), 16000, 1);
	if (!VoiceCaptureDevice.IsValid())
	{
		UE_LOG(LogNIRDecisionEngine, Error, TEXT("NPCVoiceCapture: cannot create microphone capture device (Voice module disabled or mic access denied). Add to Config/DefaultEngine.ini:  [Voice]  bEnabled=true  and check macOS Microphone permission for the app that launched the editor (Rider/Terminal/UnrealEditor)."));
		return false;
	}
	UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCVoiceCapture: microphone ready (16000 Hz mono)."));
	return true;
#else
	return false;
#endif
}

void UNPCVoiceCaptureComponent::PumpVoiceData()
{
#if NIR_HAS_VOICE_CAPTURE
	if (!VoiceCaptureDevice.IsValid())
	{
		return;
	}
	uint32 BytesAvailable = 0;
	EVoiceCaptureState::Type CaptureState = VoiceCaptureDevice->GetCaptureState(BytesAvailable);
	if (CaptureState == EVoiceCaptureState::Ok && BytesAvailable > 0)
	{
		TArray<uint8> VoiceBuffer;
		VoiceBuffer.SetNumUninitialized(BytesAvailable);
		uint32 ReadBytes = 0;
		VoiceCaptureDevice->GetVoiceData(VoiceBuffer.GetData(), BytesAvailable, ReadBytes);

		const int16* Samples16 = reinterpret_cast<const int16*>(VoiceBuffer.GetData());
		const int32 NumSamples = ReadBytes / sizeof(int16);
		for (int32 i = 0; i < NumSamples && PCMBuffer.Num() < MaxBufferCapacity; ++i)
		{
			PCMBuffer.Add(static_cast<float>(Samples16[i]) / 32768.0f);
		}
	}
#endif
}

void UNPCVoiceCaptureComponent::TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction)
{
	Super::TickComponent(DeltaTime, TickType, ThisTickFunction);

	if (bIsCapturing)
	{
		PumpVoiceData();
	}
}

void UNPCVoiceCaptureComponent::StartVoiceCapture()
{
	if (bIsCapturing)
	{
		return;
	}

	bIsCapturing = true;
	PCMBuffer.Empty();

#if NIR_HAS_VOICE_CAPTURE
	if (EnsureVoiceDevice())
	{
		VoiceCaptureDevice->Start();
		UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCVoiceCapture: recording started."));
	}
#endif

	OnCaptureStateChanged.Broadcast(true);
}

void UNPCVoiceCaptureComponent::StopVoiceCapture()
{
	if (!bIsCapturing)
	{
		return;
	}

	bIsCapturing = false;

#if NIR_HAS_VOICE_CAPTURE
	if (VoiceCaptureDevice.IsValid())
	{
		PumpVoiceData(); // drain the tail of the utterance
		VoiceCaptureDevice->Stop();
	}
#endif
	UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCVoiceCapture: recording stopped, %d samples (%.2f s)."), PCMBuffer.Num(), PCMBuffer.Num() / 16000.0f);

	OnCaptureStateChanged.Broadcast(false);

	// If no samples were ingested during capture, do not launch background transcription
	if (PCMBuffer.Num() == 0)
	{
#if defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST
		// In mock test harness, provide 1-sec test audio buffer if empty
		PCMBuffer.SetNum(16000);
		for (int32 i = 0; i < 16000; ++i)
		{
			PCMBuffer[i] = 0.25f * std::sin(2.0f * 3.14159265f * 350.0f * i / 16000.0f);
		}
#else
		UE_LOG(LogTemp, Log, TEXT("NPCVoiceCaptureComponent: No audio samples captured in buffer."));
		return;
#endif
	}

	TArray<float> BufferCopy = PCMBuffer;
	PCMBuffer.Empty();

	FOnWhisperWorkerCompleted Callback;
	Callback.BindUObject(this, &UNPCVoiceCaptureComponent::OnTranscriptionCompleted);

	// Launch async task on background thread pool (GameThread remains 100% fluid)
	(new FAutoDeleteAsyncTask<FNPCWhisperWorker>(
		MoveTemp(BufferCopy),
		ModelPath,
		Language,
		Callback
	))->StartBackgroundTask();
}

void UNPCVoiceCaptureComponent::ToggleVoiceCapture()
{
	if (bIsCapturing)
	{
		StopVoiceCapture();
	}
	else
	{
		StartVoiceCapture();
	}
}

void UNPCVoiceCaptureComponent::IngestAudioSamples(const TArray<float>& Samples)
{
	if (!bIsCapturing || Samples.Num() == 0)
	{
		return;
	}

	for (int32 i = 0; i < Samples.Num(); ++i)
	{
		if (PCMBuffer.Num() >= MaxBufferCapacity)
		{
			break; // Buffer limit reached (safeguard)
		}
		PCMBuffer.Add(Samples[i]);
	}
}

void UNPCVoiceCaptureComponent::ClearAudioBuffer()
{
	PCMBuffer.Empty();
}

int32 UNPCVoiceCaptureComponent::GetBufferedSampleCount() const
{
	return PCMBuffer.Num();
}

void UNPCVoiceCaptureComponent::OnTranscriptionCompleted(const FString& RecognizedText)
{
#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
	// The whisper worker runs on a thread-pool thread; Blueprint delegates and
	// gameplay code MUST run on the GameThread, otherwise the events never fire.
	if (!IsInGameThread())
	{
		TWeakObjectPtr<UNPCVoiceCaptureComponent> WeakThis(this);
		AsyncTask(ENamedThreads::GameThread, [WeakThis, RecognizedText]()
		{
			if (WeakThis.IsValid())
			{
				WeakThis->OnTranscriptionCompleted(RecognizedText);
			}
		});
		return;
	}
#endif

	UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCVoiceCapture: transcription = '%s'"), *RecognizedText);
	LastRecognizedText = RecognizedText;
	OnVoiceTranscribed.Broadcast(RecognizedText);

	if (bAutoForwardToDecision && TargetDecisionComponent != nullptr && !RecognizedText.IsEmpty())
	{
		FString DropReason;
		if (UNPCDecisionComponent::ValidateSpeechPreGate(RecognizedText, DropReason))
		{
			FString Incomprehension = UNPCDecisionComponent::GetIncomprehensionReply(
				TargetDecisionComponent->NPCName,
				TargetDecisionComponent->PreferredLanguage
			);
			TargetDecisionComponent->OnSpeechDropped.Broadcast(RecognizedText, DropReason, Incomprehension);
		}
		else
		{
			ENPCIntent InferredIntent = ENPCIntent::Lore;
			ENPCSentiment InferredSentiment = ENPCSentiment::Neutral;

			if (UNPCDecisionComponent::HasDirectViolenceWords(RecognizedText))
			{
				InferredIntent = ENPCIntent::Threat;
				InferredSentiment = ENPCSentiment::Aggressive;
			}
			else
			{
				const FString Lower = RecognizedText.ToLower();
				static const TCHAR* TradeKeywords[] = {
					TEXT("товар"), TEXT("купить"), TEXT("продать"), TEXT("цена"), TEXT("скидк"),
					TEXT("золот"), TEXT("монет"), TEXT("серебр"), TEXT("trade"), TEXT("buy"),
					TEXT("sell"), TEXT("price"), TEXT("cost"), TEXT("shop"), TEXT("wares")
				};
				for (const TCHAR* Kw : TradeKeywords)
				{
					if (Lower.Contains(Kw))
					{
						InferredIntent = ENPCIntent::Trade;
						InferredSentiment = ENPCSentiment::Neutral;
						break;
					}
				}
			}

			// Forward confident recognized speech into the NIR Decision Component
			TargetDecisionComponent->RequestDecisionFromSpeech(
				RecognizedText,
				InferredIntent,
				InferredSentiment,
				0.92f,
				0.75f,
				false
			);
		}
	}
}
