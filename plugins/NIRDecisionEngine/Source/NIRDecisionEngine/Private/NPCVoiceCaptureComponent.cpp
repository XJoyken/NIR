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

namespace
{
	static inline bool IsLatinLetter(TCHAR Ch)
	{
		return (Ch >= TEXT('a') && Ch <= TEXT('z')) || (Ch >= TEXT('A') && Ch <= TEXT('Z'));
	}

	static inline bool IsCyrillicLetter(TCHAR Ch)
	{
		return (Ch >= 0x0400 && Ch <= 0x04FF);
	}

	static inline bool IsForeignScriptChar(TCHAR Ch)
	{
		const uint32 Code = static_cast<uint32>(Ch);
		// Arabic, Hebrew, Devanagari, Thai, CJK, Hiragana, Katakana, Hangul
		if ((Code >= 0x0590 && Code <= 0x06FF) ||
			(Code >= 0x0900 && Code <= 0x0E7F) ||
			(Code >= 0x3040 && Code <= 0x9FFF) ||
			(Code >= 0xAC00 && Code <= 0xD7AF))
		{
			return true;
		}
		return false;
	}

	static inline bool IsPunctuationEdgeChar(TCHAR Ch)
	{
		return (Ch == TEXT('.') || Ch == TEXT(',') || Ch == TEXT('!') || Ch == TEXT('?') ||
			Ch == TEXT(';') || Ch == TEXT(':') || Ch == TEXT('-') || Ch == TEXT('"') ||
			Ch == TEXT('\'') || Ch == 0x2026 || Ch == 0x2014 || Ch == 0x2013 ||
			Ch == 0x00AB || Ch == 0x00BB || Ch == 0x201C || Ch == 0x201D || Ch == 0x2019);
	}

	static FString StripEdgePunctuation(const FString& Word)
	{
		int32 Start = 0;
		int32 End = Word.Len() - 1;
		while (Start <= End && (FChar::IsWhitespace(Word[Start]) || IsPunctuationEdgeChar(Word[Start])))
		{
			Start++;
		}
		while (End >= Start && (FChar::IsWhitespace(Word[End]) || IsPunctuationEdgeChar(Word[End])))
		{
			End--;
		}
		if (Start > End)
		{
			return FString();
		}
		FString Out;
		for (int32 i = Start; i <= End; ++i)
		{
			Out.AppendChar(Word[i]);
		}
		return Out;
	}

	static FString StripBracketedAnnotations(const FString& InText)
	{
		FString Out;
		int32 SquareDepth = 0;
		int32 ParenDepth = 0;
		int32 CjkBracketDepth = 0;
		bool bInMusicNotes = false;

		for (int32 i = 0; i < InText.Len(); ++i)
		{
			const TCHAR Ch = InText[i];
			if (Ch == TEXT('[')) { SquareDepth++; continue; }
			if (Ch == TEXT(']')) { if (SquareDepth > 0) SquareDepth--; continue; }
			if (Ch == TEXT('(')) { ParenDepth++; continue; }
			if (Ch == TEXT(')')) { if (ParenDepth > 0) ParenDepth--; continue; }
			if (Ch == 0x3010) { CjkBracketDepth++; continue; } // 【
			if (Ch == 0x3011) { if (CjkBracketDepth > 0) CjkBracketDepth--; continue; } // 】
			if (Ch == 0x266A || Ch == 0x266B) { bInMusicNotes = !bInMusicNotes; continue; } // ♪ ♫

			if (SquareDepth == 0 && ParenDepth == 0 && CjkBracketDepth == 0 && !bInMusicNotes)
			{
				Out.AppendChar(Ch);
			}
		}

		// Collapse consecutive spaces
		FString Collapsed;
		bool bPrevSpace = false;
		const FString Trimmed = Out.TrimStartAndEnd();
		for (int32 i = 0; i < Trimmed.Len(); ++i)
		{
			const TCHAR Ch = Trimmed[i];
			if (FChar::IsWhitespace(Ch))
			{
				if (!bPrevSpace)
				{
					Collapsed.AppendChar(TEXT(' '));
					bPrevSpace = true;
				}
			}
			else
			{
				Collapsed.AppendChar(Ch);
				bPrevSpace = false;
			}
		}
		return Collapsed.TrimStartAndEnd();
	}
}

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

	// Phase 1 anti-hallucination probability & VAD exports (whisper.cpp 1.8.5+)
	typedef float (*FSegNoSpeechProbFn)(whisper_context*, int);
	typedef int (*FNTokensFn)(whisper_context*, int);
	typedef whisper_token (*FTokenIdFn)(whisper_context*, int, int);
	typedef float (*FTokenPFn)(whisper_context*, int, int);
	typedef whisper_token (*FTokenEotFn)(whisper_context*);
	typedef whisper_vad_params (*FVadDefaultFn)();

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

		// Optional Phase 1 exports
		FSegNoSpeechProbFn SegNoSpeechProb = nullptr;
		FNTokensFn NTokens = nullptr;
		FTokenIdFn TokenId = nullptr;
		FTokenPFn TokenP = nullptr;
		FTokenEotFn TokenEot = nullptr;
		FVadDefaultFn VadDefault = nullptr;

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

		// Optional Phase 1 confidence & VAD exports
		GApi.SegNoSpeechProb = (FSegNoSpeechProbFn)FPlatformProcess::GetDllExport(GApi.Handle, TEXT("whisper_full_get_segment_no_speech_prob"));
		GApi.NTokens = (FNTokensFn)FPlatformProcess::GetDllExport(GApi.Handle, TEXT("whisper_full_n_tokens"));
		GApi.TokenId = (FTokenIdFn)FPlatformProcess::GetDllExport(GApi.Handle, TEXT("whisper_full_get_token_id"));
		GApi.TokenP = (FTokenPFn)FPlatformProcess::GetDllExport(GApi.Handle, TEXT("whisper_full_get_token_p"));
		GApi.TokenEot = (FTokenEotFn)FPlatformProcess::GetDllExport(GApi.Handle, TEXT("whisper_token_eot"));
		GApi.VadDefault = (FVadDefaultFn)FPlatformProcess::GetDllExport(GApi.Handle, TEXT("whisper_vad_default_params"));

		if (!GApi.IsReady())
		{
			UE_LOG(LogNIRDecisionEngine, Error, TEXT("Whisper: library loaded but exports are missing."));
			return false;
		}
		UE_LOG(LogNIRDecisionEngine, Log, TEXT("Whisper: library loaded from %s (ProbAPI=%s, SileroVAD=%s)"),
			*LibFile,
			(GApi.SegNoSpeechProb && GApi.TokenP) ? TEXT("YES") : TEXT("NO"),
			GApi.VadDefault ? TEXT("YES") : TEXT("NO"));
		return true;
	}

	// Model is loaded ONCE and reused (loading ~75-148 MB per utterance was the main latency).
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
		UE_LOG(LogNIRDecisionEngine, Log, TEXT("Whisper: model '%s' %s in %.2f s"),
			*ResolvedModel, GCtx ? TEXT("loaded") : TEXT("FAILED to load"), FPlatformTime::Seconds() - T0);
		return GCtx;
	}

	/** Resolve a (possibly relative) model path against several likely roots. */
	static FString ResolveModelPath(const FString& InPath, bool bLogErrorOnMissing = true)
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
		if (bLogErrorOnMissing)
		{
			UE_LOG(LogNIRDecisionEngine, Error, TEXT("Whisper: model '%s' not found. Tried:"), *InPath);
			for (const FString& C : Candidates)
			{
				UE_LOG(LogNIRDecisionEngine, Error, TEXT("   %s"), *FPaths::ConvertRelativePathToFull(C));
			}
		}
		return FString();
	}
}
#endif


// ==============================================================================
// Layer 1 & Layer 5 Static Anti-Hallucination Helpers
// ==============================================================================

bool UNPCVoiceCaptureComponent::AnalyzeAndTrimSpeechAudio(
	const TArray<float>& InPCM,
	TArray<float>& OutTrimmedPCM,
	float& OutActiveRMS,
	FString& OutRejectReason,
	float InMinSpeechRMS,
	float InMinActiveSeconds,
	float InEdgeTrimSeconds,
	float InMinZCR,
	float InMaxZCR
)
{
	OutTrimmedPCM.Empty();
	OutActiveRMS = 0.0f;
	OutRejectReason = FString();

	constexpr int32 SampleRate = 16000;
	constexpr int32 FrameSamples = 320; // 20 ms at 16 kHz

	if (InPCM.Num() < FrameSamples * 3) // < 60 ms
	{
		OutRejectReason = TEXT("Запись слишком короткая (< 60 мс)");
		return false;
	}

	// 1. Trim mechanical PTT key click from start & end when buffer has enough headroom
	int32 EdgeSamples = FMath::Max(0, FMath::RoundToInt(InEdgeTrimSeconds * SampleRate));
	int32 SliceStart = 0;
	int32 SliceEnd = InPCM.Num();
	if (EdgeSamples > 0 && InPCM.Num() > (EdgeSamples * 2 + FrameSamples * 10))
	{
		SliceStart = EdgeSamples;
		SliceEnd = InPCM.Num() - EdgeSamples;
	}

	const int32 SliceLen = SliceEnd - SliceStart;
	if (SliceLen < FrameSamples)
	{
		OutRejectReason = TEXT("Слишком короткий аудиофрагмент после обрезки краёв");
		return false;
	}

	// 2. Remove DC offset so microphone bias does not inflate RMS
	double Sum = 0.0;
	for (int32 i = SliceStart; i < SliceEnd; ++i)
	{
		Sum += static_cast<double>(InPCM[i]);
	}
	const float Mean = static_cast<float>(Sum / SliceLen);

	TArray<float> CleanSlice;
	CleanSlice.SetNum(SliceLen);
	for (int32 i = 0; i < SliceLen; ++i)
	{
		CleanSlice[i] = InPCM[SliceStart + i] - Mean;
	}

	// 3. Frame-level Energy + ZCR Voice Activity Detection (20 ms windows)
	const int32 NumFrames = SliceLen / FrameSamples;
	int32 ActiveFrames = 0;
	int32 LoudFrames = 0;
	int32 HighZCRLoudFrames = 0;
	int32 LowZCRLoudFrames = 0;
	int32 FirstActiveFrame = -1;
	int32 LastActiveFrame = -1;
	double ActiveSumSquares = 0.0;
	int32 ActiveSampleCount = 0;

	for (int32 f = 0; f < NumFrames; ++f)
	{
		const int32 Base = f * FrameSamples;
		double FrameSumSq = 0.0;
		int32 ZeroCrossings = 0;

		float Prev = CleanSlice[Base];
		FrameSumSq += static_cast<double>(Prev) * static_cast<double>(Prev);

		for (int32 j = 1; j < FrameSamples; ++j)
		{
			const float Cur = CleanSlice[Base + j];
			FrameSumSq += static_cast<double>(Cur) * static_cast<double>(Cur);
			if ((Prev >= 0.0f && Cur < 0.0f) || (Prev < 0.0f && Cur >= 0.0f))
			{
				ZeroCrossings++;
			}
			Prev = Cur;
		}

		const float FrameRMS = static_cast<float>(std::sqrt(FrameSumSq / FrameSamples));
		const float FrameZCR = static_cast<float>(ZeroCrossings) / static_cast<float>(FrameSamples - 1);

		if (FrameRMS >= InMinSpeechRMS)
		{
			LoudFrames++;
			if (FrameZCR > InMaxZCR)
			{
				HighZCRLoudFrames++;
			}
			else if (FrameZCR < InMinZCR)
			{
				LowZCRLoudFrames++;
			}
			else
			{
				ActiveFrames++;
				if (FirstActiveFrame < 0)
				{
					FirstActiveFrame = f;
				}
				LastActiveFrame = f;
				ActiveSumSquares += FrameSumSq;
				ActiveSampleCount += FrameSamples;
			}
		}
	}

	if (LoudFrames == 0)
	{
		OutRejectReason = TEXT("Тишина или фоновый шум ниже порога речи");
		return false;
	}

	if (ActiveFrames == 0)
	{
		if (HighZCRLoudFrames >= LowZCRLoudFrames)
		{
			OutRejectReason = TEXT("Высокочастотный шум/шипение вместо речи (ZCR)");
		}
		else
		{
			OutRejectReason = TEXT("Низкочастотный гул/дыхание вместо речи (ZCR)");
		}
		return false;
	}

	const float ActiveSeconds = ActiveFrames * (static_cast<float>(FrameSamples) / static_cast<float>(SampleRate));
	OutActiveRMS = (ActiveSampleCount > 0)
		? static_cast<float>(std::sqrt(ActiveSumSquares / ActiveSampleCount))
		: 0.0f;

	if (ActiveSeconds < InMinActiveSeconds)
	{
		OutRejectReason = FString::Printf(
			TEXT("Слишком короткий звук (%.2f с < %.2f с — щелчок/помеха)"),
			ActiveSeconds, InMinActiveSeconds
		);
		return false;
	}

	// 4. Trim leading & trailing silence around detected speech with ±160 ms padding (8 frames)
	constexpr int32 PadFrames = 8;
	const int32 OutStartFrame = FMath::Max(0, FirstActiveFrame - PadFrames);
	const int32 OutEndFrame = FMath::Min(NumFrames - 1, LastActiveFrame + PadFrames);
	const int32 OutStartSample = OutStartFrame * FrameSamples;
	const int32 OutEndSample = FMath::Min(SliceLen, (OutEndFrame + 1) * FrameSamples);
	const int32 OutLen = OutEndSample - OutStartSample;

	OutTrimmedPCM.SetNum(OutLen);
	for (int32 i = 0; i < OutLen; ++i)
	{
		OutTrimmedPCM[i] = CleanSlice[OutStartSample + i];
	}

	return true;
}

bool UNPCVoiceCaptureComponent::FilterWhisperHallucination(
	const FString& InRawText,
	const FString& InLanguage,
	FString& OutCleanedText,
	FString& OutRejectReason
)
{
	OutCleanedText = FString();
	OutRejectReason = FString();

	// 1. Strip bracketed non-speech annotations ([музыка], (смех), ♪...♪, 【...】)
	const FString Stripped = StripBracketedAnnotations(InRawText);
	if (Stripped.IsEmpty())
	{
		OutRejectReason = TEXT("Пустой текст после удаления скобочных аннотаций");
		return true;
	}

	// 2. Analyze alphabet / script composition
	int32 CyrillicCount = 0;
	int32 LatinCount = 0;
	int32 ForeignScriptCount = 0;
	for (int32 i = 0; i < Stripped.Len(); ++i)
	{
		const TCHAR Ch = Stripped[i];
		if (IsCyrillicLetter(Ch))
		{
			CyrillicCount++;
		}
		else if (IsLatinLetter(Ch))
		{
			LatinCount++;
		}
		else if (IsForeignScriptChar(Ch))
		{
			ForeignScriptCount++;
		}
	}

	if (CyrillicCount == 0 && LatinCount == 0)
	{
		OutRejectReason = TEXT("Отсутствуют буквы (только пунктуация/символы)");
		return true;
	}

	// 3. Language script consistency guard
	const FString LowerLang = InLanguage.ToLower();
	if (LowerLang == TEXT("ru"))
	{
		if (ForeignScriptCount > 0)
		{
			OutRejectReason = TEXT("Галлюцинация: чужой алфавит при выбранном языке RU");
			return true;
		}
		if (CyrillicCount == 0 && LatinCount > 0)
		{
			OutRejectReason = TEXT("Галлюцинация: чистая латиница при выбранном языке RU");
			return true;
		}
	}
	else if (LowerLang == TEXT("en"))
	{
		if (ForeignScriptCount > 0)
		{
			OutRejectReason = TEXT("Галлюцинация: чужой алфавит при выбранном языке EN");
			return true;
		}
		if (LatinCount == 0 && CyrillicCount > 0)
		{
			OutRejectReason = TEXT("Галлюцинация: кириллица при выбранном языке EN");
			return true;
		}
	}

	const FString LowerText = NIRTypeHelpers::ToLowerUnicode(Stripped);

	// 4. Blacklist of well-known Whisper subtitle/YouTube hallucination substrings
	static const TCHAR* HallucinationSubstrings[] = {
		// Russian Whisper phantom subtitles
		TEXT("субтитры"), TEXT("dimatorzok"), TEXT("редактор субтитров"),
		TEXT("корректор"), TEXT("продолжение следует"), TEXT("спасибо за просмотр"),
		TEXT("подписывайтесь"), TEXT("ставьте лайк"), TEXT("автор перевода"),
		TEXT("переводчик"), TEXT("озвучил"), TEXT("смотреть онлайн"),
		TEXT("до новых встреч"), TEXT("музыка играет"), TEXT("аплодисменты"),
		TEXT("смех за кадром"), TEXT("неразборчиво"),
		// English Whisper phantom subtitles
		TEXT("thank you for watching"), TEXT("thanks for watching"),
		TEXT("please subscribe"), TEXT("like and subscribe"),
		TEXT("subtitles by"), TEXT("captioned by"), TEXT("amara.org"),
		TEXT("transcribed by"), TEXT("all rights reserved"), TEXT("mbc news"),
		TEXT("www."), TEXT("http")
	};

	for (const TCHAR* Phrase : HallucinationSubstrings)
	{
		if (LowerText.Contains(Phrase))
		{
			OutRejectReason = TEXT("Галлюцинация Whisper (субтитровый штамп)");
			return true;
		}
	}

	// 5. Exact-match phantom short outputs / non-speech grunts
	const FString NormalizedWhole = StripEdgePunctuation(LowerText);
	static const TCHAR* ExactPhantomOutputs[] = {
		TEXT("you"), TEXT("thank you"), TEXT("thanks"), TEXT("bye"), TEXT("mbc"),
		TEXT("hmm"), TEXT("uh"), TEXT("um"), TEXT("ah"), TEXT("oh"),
		TEXT("а"), TEXT("э"), TEXT("ээ"), TEXT("эээ"), TEXT("эм"), TEXT("м"),
		TEXT("мм"), TEXT("ммм"), TEXT("хм"), TEXT("угу"), TEXT("ага"), TEXT("тишина")
	};

	for (const TCHAR* Phantom : ExactPhantomOutputs)
	{
		if (NormalizedWhole == Phantom)
		{
			OutRejectReason = TEXT("Галлюцинация/мычание (короткий паразитный токен)");
			return true;
		}
	}

	// 6. Repetition collapse detector (n-gram hallucination loop)
	TArray<FString> RawTokens;
	LowerText.ParseIntoArrayWS(RawTokens);

	TArray<FString> CleanTokens;
	for (const FString& Tok : RawTokens)
	{
		FString CleanTok = StripEdgePunctuation(Tok);
		if (!CleanTok.IsEmpty())
		{
			CleanTokens.Add(CleanTok);
		}
	}

	if (CleanTokens.Num() == 0)
	{
		OutRejectReason = TEXT("Нет содержательных слов после нормализации");
		return true;
	}

	// 6a. Same 1-gram repeated >= 3 times consecutively (e.g. "да да да", "а а а")
	int32 ConsecutiveSame = 1;
	for (int32 i = 1; i < CleanTokens.Num(); ++i)
	{
		if (CleanTokens[i] == CleanTokens[i - 1])
		{
			ConsecutiveSame++;
			if (ConsecutiveSame >= 3)
			{
				OutRejectReason = TEXT("Галлюцинация Whisper (повтор слова >= 3 раз подряд)");
				return true;
			}
		}
		else
		{
			ConsecutiveSame = 1;
		}
	}

	// 6b. Same 2-gram repeated >= 3 times consecutively (e.g. "не знаю не знаю не знаю")
	for (int32 i = 0; i + 5 < CleanTokens.Num(); ++i)
	{
		if (CleanTokens[i] == CleanTokens[i + 2] && CleanTokens[i + 1] == CleanTokens[i + 3] &&
			CleanTokens[i] == CleanTokens[i + 4] && CleanTokens[i + 1] == CleanTokens[i + 5])
		{
			OutRejectReason = TEXT("Галлюцинация Whisper (зацикленная биграмма)");
			return true;
		}
	}

	// 6c. Severe vocabulary collapse on longer outputs (>= 6 tokens with <= 2 unique words)
	if (CleanTokens.Num() >= 6)
	{
		TArray<FString> UniqueTokens;
		for (const FString& Tok : CleanTokens)
		{
			bool bFound = false;
			for (const FString& U : UniqueTokens)
			{
				if (U == Tok)
				{
					bFound = true;
					break;
				}
			}
			if (!bFound)
			{
				UniqueTokens.Add(Tok);
			}
		}
		if (UniqueTokens.Num() <= 2)
		{
			OutRejectReason = TEXT("Галлюцинация Whisper (схлопывание словаря / цикл)");
			return true;
		}
	}

	OutCleanedText = Stripped;
	return false;
}


// ==============================================================================
// FNPCWhisperWorker Implementation
// ==============================================================================

FNPCWhisperWorker::FNPCWhisperWorker(
	const TArray<float>& InPCMBuffer,
	const FString& InModelPath,
	const FString& InLanguage,
	const FNIRWhisperFilterSettings& InFilterSettings,
	FOnWhisperWorkerCompleted InCallback
)
	: AudioBuffer(InPCMBuffer)
	, ModelPath(InModelPath)
	, Language(InLanguage)
	, FilterSettings(InFilterSettings)
	, Callback(InCallback)
{
}

void FNPCWhisperWorker::DoWork()
{
	FNIRWhisperResult Result = TranscribeAudioInternal();
	Callback.ExecuteIfBound(Result);
}

FNIRWhisperResult FNPCWhisperWorker::TranscribeAudioInternal()
{
	FNIRWhisperResult Result;

	if (AudioBuffer.Num() < 800) // Less than 50 ms at 16 kHz
	{
		Result.bRejected = true;
		Result.RejectReason = TEXT("Запись слишком короткая (< 50 мс)");
		return Result;
	}

	// ---- Layer 1: Energy + ZCR VAD & silence trimming ----
	TArray<float> AudioToProcess;
	if (FilterSettings.bEnableAntiHallucination)
	{
		float ActiveRMS = 0.0f;
		FString AudioRejectReason;
		if (!UNPCVoiceCaptureComponent::AnalyzeAndTrimSpeechAudio(
			AudioBuffer,
			AudioToProcess,
			ActiveRMS,
			AudioRejectReason,
			FilterSettings.MinSpeechRMS,
			FilterSettings.MinActiveSpeechSeconds,
			FilterSettings.EdgeKeyClickTrimSeconds,
			FilterSettings.MinVoiceZCR,
			FilterSettings.MaxVoiceZCR))
		{
			Result.bRejected = true;
			Result.SpeechRMS = ActiveRMS;
			Result.RejectReason = AudioRejectReason;
			UE_LOG(LogNIRDecisionEngine, Log, TEXT("Whisper [Layer 1 Rejected]: %s"), *AudioRejectReason);
			return Result;
		}
		Result.SpeechRMS = ActiveRMS;
	}
	else
	{
		double SumSquares = 0.0;
		for (int32 i = 0; i < AudioBuffer.Num(); ++i)
		{
			SumSquares += static_cast<double>(AudioBuffer[i]) * static_cast<double>(AudioBuffer[i]);
		}
		const double RMS = std::sqrt(SumSquares / AudioBuffer.Num());
		Result.SpeechRMS = static_cast<float>(RMS);
		if (RMS < 0.001)
		{
			Result.bRejected = true;
			Result.RejectReason = TEXT("Тишина (RMS < 0.001)");
			return Result;
		}
		AudioToProcess = AudioBuffer;
	}

#if NIR_HAS_WHISPER_HEADER
	if (!NIRWhisper::EnsureLoaded())
	{
		Result.bRejected = true;
		Result.RejectReason = TEXT("Библиотека whisper.cpp не загружена");
		return Result;
	}
	const FString ResolvedModel = NIRWhisper::ResolveModelPath(ModelPath);
	if (ResolvedModel.IsEmpty())
	{
		Result.bRejected = true;
		Result.RejectReason = TEXT("Файл модели Whisper не найден");
		return Result;
	}

	FScopeLock InferLock(&NIRWhisper::GInferLock);
	const double TStart = FPlatformTime::Seconds();
	whisper_context* Ctx = NIRWhisper::GetOrLoadContext(ResolvedModel);
	if (!Ctx)
	{
		Result.bRejected = true;
		Result.RejectReason = TEXT("Не удалось инициализировать контекст Whisper");
		return Result;
	}

	// ---- Layer 3: Strict anti-hallucination decoding parameters ----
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
	FullParams.print_progress = false;
	FullParams.print_special = false;
	FullParams.print_realtime = false;
	FullParams.print_timestamps = false;

	if (FilterSettings.bEnableAntiHallucination)
	{
		FullParams.single_segment = true;
		FullParams.temperature = 0.0f;
		FullParams.temperature_inc = 0.0f; // Disable temperature fallback (primary source of hallucinations)
		FullParams.suppress_blank = true;
		FullParams.suppress_nst = true;
		FullParams.no_speech_thold = FilterSettings.MaxNoSpeechProb;
		FullParams.logprob_thold = -0.80f;
		FullParams.entropy_thold = 2.20f;
		FullParams.max_tokens = 64;
	}
	else
	{
		FullParams.single_segment = false;
	}

	// ---- Layer 2: Built-in Silero VAD (whisper.cpp 1.8.5) ----
	FString ResolvedVadModel;
	if (FilterSettings.bEnableAntiHallucination && FilterSettings.bEnableSileroVAD && NIRWhisper::GApi.VadDefault)
	{
		ResolvedVadModel = NIRWhisper::ResolveModelPath(FilterSettings.VadModelPath, /*bLogErrorOnMissing=*/false);
	}
	FTCHARToUTF8 VadModelUtf8(*ResolvedVadModel);
	if (!ResolvedVadModel.IsEmpty())
	{
		FullParams.vad = true;
		FullParams.vad_model_path = VadModelUtf8.Get();
		FullParams.vad_params = NIRWhisper::GApi.VadDefault();
		FullParams.vad_params.threshold = FilterSettings.SileroVadThreshold;
		FullParams.vad_params.min_speech_duration_ms = FMath::Max(100, FMath::RoundToInt(FilterSettings.MinActiveSpeechSeconds * 1000.0f));
		FullParams.vad_params.min_silence_duration_ms = 200;
		FullParams.vad_params.speech_pad_ms = 120;
	}

	// whisper needs >= 1.1 s of audio: pad short utterances with silence
	TArray<float> Padded = AudioToProcess;
	if (Padded.Num() < 17600)
	{
		Padded.AddZeroed(17600 - Padded.Num());
	}

	FString RawCombined;
	float MaxSegNoSpeech = 0.0f;
	double TokenProbSum = 0.0;
	int32 TokenProbCount = 0;
	int32 RejectedSegments = 0;

	if (NIRWhisper::GApi.Full(Ctx, FullParams, Padded.GetData(), Padded.Num()) == 0)
	{
		const int32 NSegments = NIRWhisper::GApi.NSeg(Ctx);
		const whisper_token EotToken = NIRWhisper::GApi.TokenEot ? NIRWhisper::GApi.TokenEot(Ctx) : 50257;

		// ---- Layer 4: Per-segment probability inspection ----
		for (int32 s = 0; s < NSegments; ++s)
		{
			float SegNoSpeech = 0.0f;
			if (NIRWhisper::GApi.SegNoSpeechProb)
			{
				SegNoSpeech = NIRWhisper::GApi.SegNoSpeechProb(Ctx, s);
				MaxSegNoSpeech = FMath::Max(MaxSegNoSpeech, SegNoSpeech);
			}

			float SegAvgTokenProb = 1.0f;
			int32 SegTextTokens = 0;
			if (NIRWhisper::GApi.NTokens && NIRWhisper::GApi.TokenId && NIRWhisper::GApi.TokenP)
			{
				const int32 NTok = NIRWhisper::GApi.NTokens(Ctx, s);
				double SegSum = 0.0;
				for (int32 t = 0; t < NTok; ++t)
				{
					const whisper_token TokId = NIRWhisper::GApi.TokenId(Ctx, s, t);
					if (TokId < EotToken)
					{
						SegSum += static_cast<double>(NIRWhisper::GApi.TokenP(Ctx, s, t));
						SegTextTokens++;
					}
				}
				if (SegTextTokens > 0)
				{
					SegAvgTokenProb = static_cast<float>(SegSum / SegTextTokens);
				}
			}

			if (FilterSettings.bEnableAntiHallucination)
			{
				if (SegNoSpeech > FilterSettings.MaxNoSpeechProb)
				{
					RejectedSegments++;
					UE_LOG(LogNIRDecisionEngine, Log, TEXT("Whisper [Layer 4 Rejected seg %d]: no_speech_prob=%.2f > %.2f"),
						s, SegNoSpeech, FilterSettings.MaxNoSpeechProb);
					continue;
				}
				if (SegTextTokens > 0 && SegAvgTokenProb < FilterSettings.MinAvgTokenProb)
				{
					RejectedSegments++;
					UE_LOG(LogNIRDecisionEngine, Log, TEXT("Whisper [Layer 4 Rejected seg %d]: avg_token_prob=%.2f < %.2f"),
						s, SegAvgTokenProb, FilterSettings.MinAvgTokenProb);
					continue;
				}
			}

			if (const char* SegText = NIRWhisper::GApi.SegText(Ctx, s))
			{
				RawCombined += UTF8_TO_TCHAR(SegText);
				if (SegTextTokens > 0)
				{
					TokenProbSum += static_cast<double>(SegAvgTokenProb) * SegTextTokens;
					TokenProbCount += SegTextTokens;
				}
			}
		}
	}
	else
	{
		UE_LOG(LogNIRDecisionEngine, Error, TEXT("Whisper: whisper_full failed"));
		Result.bRejected = true;
		Result.RejectReason = TEXT("Ошибка выполнения whisper_full");
		return Result;
	}

	Result.NoSpeechProb = MaxSegNoSpeech;
	Result.AvgTokenProb = (TokenProbCount > 0) ? static_cast<float>(TokenProbSum / TokenProbCount) : 0.0f;

	FString Cleaned = RawCombined.TrimStartAndEnd();
	if (Cleaned.IsEmpty())
	{
		Result.bRejected = true;
		Result.RejectReason = (RejectedSegments > 0)
			? FString::Printf(TEXT("Сегмент отклонён по вероятности (no_speech=%.2f, tok_p=%.2f)"), Result.NoSpeechProb, Result.AvgTokenProb)
			: TEXT("Речь не обнаружена (VAD / пустой вывод)");
		UE_LOG(LogNIRDecisionEngine, Log, TEXT("Whisper [Rejected]: %s (RMS=%.3f, %.2f s)"),
			*Result.RejectReason, Result.SpeechRMS, FPlatformTime::Seconds() - TStart);
		return Result;
	}

	// ---- Layer 5: Text-level anti-hallucination post-filter ----
	if (FilterSettings.bEnableAntiHallucination)
	{
		FString ValidatedText;
		FString TextRejectReason;
		if (UNPCVoiceCaptureComponent::FilterWhisperHallucination(Cleaned, Language, ValidatedText, TextRejectReason))
		{
			Result.bRejected = true;
			Result.RejectReason = TextRejectReason;
			UE_LOG(LogNIRDecisionEngine, Log, TEXT("Whisper [Layer 5 Rejected]: raw='%s' reason='%s' (RMS=%.3f, no_speech=%.2f, tok_p=%.2f, %.2f s)"),
				*Cleaned, *TextRejectReason, Result.SpeechRMS, Result.NoSpeechProb, Result.AvgTokenProb, FPlatformTime::Seconds() - TStart);
			return Result;
		}
		Cleaned = ValidatedText;
	}

	Result.RecognizedText = Cleaned;
	Result.bRejected = false;
	UE_LOG(LogNIRDecisionEngine, Log, TEXT("Whisper: recognized '%s' (RMS=%.3f, no_speech=%.2f, tok_p=%.2f, vad=%s, %.2f s)"),
		*Cleaned, Result.SpeechRMS, Result.NoSpeechProb, Result.AvgTokenProb,
		!ResolvedVadModel.IsEmpty() ? TEXT("silero") : TEXT("energy"),
		FPlatformTime::Seconds() - TStart);
	return Result;
#elif defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST
	// Standalone unit test suite mock fallback for Test_VoiceCapture_DecisionIntegration
	if (AudioToProcess.Num() >= 4000)
	{
		Result.NoSpeechProb = 0.05f;
		Result.AvgTokenProb = 0.92f;
		Result.bRejected = false;
		if (Language == TEXT("en"))
		{
			Result.RecognizedText = FString(TEXT("Hello shopkeeper, show me what you have for sale."));
		}
		else
		{
			Result.RecognizedText = FString(TEXT("Здравствуйте! У вас есть интересные товары на продажу?"));
		}
		return Result;
	}
	Result.bRejected = true;
	Result.RejectReason = TEXT("Недостаточно аудиоданных");
	return Result;
#else
	UE_LOG(LogNIRDecisionEngine, Error, TEXT("Whisper: plugin was built without whisper support (WITH_WHISPER_LIB undefined) - no speech recognition."));
	Result.bRejected = true;
	Result.RejectReason = TEXT("Библиотека whisper не подключена");
	return Result;
#endif
}


// ==============================================================================
// UNPCVoiceCaptureComponent Implementation
// ==============================================================================

UNPCVoiceCaptureComponent::UNPCVoiceCaptureComponent()
{
	PrimaryComponentTick.bCanEverTick = true;
	VoiceInputMode = EVoiceInputMode::PushToTalk;
	ModelPath = TEXT("code/model-versions/whisper/ggml-base.bin");
	Language = TEXT("ru");
	bAutoForwardToDecision = true;
	TargetDecisionComponent = nullptr;

	bEnableAntiHallucination = true;
	MinSpeechRMS = 0.015f;
	MinActiveSpeechSeconds = 0.16f;
	EdgeKeyClickTrimSeconds = 0.035f;
	MinVoiceZCR = 0.01f;
	MaxVoiceZCR = 0.42f;
	bEnableSileroVAD = true;
	VadModelPath = TEXT("code/model-versions/whisper/ggml-silero-v5.1.2.bin");
	SileroVadThreshold = 0.55f;
	MaxNoSpeechProb = 0.50f;
	MinAvgTokenProb = 0.45f;
}

FNIRWhisperFilterSettings UNPCVoiceCaptureComponent::BuildFilterSettings() const
{
	FNIRWhisperFilterSettings S;
	S.bEnableAntiHallucination = bEnableAntiHallucination;
	S.MinSpeechRMS = MinSpeechRMS;
	S.MinActiveSpeechSeconds = MinActiveSpeechSeconds;
	S.EdgeKeyClickTrimSeconds = EdgeKeyClickTrimSeconds;
	S.MinVoiceZCR = MinVoiceZCR;
	S.MaxVoiceZCR = MaxVoiceZCR;
	S.bEnableSileroVAD = bEnableSileroVAD;
	S.VadModelPath = VadModelPath;
	S.SileroVadThreshold = SileroVadThreshold;
	S.MaxNoSpeechProb = MaxNoSpeechProb;
	S.MinAvgTokenProb = MinAvgTokenProb;
	return S;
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
	const FString VadCopy = VadModelPath;
	const bool bUseVadCopy = bEnableSileroVAD;
	AsyncTask(ENamedThreads::AnyBackgroundThreadNormalTask, [ModelCopy, VadCopy, bUseVadCopy]()
	{
		if (NIRWhisper::EnsureLoaded())
		{
			const FString Resolved = NIRWhisper::ResolveModelPath(ModelCopy);
			if (!Resolved.IsEmpty())
			{
				FScopeLock Lock(&NIRWhisper::GInferLock);
				NIRWhisper::GetOrLoadContext(Resolved);
			}
			if (bUseVadCopy)
			{
				const FString ResolvedVad = NIRWhisper::ResolveModelPath(VadCopy, /*bLogErrorOnMissing=*/false);
				if (!ResolvedVad.IsEmpty())
				{
					UE_LOG(LogNIRDecisionEngine, Log, TEXT("Whisper: Silero VAD model ready at '%s'."), *ResolvedVad);
				}
				else
				{
					UE_LOG(LogNIRDecisionEngine, Warning, TEXT("Whisper: Silero VAD model '%s' not found; falling back to Energy+ZCR VAD."), *VadCopy);
				}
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
		UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCVoiceCaptureComponent: No audio samples captured in buffer."));
		LastRejectReason = TEXT("Нет аудиоданных с микрофона");
		OnVoiceRejected.Broadcast(LastRejectReason);
		return;
#endif
	}

	TArray<float> BufferCopy = PCMBuffer;
	PCMBuffer.Empty();

	FOnWhisperWorkerCompleted Callback;
	Callback.BindUObject(this, &UNPCVoiceCaptureComponent::OnTranscriptionResult);

	// Launch async task on background thread pool (GameThread remains 100% fluid)
	(new FAutoDeleteAsyncTask<FNPCWhisperWorker>(
		MoveTemp(BufferCopy),
		ModelPath,
		Language,
		BuildFilterSettings(),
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

void UNPCVoiceCaptureComponent::OnTranscriptionResult(const FNIRWhisperResult& Result)
{
#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
	// The whisper worker runs on a thread-pool thread; Blueprint delegates and
	// gameplay code MUST run on the GameThread, otherwise the events never fire.
	if (!IsInGameThread())
	{
		TWeakObjectPtr<UNPCVoiceCaptureComponent> WeakThis(this);
		AsyncTask(ENamedThreads::GameThread, [WeakThis, Result]()
		{
			if (WeakThis.IsValid())
			{
				WeakThis->OnTranscriptionResult(Result);
			}
		});
		return;
	}
#endif

	LastSpeechRMS = Result.SpeechRMS;
	LastNoSpeechProb = Result.NoSpeechProb;
	LastAvgTokenProb = Result.AvgTokenProb;
	LastRejectReason = Result.RejectReason;

	if (Result.bRejected || Result.RecognizedText.IsEmpty())
	{
		LastRecognizedText = FString();
		UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCVoiceCapture: utterance rejected (%s)"), *Result.RejectReason);
		OnVoiceRejected.Broadcast(Result.RejectReason);
		return;
	}

	OnTranscriptionCompleted(Result.RecognizedText);
}

void UNPCVoiceCaptureComponent::OnTranscriptionCompleted(const FString& RecognizedText)
{
#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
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
		// Forward directly to DecisionComponent -> UNIRBrainSubsystem (FastAPI NLU v5 + DDM) or local fallback
		TargetDecisionComponent->RequestDecisionFromUtterance(RecognizedText);
	}
}
