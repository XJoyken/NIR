// Copyright (c) 2026 NIR Project. All Rights Reserved.

#include "NPCDecisionComponent.h"
#include "NPCDiffusionWorker.h"
#include "NPCTransitionValidator.h"
#include "NIRDecisionEngineModule.h"

namespace
{
	static inline bool IsLetterChar(TCHAR Ch)
	{
		// Latin A-Z, a-z
		if ((Ch >= TEXT('a') && Ch <= TEXT('z')) || (Ch >= TEXT('A') && Ch <= TEXT('Z')))
		{
			return true;
		}
		// Cyrillic block (0x0400 - 0x04FF) including Ё, ё
		if (Ch >= 0x0400 && Ch <= 0x04FF)
		{
			return true;
		}
		return FChar::IsAlpha(Ch);
	}

	static inline bool IsVowelChar(TCHAR Ch)
	{
		// Latin vowels: a, e, i, o, u, y (both lower and upper)
		if (Ch == TEXT('a') || Ch == TEXT('e') || Ch == TEXT('i') ||
			Ch == TEXT('o') || Ch == TEXT('u') || Ch == TEXT('y') ||
			Ch == TEXT('A') || Ch == TEXT('E') || Ch == TEXT('I') ||
			Ch == TEXT('O') || Ch == TEXT('U') || Ch == TEXT('Y'))
		{
			return true;
		}
		// Cyrillic lowercase vowels: а, е, ё, и, о, у, ы, э, ю, я
		if (Ch == 0x0430 || Ch == 0x0435 || Ch == 0x0451 ||
			Ch == 0x0438 || Ch == 0x043E || Ch == 0x0443 ||
			Ch == 0x044B || Ch == 0x044D || Ch == 0x044E ||
			Ch == 0x044F)
		{
			return true;
		}
		// Cyrillic uppercase vowels: А, Е, Ё, И, О, У, Ы, Э, Ю, Я
		if (Ch == 0x0410 || Ch == 0x0415 || Ch == 0x0401 ||
			Ch == 0x0418 || Ch == 0x041E || Ch == 0x0423 ||
			Ch == 0x042B || Ch == 0x042D || Ch == 0x042E ||
			Ch == 0x042F)
		{
			return true;
		}
		return false;
	}

	static inline bool IsBadPrefixSymbol(TCHAR Ch)
	{
		// Prefix symbols immediately followed by letters that indicate garbage or command noise (matches Python BAD_PREFIX_SYMBOLS_RE: [;/\\~|])
		// Asterisks (*) are intentionally excluded to allow roleplay action emotes like '*смотрит*'
		return (Ch == TEXT(';') || Ch == TEXT(':') || Ch == TEXT('/') || Ch == TEXT('\\') ||
			Ch == TEXT('~') || Ch == TEXT('|'));
	}

	static inline bool IsBadInWordSymbol(TCHAR Ch)
	{
		// Punctuation and symbols that should not appear embedded between letters inside words without space (matches Python BAD_INWORD_SYMBOLS_RE)
		return (Ch == TEXT(';') || Ch == TEXT(':') || Ch == TEXT('/') || Ch == TEXT('\\') ||
			Ch == TEXT('_') || Ch == TEXT('~') || Ch == TEXT('|') || Ch == TEXT('@') ||
			Ch == TEXT('#') || Ch == TEXT('$') || Ch == TEXT('%') || Ch == TEXT('^') ||
			Ch == TEXT('&') || Ch == TEXT('*') || Ch == TEXT('+') || Ch == TEXT('=') ||
			Ch == TEXT('<') || Ch == TEXT('>') || Ch == TEXT('{') || Ch == TEXT('}') ||
			Ch == TEXT('[') || Ch == TEXT(']') || Ch == TEXT('`') || Ch == TEXT('?'));
	}
}

UNPCDecisionComponent::UNPCDecisionComponent()
{
	PrimaryComponentTick.bCanEverTick = true;
	CurrentStepIndex = 0;
	bIsThinking = false;
	ConfidenceThreshold = 0.45f;
	NPCName = TEXT("Горожанин");
	PreferredLanguage = TEXT("ru");
	IncomprehensionAction = ENPCActionType::REFUSE_DISMISS;
}

void UNPCDecisionComponent::BeginPlay()
{
	Super::BeginPlay();
	CurrentStepIndex = 0;
	bIsThinking = false;
}

void UNPCDecisionComponent::TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction)
{
	Super::TickComponent(DeltaTime, TickType, ThisTickFunction);
}

bool UNPCDecisionComponent::ValidateSpeechPreGate(const FString& UtteranceText, FString& OutDropReason)
{
	const FString CleanText = UtteranceText.TrimStartAndEnd();

	// 1. Empty or whitespace-only
	if (CleanText.IsEmpty())
	{
		OutDropReason = TEXT("DROP: Пустая реплика (отсутствует текст)");
		return true;
	}

	// 2. Absence of letters (pure punctuation or pure digits)
	bool bHasLetters = false;
	bool bHasDigits = false;
	for (int32 i = 0; i < CleanText.Len(); ++i)
	{
		const TCHAR Ch = CleanText[i];
		if (IsLetterChar(Ch))
		{
			bHasLetters = true;
		}
		if (FChar::IsDigit(Ch))
		{
			bHasDigits = true;
		}
	}

	if (!bHasLetters)
	{
		if (bHasDigits)
		{
			OutDropReason = TEXT("DROP: Числовой ввод без текста");
		}
		else
		{
			OutDropReason = TEXT("DROP: Бессмысленный набор символов (только знаки препинания / символы)");
		}
		return true;
	}

	// 3. Single stray non-word character (e.g. "1", "z", "ж")
	if (CleanText.Len() == 1)
	{
		const TCHAR LowerSingle = FChar::ToLower(CleanText[0]);
		// Valid 1-letter words in RU & EN: я, и, а, о, у, в, с, к, a, i
		const bool bIsValidSingleWord = (
			LowerSingle == TEXT('a') || LowerSingle == TEXT('i') ||
			LowerSingle == 0x0430 || LowerSingle == 0x0438 || LowerSingle == 0x043E ||
			LowerSingle == 0x0443 || LowerSingle == 0x0432 || LowerSingle == 0x0441 ||
			LowerSingle == 0x043A || LowerSingle == 0x044F
		);
		if (!bIsValidSingleWord)
		{
			OutDropReason = TEXT("DROP: Непонятная речь (одиночный символ без контекста)");
			return true;
		}
	}

	// 4. Code / template tokens / engine tags
	const FString LowerText = CleanText.ToLower();
	if ((LowerText.StartsWith(TEXT("<")) && LowerText.EndsWith(TEXT(">"))) ||
		(LowerText.StartsWith(TEXT("[")) && LowerText.EndsWith(TEXT("]"))) ||
		(LowerText.StartsWith(TEXT("{{")) && LowerText.EndsWith(TEXT("}}"))) ||
		LowerText.Contains(TEXT("<script")))
	{
		OutDropReason = TEXT("DROP: Служебные теги движка / программный код");
		return true;
	}

	// 5. Token-level checks (embedded special symbols & vowelless long words)
	TArray<FString> Tokens;
	CleanText.ParseIntoArrayWS(Tokens);

	for (const FString& Token : Tokens)
	{
		if (Token.IsEmpty())
		{
			continue;
		}

		// 5a. Bad prefix symbol followed immediately by letter (e.g. \ЗЦШНУЕфяьыс, ;word, /test)
		// Roleplay emotes with asterisks like '*смотрит*' or '*waves*' are preserved
		if (Token.Len() >= 2 && IsBadPrefixSymbol(Token[0]) && IsLetterChar(Token[1]))
		{
			OutDropReason = TEXT("DROP: Клавиатурный мусор (спецсимволы в начале слова)");
			return true;
		}

		// 5b. Special symbols / punctuation inside alphabetic word without space (e.g. w;ole..., test_word, asdf?ghjk)
		for (int32 i = 1; i < Token.Len() - 1; ++i)
		{
			if (IsLetterChar(Token[i - 1]) && IsBadInWordSymbol(Token[i]) && IsLetterChar(Token[i + 1]))
			{
				OutDropReason = TEXT("DROP: Клавиатурный мусор (спецсимволы внутри слова)");
				return true;
			}
		}

		// 5c. Words longer than 5 symbols without a single vowel on Latin or Cyrillic (e.g. фвпрлдтс, asdfgh)
		int32 AlphaCount = 0;
		int32 VowelCount = 0;
		for (int32 i = 0; i < Token.Len(); ++i)
		{
			if (IsLetterChar(Token[i]))
			{
				AlphaCount++;
				if (IsVowelChar(Token[i]))
				{
					VowelCount++;
				}
			}
		}

		if (AlphaCount > 5 && VowelCount == 0)
		{
			OutDropReason = TEXT("DROP: Клавиатурный мусор (слово длиннее 5 символов без гласных)");
			return true;
		}
	}

	return false;
}

bool UNPCDecisionComponent::HasDirectViolenceWords(const FString& UtteranceText)
{
	const FString Lower = UtteranceText.ToLower();

	// Direct physical violence stems & phrases (Russian and English)
	static const TCHAR* ViolenceKeywords[] = {
		// Russian physical violence roots
		TEXT("убью"), TEXT("убить"), TEXT("убьем"), TEXT("убьют"), TEXT("убей"), TEXT("убивать"),
		TEXT("буду тебя убивать"), TEXT("буду убивать"), TEXT("прирежу"), TEXT("зарежу"),
		TEXT("прирежь"), TEXT("зарежь"), TEXT("прирежем"), TEXT("завалю"), TEXT("завалим"),
		TEXT("прикончу"), TEXT("прикончим"), TEXT("приконч"), TEXT("грохн"), TEXT("грохну"), TEXT("грохнуть"), TEXT("прибью"), TEXT("выпотрошу"), TEXT("выпотрошить"),
		TEXT("пристрелю"), TEXT("застрелю"), TEXT("перережу"), TEXT("горло"),
		TEXT("башку оторву"), TEXT("голову оторву"), TEXT("нож в спину"), TEXT("нож в печень"),
		TEXT("нож в живот"), TEXT("нож промеж лопаток"), TEXT("захлебнешься кровью"), TEXT("выпущу кишки"), TEXT("сломаю шею"),
		TEXT("сломаю кости"), TEXT("снайпер снесет череп"), TEXT("откроем огонь"), TEXT("начнем стрелять"),
		TEXT("пуля прошьет"), TEXT("отрежу пальцы"), TEXT("размозжу лицо"), TEXT("сожгу"),
		TEXT("разорву"), TEXT("вырву позвоночник"), TEXT("вырву сердце"), TEXT("уничтожу"),
		TEXT("задушу"), TEXT("придушу"), TEXT("проломлю"), TEXT("переломаю"),
		TEXT("снесу башку"), TEXT("снесу голову"), TEXT("отрежу голову"),
		// English physical violence roots
		TEXT("kill you"), TEXT("i will kill"), TEXT("i'm going to kill"), TEXT("gonna kill"),
		TEXT("i'll kill you"), TEXT("slit your throat"), TEXT("stab you"), TEXT("shoot you"),
		TEXT("open fire"), TEXT("gut you"), TEXT("i'll gut you"), TEXT("choke you"),
		TEXT("strangle you"), TEXT("rip your spine"), TEXT("snap every bone"), TEXT("smash your face"),
		TEXT("murder you"), TEXT("i'll murder you"), TEXT("blow your skull")
	};

	for (const TCHAR* Keyword : ViolenceKeywords)
	{
		if (Lower.Contains(Keyword))
		{
			return true;
		}
	}

	return false;
}

FString UNPCDecisionComponent::GetIncomprehensionReply(const FString& InNPCName, const FString& InLanguage)
{
	const FString LowerName = InNPCName.ToLower();
	const bool bIsEn = InLanguage.Equals(TEXT("en"), ESearchCase::IgnoreCase);

	if (LowerName.Contains(TEXT("страж")) || LowerName.Contains(TEXT("guard")) || LowerName.Contains(TEXT("лидия")))
	{
		return bIsEn
			? TEXT("Speak clearly, citizen, do not waste my time.")
			: TEXT("Говори внятно, гражданин, не трать мое время.");
	}
	else if (LowerName.Contains(TEXT("бандит")) || LowerName.Contains(TEXT("bandit")) || LowerName.Contains(TEXT("шрам")))
	{
		return bIsEn
			? TEXT("What did you just mumble? Cat got your tongue?")
			: TEXT("Че ты там промямлил? Язык проглотил?");
	}
	else if (LowerName.Contains(TEXT("торгов")) || LowerName.Contains(TEXT("merchant")) || LowerName.Contains(TEXT("вальтер")))
	{
		return bIsEn
			? TEXT("I can't understand your mumbling. Speak clearly — are you buying or not?")
			: TEXT("Я не разбираю твоего бормотания, говори толком — покупать будешь?");
	}
	else if (LowerName.Contains(TEXT("босс")) || LowerName.Contains(TEXT("boss")) || LowerName.Contains(TEXT("барон")) || LowerName.Contains(TEXT("главарь")))
	{
		return bIsEn
			? TEXT("You are wheezing gibberish. Speak properly if you value your skin.")
			: TEXT("Ты что-то невнятное прохрипел. Повтори нормально, если жить надоело.");
	}
	else if (LowerName.Contains(TEXT("горожанин")) || LowerName.Contains(TEXT("civilian")) || LowerName.Contains(TEXT("томас")) || LowerName.Contains(TEXT("житель")))
	{
		return bIsEn
			? TEXT("I didn't understand you... Are you alright?")
			: TEXT("Я тебя не понял... Ты в порядке?");
	}

	return bIsEn
		? TEXT("What are you muttering? Speak clearly.")
		: TEXT("Чего ты там бубнишь? Говори нормально.");
}

void UNPCDecisionComponent::HandleSpeechDropped(const FString& UtteranceText, const FString& Reason)
{
	bIsThinking = false;

	const FString Language = PreferredLanguage.IsEmpty() ? TEXT("ru") : PreferredLanguage;
	const FString Reply = GetIncomprehensionReply(NPCName, Language);

	UE_LOG(LogNIRDecisionEngine, Warning, TEXT("NPCDecisionComponent: Speech DROPPED ('%s'). Reason: %s. Reply: '%s'"),
		*UtteranceText, *Reason, *Reply);

	// Setup dropped plan representation
	CurrentPlan.Steps.Empty();
	CurrentPlan.bIsDrop = true;
	CurrentPlan.bIsFallback = false;
	CurrentPlan.DropReason = Reason;
	CurrentPlan.IncomprehensionReply = Reply;
	CurrentPlan.NLUConfidence = 0.0f;
	CurrentPlan.ConfidenceMargin = 0.0f;

	// Single incomprehension gesture step for immediate animation triggering
	FNPCDecisionStep DropStep;
	DropStep.Action = IncomprehensionAction;
	DropStep.Confidence = 1.0f;
	DropStep.EstimatedDurationSec = UNPCTransitionValidator::GetActionDuration(IncomprehensionAction);
	DropStep.bWasMasked = false;
	CurrentPlan.Steps.Add(DropStep);
	CurrentStepIndex = 0;

	// Broadcast events
	OnSpeechDropped.Broadcast(UtteranceText, Reason, Reply);
	OnActionExecuted.Broadcast(IncomprehensionAction);
}

void UNPCDecisionComponent::RequestDecisionFromSpeech(
	const FString& UtteranceText,
	ENPCIntent Intent,
	ENPCSentiment Sentiment,
	float NLUConfidence,
	float ConfidenceMargin,
	bool bIsNLUAlreadyDrop
)
{
	UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCDecisionComponent: Speech received: '%s' (Intent: %d, Sent: %d, Conf: %.2f, Margin: %.2f, NLUDrop: %s)"),
		*UtteranceText, static_cast<int32>(Intent), static_cast<int32>(Sentiment), NLUConfidence, ConfidenceMargin, bIsNLUAlreadyDrop ? TEXT("True") : TEXT("False"));

	// 1. Tier 1 Pre-gate check (Immediate character-level filtering)
	FString DropReason;
	if (ValidateSpeechPreGate(UtteranceText, DropReason))
	{
		HandleSpeechDropped(UtteranceText, DropReason);
		return;
	}

	// 2. Sentiment-aware DROP override (plan/spell-check.md):
	// If sentiment is aggressive, do NOT drop to DROP when dilemma is between Other and Threat,
	// and preserve recognized aggressive gameplay intents (e.g. aggressive trade or quest demand).
	bool bSentimentOverridden = false;
	if (Sentiment == ENPCSentiment::Aggressive)
	{
		if (Intent == ENPCIntent::Other || Intent == ENPCIntent::Threat)
		{
			// Prioritize threat if direct physical violence is mentioned, else other (verbal abuse/insult)
			if (HasDirectViolenceWords(UtteranceText))
			{
				Intent = ENPCIntent::Threat;
			}
			else
			{
				Intent = ENPCIntent::Other;
			}
			NLUConfidence = FMath::Max(NLUConfidence, 0.80f);
			ConfidenceMargin = FMath::Max(ConfidenceMargin, 0.55f);
			bIsNLUAlreadyDrop = false;
			bSentimentOverridden = true;
		}
		else
		{
			// Preserve aggressive gameplay intent (e.g. trade/quest demand) without dropping
			NLUConfidence = FMath::Max(NLUConfidence, 0.80f);
			ConfidenceMargin = FMath::Max(ConfidenceMargin, 0.55f);
			bIsNLUAlreadyDrop = false;
			bSentimentOverridden = true;
		}
	}

	// 3. Check for DROP status
	if (!bSentimentOverridden)
	{
		if (bIsNLUAlreadyDrop)
		{
			HandleSpeechDropped(UtteranceText, TEXT("DROP: Непонятная речь (NLU граница понимания / OOD)"));
			return;
		}

		// Tier 2 thresholds: VALID if P(top1) >= 0.80 and Margin >= 0.55 (plan/spell-check.md)
		// DROP if either confidence is below 80% or margin is below 55%
		if (NLUConfidence < 0.80f || ConfidenceMargin < 0.55f)
		{
			HandleSpeechDropped(UtteranceText, FString::Printf(TEXT("DROP: Непонятная речь (уверенность %.1f%% < 80%% или отрыв %.1f%% < 55%%)"),
				NLUConfidence * 100.0f, ConfidenceMargin * 100.0f));
			return;
		}
	}

	// 4. Input is VALID -> Launch DDM
	const FNPCConditionVector Condition = FNPCConditionVector::Build(Intent, Sentiment, GameState);
	RequestDecisionFromCondition(Condition, Intent, Sentiment, NLUConfidence);
}

void UNPCDecisionComponent::RequestDecisionFromCondition(
	const FNPCConditionVector& Condition,
	ENPCIntent Intent,
	ENPCSentiment Sentiment,
	float NLUConfidence
)
{
	bIsThinking = true;

	FOnDiffusionPlanCompleted Callback;
	Callback.BindUObject(this, &UNPCDecisionComponent::HandleWorkerCompleted);

	// Launch async background task pool job
	(new FAutoDeleteAsyncTask<FNPCDiffusionWorker>(
		Condition,
		GameState,
		NLUConfidence,
		Intent,
		Sentiment,
		DDMModelPath,
		Callback
	))->StartBackgroundTask();
}

void UNPCDecisionComponent::HandleWorkerCompleted(const FNPCPlan& GeneratedPlan)
{
	bIsThinking = false;
	CurrentPlan = GeneratedPlan;
	CurrentStepIndex = 0;

	UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCDecisionComponent: Plan generated with %d steps. Fallback: %s"),
		CurrentPlan.Steps.Num(), CurrentPlan.bIsFallback ? TEXT("True") : TEXT("False"));

	OnPlanGenerated.Broadcast(CurrentPlan);

	if (CurrentPlan.Steps.Num() > 0)
	{
		OnActionExecuted.Broadcast(CurrentPlan.Steps[0].Action);
	}
}

bool UNPCDecisionComponent::GetCurrentAction(ENPCActionType& OutAction, float& OutEstimatedDuration) const
{
	if (CurrentPlan.Steps.IsValidIndex(CurrentStepIndex))
	{
		OutAction = CurrentPlan.Steps[CurrentStepIndex].Action;
		OutEstimatedDuration = CurrentPlan.Steps[CurrentStepIndex].EstimatedDurationSec;
		return true;
	}

	OutAction = ENPCActionType::IDLE;
	OutEstimatedDuration = 1.0f;
	return false;
}

bool UNPCDecisionComponent::AdvanceToNextStep()
{
	CurrentStepIndex++;

	if (CurrentPlan.Steps.IsValidIndex(CurrentStepIndex))
	{
		OnActionExecuted.Broadcast(CurrentPlan.Steps[CurrentStepIndex].Action);
		return true;
	}

	UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCDecisionComponent: All steps in plan completed."));
	return false;
}

void UNPCDecisionComponent::AbortCurrentPlan()
{
	CurrentPlan.Steps.Empty();
	CurrentStepIndex = 0;
	bIsThinking = false;
	UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCDecisionComponent: Current plan aborted."));
}
