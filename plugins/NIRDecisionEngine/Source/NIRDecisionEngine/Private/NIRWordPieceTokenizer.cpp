// Copyright (c) 2026 NIR Project. All Rights Reserved.

#include "NIRWordPieceTokenizer.h"
#include <fstream>

bool FNIRWordPieceTokenizer::LoadVocabFromFile(const std::string& VocabFilePath, bool bInLowercase)
{
	std::ifstream File(VocabFilePath, std::ios::in | std::ios::binary);
	if (!File.is_open())
	{
		return false;
	}

	std::vector<std::string> Tokens;
	Tokens.reserve(85000);
	std::string Line;
	while (std::getline(File, Line))
	{
		if (!Line.empty() && Line.back() == '\r')
		{
			Line.pop_back();
		}
		Tokens.push_back(std::move(Line));
	}
	return LoadVocabFromList(Tokens, bInLowercase);
}

bool FNIRWordPieceTokenizer::LoadVocabFromList(const std::vector<std::string>& Tokens, bool bInLowercase)
{
	Vocab.clear();
	Vocab.reserve(Tokens.size() * 2);
	bLowercase = bInLowercase;

	for (size_t i = 0; i < Tokens.size(); ++i)
	{
		Vocab[Tokens[i]] = static_cast<int64_t>(i);
	}

	auto FindOrDefault = [this](const char* Tok, int64_t Fallback) -> int64_t
	{
		auto It = Vocab.find(Tok);
		return (It != Vocab.end()) ? It->second : Fallback;
	};

	ClsTokenId = FindOrDefault("[CLS]", bLowercase ? 101 : 2);
	SepTokenId = FindOrDefault("[SEP]", bLowercase ? 102 : 3);
	UnkTokenId = FindOrDefault("[UNK]", bLowercase ? 100 : 1);

	return !Vocab.empty();
}

std::vector<uint32_t> FNIRWordPieceTokenizer::DecodeUTF8(const std::string& Str)
{
	std::vector<uint32_t> Out;
	Out.reserve(Str.size());

	size_t i = 0;
	const size_t N = Str.size();
	while (i < N)
	{
		const uint8_t C = static_cast<uint8_t>(Str[i]);
		if (C < 0x80)
		{
			Out.push_back(C);
			i += 1;
		}
		else if ((C & 0xE0) == 0xC0 && i + 1 < N)
		{
			uint32_t CP = ((C & 0x1F) << 6) | (static_cast<uint8_t>(Str[i + 1]) & 0x3F);
			Out.push_back(CP);
			i += 2;
		}
		else if ((C & 0xF0) == 0xE0 && i + 2 < N)
		{
			uint32_t CP = ((C & 0x0F) << 12)
				| ((static_cast<uint8_t>(Str[i + 1]) & 0x3F) << 6)
				| (static_cast<uint8_t>(Str[i + 2]) & 0x3F);
			Out.push_back(CP);
			i += 3;
		}
		else if ((C & 0xF8) == 0xF0 && i + 3 < N)
		{
			uint32_t CP = ((C & 0x07) << 18)
				| ((static_cast<uint8_t>(Str[i + 1]) & 0x3F) << 12)
				| ((static_cast<uint8_t>(Str[i + 2]) & 0x3F) << 6)
				| (static_cast<uint8_t>(Str[i + 3]) & 0x3F);
			Out.push_back(CP);
			i += 4;
		}
		else
		{
			i += 1;
		}
	}
	return Out;
}

std::string FNIRWordPieceTokenizer::EncodeUTF8Codepoints(const std::vector<uint32_t>& Codepoints, size_t Start, size_t End)
{
	std::string Out;
	Out.reserve((End - Start) * 2);
	for (size_t i = Start; i < End; ++i)
	{
		const uint32_t CP = Codepoints[i];
		if (CP < 0x80)
		{
			Out.push_back(static_cast<char>(CP));
		}
		else if (CP < 0x800)
		{
			Out.push_back(static_cast<char>(0xC0 | (CP >> 6)));
			Out.push_back(static_cast<char>(0x80 | (CP & 0x3F)));
		}
		else if (CP < 0x10000)
		{
			Out.push_back(static_cast<char>(0xE0 | (CP >> 12)));
			Out.push_back(static_cast<char>(0x80 | ((CP >> 6) & 0x3F)));
			Out.push_back(static_cast<char>(0x80 | (CP & 0x3F)));
		}
		else
		{
			Out.push_back(static_cast<char>(0xF0 | (CP >> 18)));
			Out.push_back(static_cast<char>(0x80 | ((CP >> 12) & 0x3F)));
			Out.push_back(static_cast<char>(0x80 | ((CP >> 6) & 0x3F)));
			Out.push_back(static_cast<char>(0x80 | (CP & 0x3F)));
		}
	}
	return Out;
}

bool FNIRWordPieceTokenizer::IsWhitespaceCP(uint32_t CP)
{
	return CP == ' ' || CP == '\t' || CP == '\n' || CP == '\r' || CP == 0x00A0 || CP == 0x200B;
}

bool FNIRWordPieceTokenizer::IsControlCP(uint32_t CP)
{
	if (CP == '\t' || CP == '\n' || CP == '\r')
	{
		return false;
	}
	return (CP == 0 || CP == 0xFFFD || CP < 0x20 || (CP >= 0x7F && CP <= 0x9F));
}

bool FNIRWordPieceTokenizer::IsPunctuationCP(uint32_t CP)
{
	if ((CP >= 33 && CP <= 47) ||
		(CP >= 58 && CP <= 64) ||
		(CP >= 91 && CP <= 96) ||
		(CP >= 123 && CP <= 126))
	{
		return true;
	}
	// Common Unicode punctuation: « », №, dashes, quotes, ellipsis
	if (CP == 0x00AB || CP == 0x00BB || CP == 0x2116 ||
		(CP >= 0x2010 && CP <= 0x2027) ||
		(CP >= 0x2030 && CP <= 0x205E))
	{
		return true;
	}
	return false;
}

uint32_t FNIRWordPieceTokenizer::ToLowerCP(uint32_t CP)
{
	if (CP >= 'A' && CP <= 'Z')
	{
		return CP + 32;
	}
	if (CP >= 0x0410 && CP <= 0x042F)
	{
		return CP + 0x20;
	}
	if (CP == 0x0401) // Ё -> ё
	{
		return 0x0451;
	}
	return CP;
}

std::vector<uint32_t> FNIRWordPieceTokenizer::NormalizeCodepoints(const std::vector<uint32_t>& InCP, bool bDoLowercase)
{
	std::vector<uint32_t> Out;
	Out.reserve(InCP.size() + 8);

	for (uint32_t CP : InCP)
	{
		if (IsControlCP(CP))
		{
			continue;
		}
		if (IsWhitespaceCP(CP))
		{
			Out.push_back(' ');
			continue;
		}
		// Match custom normalizer sequence in nir_meta_{ru,en}.pkl
		if (CP == 0x2026) // … -> ...
		{
			Out.push_back('.'); Out.push_back('.'); Out.push_back('.');
			continue;
		}
		if (CP == 0x2014 || CP == 0x2013 || CP == 0x2012) // — – ‒ -> -
		{
			Out.push_back('-');
			continue;
		}
		if (CP == 0x201C || CP == 0x201D || CP == 0x201E) // “ ” „ -> "
		{
			Out.push_back('"');
			continue;
		}
		if (CP == 0x2019 || CP == 0x2018) // ’ ‘ -> '
		{
			Out.push_back('\'');
			continue;
		}
		if (bDoLowercase)
		{
			CP = ToLowerCP(CP);
		}
		Out.push_back(CP);
	}
	return Out;
}

std::vector<std::vector<uint32_t>> FNIRWordPieceTokenizer::PreTokenize(const std::vector<uint32_t>& NormCP)
{
	std::vector<std::vector<uint32_t>> Words;
	std::vector<uint32_t> Current;

	for (uint32_t CP : NormCP)
	{
		if (IsWhitespaceCP(CP))
		{
			if (!Current.empty())
			{
				Words.push_back(std::move(Current));
				Current.clear();
			}
		}
		else if (IsPunctuationCP(CP))
		{
			if (!Current.empty())
			{
				Words.push_back(std::move(Current));
				Current.clear();
			}
			Words.push_back(std::vector<uint32_t>{ CP });
		}
		else
		{
			Current.push_back(CP);
		}
	}

	if (!Current.empty())
	{
		Words.push_back(std::move(Current));
	}
	return Words;
}

void FNIRWordPieceTokenizer::WordPieceTokenizeWord(const std::vector<uint32_t>& WordCP, std::vector<int64_t>& OutIds) const
{
	constexpr size_t MaxInputCharsPerWord = 100;
	if (WordCP.empty() || WordCP.size() > MaxInputCharsPerWord)
	{
		OutIds.push_back(UnkTokenId);
		return;
	}

	std::vector<int64_t> SubTokens;
	size_t Start = 0;
	bool bIsBad = false;

	while (Start < WordCP.size())
	{
		size_t End = WordCP.size();
		int64_t FoundId = -1;

		while (Start < End)
		{
			std::string SubStr = EncodeUTF8Codepoints(WordCP, Start, End);
			if (Start > 0)
			{
				SubStr = "##" + SubStr;
			}
			auto It = Vocab.find(SubStr);
			if (It != Vocab.end())
			{
				FoundId = It->second;
				break;
			}
			End--;
		}

		if (FoundId < 0)
		{
			bIsBad = true;
			break;
		}
		SubTokens.push_back(FoundId);
		Start = End;
	}

	if (bIsBad)
	{
		OutIds.push_back(UnkTokenId);
	}
	else
	{
		OutIds.insert(OutIds.end(), SubTokens.begin(), SubTokens.end());
	}
}

void FNIRWordPieceTokenizer::EncodeUTF8(
	const std::string& TextUTF8,
	std::vector<int64_t>& OutInputIds,
	std::vector<int64_t>& OutAttentionMask,
	int32_t MaxLength
) const
{
	OutInputIds.clear();
	OutAttentionMask.clear();

	if (MaxLength < 2)
	{
		MaxLength = 2;
	}

	OutInputIds.push_back(ClsTokenId);

	if (IsLoaded() && !TextUTF8.empty())
	{
		const std::vector<uint32_t> RawCP = DecodeUTF8(TextUTF8);
		const std::vector<uint32_t> NormCP = NormalizeCodepoints(RawCP, bLowercase);
		const std::vector<std::vector<uint32_t>> Words = PreTokenize(NormCP);

		std::vector<int64_t> WordIds;
		for (const auto& W : Words)
		{
			WordIds.clear();
			WordPieceTokenizeWord(W, WordIds);
			for (int64_t Id : WordIds)
			{
				if (static_cast<int32_t>(OutInputIds.size()) >= MaxLength - 1)
				{
					break;
				}
				OutInputIds.push_back(Id);
			}
			if (static_cast<int32_t>(OutInputIds.size()) >= MaxLength - 1)
			{
				break;
			}
		}
	}

	OutInputIds.push_back(SepTokenId);
	OutAttentionMask.assign(OutInputIds.size(), 1);
}
