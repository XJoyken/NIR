// Copyright (c) 2026 NIR Project. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include <string>
#include <unordered_map>
#include <vector>
#include <cstdint>

/**
 * Pure C++ UTF-8 WordPiece tokenizer matching HuggingFace BertNormalizer + BertPreTokenizer + WordPiece.
 * Compatible with:
 *   - RU: cointegrated/rubert-tiny2 (lowercase=false, [CLS]=2, [SEP]=3, [UNK]=1)
 *   - EN: sentence-transformers/all-MiniLM-L6-v2 (lowercase=true, [CLS]=101, [SEP]=102, [UNK]=100)
 */
class NIRDECISIONENGINE_API FNIRWordPieceTokenizer
{
public:
	FNIRWordPieceTokenizer() = default;

	/** Loads newline-separated vocab_*.txt from disk. Returns true if vocabulary is non-empty. */
	bool LoadVocabFromFile(const std::string& VocabFilePath, bool bInLowercase = false);

	/** Loads vocabulary directly from a vector of UTF-8 token strings (useful for unit tests). */
	bool LoadVocabFromList(const std::vector<std::string>& Tokens, bool bInLowercase = false);

	/** Returns true if vocabulary is loaded and ready. */
	bool IsLoaded() const { return !Vocab.empty(); }

	int32_t GetVocabSize() const { return static_cast<int32_t>(Vocab.size()); }

	/**
	 * Encodes UTF-8 text into [CLS] ... [SEP] int64 token IDs (truncated to MaxLength).
	 */
	void EncodeUTF8(
		const std::string& TextUTF8,
		std::vector<int64_t>& OutInputIds,
		std::vector<int64_t>& OutAttentionMask,
		int32_t MaxLength = 64
	) const;

private:
	std::unordered_map<std::string, int64_t> Vocab;
	bool bLowercase = false;
	int64_t ClsTokenId = 2;
	int64_t SepTokenId = 3;
	int64_t UnkTokenId = 1;

	static std::vector<uint32_t> DecodeUTF8(const std::string& Str);
	static std::string EncodeUTF8Codepoints(const std::vector<uint32_t>& Codepoints, size_t Start, size_t End);
	static bool IsWhitespaceCP(uint32_t CP);
	static bool IsControlCP(uint32_t CP);
	static bool IsPunctuationCP(uint32_t CP);
	static uint32_t ToLowerCP(uint32_t CP);
	static std::vector<uint32_t> NormalizeCodepoints(const std::vector<uint32_t>& InCP, bool bDoLowercase);
	static std::vector<std::vector<uint32_t>> PreTokenize(const std::vector<uint32_t>& NormCP);
	void WordPieceTokenizeWord(const std::vector<uint32_t>& WordCP, std::vector<int64_t>& OutIds) const;
};
