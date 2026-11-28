// Copyright (c) 2026 NIR Project. All Rights Reserved.
// Lightweight Unreal Engine 5 API Mock for Standalone C++ Plugin Verification with GCC / Clang.

#pragma once

#define NIR_IS_MOCK_TEST 1

#include <iostream>
#include <string>
#include <vector>
#include <map>
#include <algorithm>
#include <cwctype>
#include <cassert>
#include <cstdarg>
#include <sstream>
#include <functional>
#include <cmath>

using uint8 = unsigned char;
using int32 = int;
using uint32 = unsigned int;
using TCHAR = wchar_t;

enum class ESearchCase { CaseSensitive, IgnoreCase };
enum ELevelTick { LEVELTICK_All };

class UObject {};
class UPrimaryDataAsset : public UObject {};
class UGameInstanceSubsystem : public UObject
{
public:
	virtual void Initialize(void*) {}
	virtual void Deinitialize() {}
};
struct FSubsystemCollectionBase {};
struct FActorComponentTickFunction {};

struct FVector
{
	float X = 0.0f;
	float Y = 0.0f;
	float Z = 0.0f;
	FVector() = default;
	FVector(float InX, float InY, float InZ) : X(InX), Y(InY), Z(InZ) {}
	FVector operator-(const FVector& O) const { return FVector(X - O.X, Y - O.Y, Z - O.Z); }
	FVector operator+(const FVector& O) const { return FVector(X + O.X, Y + O.Y, Z + O.Z); }
	FVector operator*(float S) const { return FVector(X * S, Y * S, Z * S); }
	float Size() const { return std::sqrt(X * X + Y * Y + Z * Z); }
	float Size2D() const { return std::sqrt(X * X + Y * Y); }
	FVector GetSafeNormal() const
	{
		float Len = Size();
		return (Len > 1e-6f) ? FVector(X / Len, Y / Len, Z / Len) : FVector(0, 0, 0);
	}
	FVector GetSafeNormal2D() const
	{
		float Len = Size2D();
		return (Len > 1e-6f) ? FVector(X / Len, Y / Len, 0.0f) : FVector(0, 0, 0);
	}
	static float DotProduct(const FVector& A, const FVector& B) { return A.X * B.X + A.Y * B.Y + A.Z * B.Z; }
	static float Dist(const FVector& A, const FVector& B) { return (A - B).Size(); }
	static float Dist2D(const FVector& A, const FVector& B) { return (A - B).Size2D(); }
};

struct FLinearColor
{
	float R = 1.0f, G = 1.0f, B = 1.0f, A = 1.0f;
	FLinearColor() = default;
	FLinearColor(float InR, float InG, float InB, float InA = 1.0f) : R(InR), G(InG), B(InB), A(InA) {}
};

struct FRotator
{
	float Pitch = 0.0f;
	float Yaw = 0.0f;
	float Roll = 0.0f;
	FRotator() = default;
	FRotator(float InPitch, float InYaw, float InRoll) : Pitch(InPitch), Yaw(InYaw), Roll(InRoll) {}
};

class UAnimMontage : public UObject
{
public:
	std::wstring DebugName;
};

class UAnimInstance : public UObject
{
public:
	virtual void NativeInitializeAnimation() {}
	virtual void NativeUpdateAnimation(float) {}
};

template<typename K, typename V>
class TMap
{
private:
	std::map<K, V> Data;

public:
	void Add(const K& Key, const V& Val) { Data[Key] = Val; }
	V* Find(const K& Key)
	{
		auto It = Data.find(Key);
		return (It != Data.end()) ? &It->second : nullptr;
	}
	const V* Find(const K& Key) const
	{
		auto It = Data.find(Key);
		return (It != Data.end()) ? &It->second : nullptr;
	}
	void Empty() { Data.clear(); }
	int32 Num() const { return static_cast<int32>(Data.size()); }
};

namespace EEndPlayReason
{
	enum Type { Destroyed, LevelTransition, EndPlayInEditor, RemovedFromWorld, Quit };
}

template<typename T>
struct TSubclassOf
{
	void* ClassPtr = nullptr;
	explicit operator bool() const { return ClassPtr != nullptr; }
};

class AActor;

class UActorComponent : public UObject
{
public:
	struct FTick
	{
		bool bCanEverTick = false;
	} PrimaryComponentTick;

	virtual void BeginPlay() {}
	virtual void EndPlay(const EEndPlayReason::Type) {}
	virtual void TickComponent(float, ELevelTick, FActorComponentTickFunction*) {}
	AActor* GetOwner() const { return nullptr; }
};

class AActor : public UObject
{
public:
	struct FTick
	{
		bool bCanEverTick = false;
	} PrimaryActorTick;

	virtual void BeginPlay() {}

	template<typename T>
	T* FindComponentByClass() const { return nullptr; }
};

#define UENUM(...)
#define UMETA(...)
#define USTRUCT(...)
#define GENERATED_BODY() using Super = UActorComponent;
#define UPROPERTY(...)
#define UCLASS(...)
#define UFUNCTION(...)
#define DECLARE_DYNAMIC_MULTICAST_DELEGATE(Name) \
	struct Name { \
		std::vector<std::function<void()>> Callbacks; \
		template<typename TCallable> \
		void AddLambda(TCallable&& Cb) { Callbacks.push_back(Cb); } \
		void Broadcast() { for (auto& c : Callbacks) c(); } \
	};
#define DECLARE_DYNAMIC_MULTICAST_DELEGATE_OneParam(Name, T1, P1) \
	struct Name { \
		std::vector<std::function<void(T1)>> Callbacks; \
		template<typename TCallable> \
		void AddLambda(TCallable&& Cb) { Callbacks.push_back(Cb); } \
		void Broadcast(T1 Val) { for (auto& c : Callbacks) c(Val); } \
	};
#define DECLARE_DYNAMIC_MULTICAST_DELEGATE_TwoParams(Name, T1, P1, T2, P2) \
	struct Name { \
		std::vector<std::function<void(T1, T2)>> Callbacks; \
		template<typename TCallable> \
		void AddLambda(TCallable&& Cb) { Callbacks.push_back(Cb); } \
		void Broadcast(T1 A, T2 B) { for (auto& c : Callbacks) c(A, B); } \
	};
#define DECLARE_DYNAMIC_MULTICAST_DELEGATE_ThreeParams(Name, T1, P1, T2, P2, T3, P3) \
	struct Name { \
		std::vector<std::function<void(T1, T2, T3)>> Callbacks; \
		template<typename TCallable> \
		void AddLambda(TCallable&& Cb) { Callbacks.push_back(Cb); } \
		void Broadcast(T1 A, T2 B, T3 C) { for (auto& c : Callbacks) c(A, B, C); } \
	};
#define DECLARE_DELEGATE_TwoParams(Name, T1, T2) \
	struct Name { \
		bool bIsBound = false; \
		std::function<void(T1, T2)> Func; \
		bool IsBound() const { return bIsBound; } \
		template<typename TCallable> \
		void BindLambda(TCallable&& Cb) { bIsBound = true; Func = Cb; } \
		void ExecuteIfBound(T1 A, T2 B) const { if (bIsBound && Func) Func(A, B); } \
	};
#define DECLARE_DELEGATE_OneParam(Name, T1) \
	struct Name { \
		bool bIsBound = false; \
		std::function<void(T1)> Func; \
		bool IsBound() const { return bIsBound; } \
		template<typename TClass, typename TFunc> \
		void BindUObject(TClass* Obj, TFunc InFunc) { \
			bIsBound = true; \
			Func = [Obj, InFunc](T1 Val) { (Obj->*InFunc)(Val); }; \
		} \
		template<typename TClass, typename TFunc> \
		static Name CreateUObject(TClass* Obj, TFunc InFunc) { \
			Name N; \
			N.BindUObject(Obj, InFunc); \
			return N; \
		} \
		void ExecuteIfBound(T1 Val) const { if (bIsBound && Func) Func(Val); } \
	};


#define DEFINE_LOG_CATEGORY(Cat)
#define DECLARE_LOG_CATEGORY_EXTERN(Cat, Level, All)
#define IMPLEMENT_MODULE(Class, Name)
#define NIRDECISIONENGINE_API
#define FORCEINLINE inline
#define UE_LOG(Cat, Level, Format, ...)

#ifndef TEXT
#define TEXT(x) L##x
#endif

#ifndef TCHAR_TO_UTF8
#define TCHAR_TO_UTF8(x) ""
#endif
#ifndef UTF8_TO_TCHAR
#define UTF8_TO_TCHAR(x) TEXT("")
#endif


template<typename T>
FORCEINLINE T&& MoveTemp(T& Val) { return static_cast<T&&>(Val); }

class FChar
{
public:
	static inline bool IsAlpha(TCHAR Ch)
	{
		return std::iswalpha(Ch) != 0;
	}
	static inline bool IsDigit(TCHAR Ch)
	{
		return std::iswdigit(Ch) != 0;
	}
	static inline bool IsWhitespace(TCHAR Ch)
	{
		return std::iswspace(Ch) != 0;
	}
	static inline TCHAR ToLower(TCHAR Ch)
	{
		if (Ch >= 0x0410 && Ch <= 0x042F)
		{
			return static_cast<TCHAR>(Ch + 0x20);
		}
		if (Ch == 0x0401)
		{
			return 0x0451;
		}
		return static_cast<TCHAR>(std::towlower(Ch));
	}
};

class FMath
{
public:
	template<typename T>
	static inline T Clamp(T Val, T Min, T Max)
	{
		return (Val < Min) ? Min : ((Val > Max) ? Max : Val);
	}
	template<typename T>
	static inline T Max(T A, T B)
	{
		return (A > B) ? A : B;
	}
	template<typename T>
	static inline T Min(T A, T B)
	{
		return (A < B) ? A : B;
	}
	template<typename T>
	static inline T Abs(T Val)
	{
		return (Val < static_cast<T>(0)) ? -Val : Val;
	}
	static inline int32 RoundToInt(float Val)
	{
		return static_cast<int32>(std::lround(Val));
	}
	static inline float DegreesToRadians(float Deg)
	{
		return Deg * (3.14159265358979323846f / 180.0f);
	}
	static inline float RadiansToDegrees(float Rad)
	{
		return Rad * (180.0f / 3.14159265358979323846f);
	}
	static inline float Cos(float Rad)
	{
		return std::cos(Rad);
	}
	static inline float Sin(float Rad)
	{
		return std::sin(Rad);
	}
	static inline float FRand()
	{
		static unsigned int Seed = 42;
		Seed = Seed * 1103515245u + 12345u;
		return static_cast<float>((Seed >> 16) & 0x7FFF) / 32768.0f;
	}
};

template<typename T>
class TArray
{
private:
	std::vector<T> Data;

public:
	TArray() = default;
	TArray(std::initializer_list<T> List) : Data(List) {}

	int32 Num() const { return static_cast<int32>(Data.size()); }
	void SetNum(int32 NewNum) { Data.resize(NewNum); }
	void Add(const T& Item) { Data.push_back(Item); }
	void RemoveAt(int32 Index) { if (IsValidIndex(Index)) Data.erase(Data.begin() + Index); }
	void Empty() { Data.clear(); }
	bool IsValidIndex(int32 Idx) const { return Idx >= 0 && Idx < Num(); }

	void Init(const T& Value, int32 Count)
	{
		Data.assign(Count, Value);
	}

	T& operator[](int32 Index) { return Data[Index]; }
	const T& operator[](int32 Index) const { return Data[Index]; }

	T* GetData() { return Data.data(); }
	const T* GetData() const { return Data.data(); }

	auto begin() { return Data.begin(); }
	auto end() { return Data.end(); }
	auto begin() const { return Data.begin(); }
	auto end() const { return Data.end(); }
};

class FString
{
private:
	std::wstring Str;

public:
	FString() = default;
	FString(const TCHAR* InStr) : Str(InStr ? InStr : L"") {}
	FString(const std::wstring& InStr) : Str(InStr) {}
	FString(std::wstring&& InStr) : Str(std::move(InStr)) {}

	int32 Len() const { return static_cast<int32>(Str.length()); }
	bool IsEmpty() const { return Str.empty(); }

	const TCHAR* operator*() const { return Str.c_str(); }

	TCHAR operator[](int32 Index) const { return Str[Index]; }
	TCHAR& operator[](int32 Index) { return Str[Index]; }

	FString TrimStartAndEnd() const
	{
		if (Str.empty()) return FString();
		size_t start = 0;
		while (start < Str.length() && FChar::IsWhitespace(Str[start])) ++start;
		if (start == Str.length()) return FString();
		size_t end = Str.length() - 1;
		while (end > start && FChar::IsWhitespace(Str[end])) --end;
		return FString(Str.substr(start, end - start + 1));
	}

	FString ToLower() const
	{
		std::wstring Res = Str;
		for (auto& Ch : Res)
		{
			Ch = FChar::ToLower(Ch);
		}
		return FString(std::move(Res));
	}

	bool StartsWith(const FString& Prefix) const
	{
		if (Prefix.Len() > Len()) return false;
		return Str.compare(0, Prefix.Len(), Prefix.Str) == 0;
	}

	bool EndsWith(const FString& Suffix) const
	{
		if (Suffix.Len() > Len()) return false;
		return Str.compare(Len() - Suffix.Len(), Suffix.Len(), Suffix.Str) == 0;
	}

	bool Contains(const TCHAR* SubStr) const
	{
		if (!SubStr) return true;
		return Str.find(SubStr) != std::wstring::npos;
	}

	bool Contains(const FString& SubStr) const
	{
		return Str.find(SubStr.Str) != std::wstring::npos;
	}

	FString Replace(const TCHAR* From, const TCHAR* To) const
	{
		if (!From || !*From) return *this;
		std::wstring Res = Str;
		std::wstring FromStr(From);
		std::wstring ToStr(To ? To : L"");
		size_t Pos = 0;
		while ((Pos = Res.find(FromStr, Pos)) != std::wstring::npos)
		{
			Res.replace(Pos, FromStr.length(), ToStr);
			Pos += ToStr.length();
		}
		return FString(std::move(Res));
	}

	bool Equals(const FString& Other, ESearchCase SearchCase = ESearchCase::CaseSensitive) const
	{
		if (SearchCase == ESearchCase::CaseSensitive)
		{
			return Str == Other.Str;
		}
		if (Len() != Other.Len()) return false;
		return ToLower().Str == Other.ToLower().Str;
	}

	void ParseIntoArray(TArray<FString>& OutArray, const TCHAR* Delim, bool bCullEmpty) const
	{
		OutArray.Empty();
		if (Str.empty()) return;
		std::wstring D = Delim ? Delim : L" ";
		size_t pos = 0;
		while (pos < Str.length())
		{
			size_t found = Str.find_first_of(D, pos);
			if (found == std::wstring::npos)
			{
				std::wstring token = Str.substr(pos);
				if (!bCullEmpty || !token.empty())
				{
					OutArray.Add(FString(token));
				}
				break;
			}
			else
			{
				std::wstring token = Str.substr(pos, found - pos);
				if (!bCullEmpty || !token.empty())
				{
					OutArray.Add(FString(token));
				}
				pos = found + 1;
			}
		}
	}

	int32 ParseIntoArrayWS(TArray<FString>& OutArray, const TCHAR* ExtraDelimiters = nullptr, bool bCullEmpty = true) const
	{
		OutArray.Empty();
		if (Str.empty()) return 0;
		std::wstring Extras = ExtraDelimiters ? ExtraDelimiters : L"";
		size_t pos = 0;
		while (pos < Str.length())
		{
			while (pos < Str.length() && (FChar::IsWhitespace(Str[pos]) || Extras.find(Str[pos]) != std::wstring::npos))
			{
				++pos;
			}
			if (pos >= Str.length()) break;
			size_t start = pos;
			while (pos < Str.length() && !(FChar::IsWhitespace(Str[pos]) || Extras.find(Str[pos]) != std::wstring::npos))
			{
				++pos;
			}
			std::wstring token = Str.substr(start, pos - start);
			if (!bCullEmpty || !token.empty())
			{
				OutArray.Add(FString(token));
			}
		}
		return OutArray.Num();
	}

	static FString Printf(const TCHAR* Fmt, ...)
	{
		wchar_t Buffer[1024];
		va_list Args;
		va_start(Args, Fmt);
		vswprintf(Buffer, sizeof(Buffer) / sizeof(wchar_t), Fmt, Args);
		va_end(Args);
		return FString(Buffer);
	}

	bool operator==(const FString& Other) const { return Str == Other.Str; }
	bool operator!=(const FString& Other) const { return Str != Other.Str; }
	FString operator+(const FString& Other) const { return FString(Str + Other.Str); }
	FString& operator+=(const FString& Other) { Str += Other.Str; return *this; }
	FString& operator+=(const TCHAR* Other) { if (Other) Str += Other; return *this; }
	FString& operator+=(TCHAR Ch) { Str.push_back(Ch); return *this; }
	void AppendChar(TCHAR Ch) { Str.push_back(Ch); }
};

class FName
{
private:
	FString Str;
public:
	FName() = default;
	FName(const TCHAR* InStr) : Str(InStr) {}
	FName(const FString& InStr) : Str(InStr) {}
	FString ToString() const { return Str; }
	bool IsNone() const { return Str.IsEmpty() || Str == TEXT("None"); }
	bool operator==(const FName& O) const { return Str.Equals(O.Str, ESearchCase::IgnoreCase); }
	bool operator!=(const FName& O) const { return !(*this == O); }
};

class FText
{
private:
	FString Str;
public:
	FText() = default;
	explicit FText(const FString& InStr) : Str(InStr) {}
	static FText FromString(const FString& InStr) { return FText(InStr); }
	static FText GetEmpty() { return FText(); }
	FString ToString() const { return Str; }
	bool IsEmpty() const { return Str.IsEmpty(); }
	bool operator==(const FText& O) const { return Str == O.Str; }
};

class FPlatformTime
{
public:
	static double Seconds() { return 0.0; }
};
