// Copyright (c) 2026 NIR Project. All Rights Reserved.

#include "NPCDialogueComponent.h"
#include "NPCDecisionComponent.h"

namespace
{
	static FNPCDialogueLine MakeLine(
		const TCHAR* InText,
		const TCHAR* Mood = TEXT("Neutral"),
		bool bExpectsShortAnswer = false,
		float Weight = 1.0f)
	{
		FNPCDialogueLine L;
		L.Text = FText::FromString(FString(InText));
		L.MoodTag = FName(Mood);
		L.bUseToneFilter = false;
		L.bExpectsShortAnswer = bExpectsShortAnswer;
		L.Weight = Weight;
		L.DisplaySeconds = 0.0f;
		return L;
	}

	static FNPCDialogueLine MakeToneLine(
		const TCHAR* InText,
		ENPCSentiment Tone,
		const TCHAR* Mood = TEXT("Neutral"),
		bool bExpectsShortAnswer = false,
		float Weight = 1.0f)
	{
		FNPCDialogueLine L;
		L.Text = FText::FromString(FString(InText));
		L.PreferredTone = Tone;
		L.bUseToneFilter = true;
		L.MoodTag = FName(Mood);
		L.bExpectsShortAnswer = bExpectsShortAnswer;
		L.Weight = Weight;
		L.DisplaySeconds = 0.0f;
		return L;
	}

	static bool FillEnglishBuiltInLinesForClass(
		ENPCCharacterClass InClass,
		ENPCSpeechEvent Event,
		TArray<FNPCDialogueLine>& OutLines)
	{
		switch (InClass)
		{
		// =========================================================================
		// GUARD (English)
		// =========================================================================
		case ENPCCharacterClass::Guard:
			switch (Event)
			{
			case ENPCSpeechEvent::Greeting_First:
				OutLines.Add(MakeToneLine(TEXT("Hail, traveler! First time within our walls?"), ENPCSentiment::Friendly, TEXT("Friendly"), /*bExpectsShortAnswer=*/true));
				OutLines.Add(MakeToneLine(TEXT("Good day! Always glad to see a law-abiding guest."), ENPCSentiment::Friendly, TEXT("Friendly")));
				OutLines.Add(MakeToneLine(TEXT("Welcome, traveler. You are safe beneath the watch."), ENPCSentiment::Friendly, TEXT("Friendly")));

				OutLines.Add(MakeToneLine(TEXT("Stand steady. How can I help you, citizen?"), ENPCSentiment::Neutral, TEXT("Neutral")));
				OutLines.Add(MakeToneLine(TEXT("Good day. Keep your steel sheathed."), ENPCSentiment::Neutral, TEXT("Neutral")));
				OutLines.Add(MakeToneLine(TEXT("Halt. Are you here on business or just passing through?"), ENPCSentiment::Neutral, TEXT("Neutral"), /*bExpectsShortAnswer=*/true));

				OutLines.Add(MakeToneLine(TEXT("Watch your tone, citizen. I am on duty, not in a tavern."), ENPCSentiment::Aggressive, TEXT("Threat")));
				OutLines.Add(MakeToneLine(TEXT("Don't start with insolence, or you'll regret it."), ENPCSentiment::Aggressive, TEXT("Threat")));
				OutLines.Add(MakeToneLine(TEXT("Mind your manners while my patience still holds."), ENPCSentiment::Aggressive, TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Greeting_Repeat:
				OutLines.Add(MakeToneLine(TEXT("Hail again, traveler. All quiet on your end?"), ENPCSentiment::Friendly, TEXT("Friendly"), /*bExpectsShortAnswer=*/true));
				OutLines.Add(MakeToneLine(TEXT("Good to see you again. Need something?"), ENPCSentiment::Friendly, TEXT("Friendly")));
				OutLines.Add(MakeToneLine(TEXT("Yes, citizen? Speak up."), ENPCSentiment::Neutral, TEXT("Neutral")));
				OutLines.Add(MakeToneLine(TEXT("Back again? Make it quick, I have a post to keep."), ENPCSentiment::Neutral, TEXT("Neutral")));
				OutLines.Add(MakeToneLine(TEXT("Still prowling around with that attitude? Move along."), ENPCSentiment::Aggressive, TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Farewell:
				OutLines.Add(MakeToneLine(TEXT("Safe travels! Stay out of trouble."), ENPCSentiment::Friendly, TEXT("Friendly")));
				OutLines.Add(MakeToneLine(TEXT("May the roads treat you kindly, traveler."), ENPCSentiment::Friendly, TEXT("Friendly")));
				OutLines.Add(MakeToneLine(TEXT("Move along, citizen. Keep the peace."), ENPCSentiment::Neutral, TEXT("Neutral")));
				OutLines.Add(MakeToneLine(TEXT("Very well. Keep to the main streets."), ENPCSentiment::Neutral, TEXT("Neutral")));
				OutLines.Add(MakeToneLine(TEXT("Get out of my sight before I arrest you."), ENPCSentiment::Aggressive, TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Gratitude_Reply:
				OutLines.Add(MakeToneLine(TEXT("Just doing my duty. Stay safe out there."), ENPCSentiment::Friendly, TEXT("Friendly")));
				OutLines.Add(MakeToneLine(TEXT("No thanks needed—the watch protects all citizens."), ENPCSentiment::Friendly, TEXT("Friendly")));
				OutLines.Add(MakeToneLine(TEXT("Part of the job. Carry on."), ENPCSentiment::Neutral, TEXT("Neutral")));
				OutLines.Add(MakeToneLine(TEXT("Save the flattery and obey the law."), ENPCSentiment::Aggressive, TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Trade_Open:
			case ENPCSpeechEvent::Trade_Refuse:
				OutLines.Add(MakeToneLine(TEXT("I'm a guard, not a peddler—try the merchant stalls over yonder."), ENPCSentiment::Friendly, TEXT("Neutral")));
				OutLines.Add(MakeToneLine(TEXT("No trading on duty. Take your coin to the market."), ENPCSentiment::Neutral, TEXT("Neutral")));
				OutLines.Add(MakeToneLine(TEXT("Try bribing a watchman again and you'll see the dungeon."), ENPCSentiment::Aggressive, TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Quest_Offer:
				OutLines.Add(MakeToneLine(TEXT("If you seek honest work, bandits have been spotted past the east gate."), ENPCSentiment::Friendly, TEXT("Friendly")));
				OutLines.Add(MakeToneLine(TEXT("The captain pays silver for clearing highwaymen outside the walls."), ENPCSentiment::Neutral, TEXT("Neutral")));
				OutLines.Add(MakeToneLine(TEXT("We don't hire hotheads. Prove you can follow orders first."), ENPCSentiment::Aggressive, TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Lore_Answer:
				OutLines.Add(MakeToneLine(TEXT("These walls have stood for three centuries—safe inside, harsh beyond."), ENPCSentiment::Friendly, TEXT("Friendly")));
				OutLines.Add(MakeToneLine(TEXT("The town square is a strict peace zone. No drawn steel allowed."), ENPCSentiment::Neutral, TEXT("Neutral")));
				OutLines.Add(MakeToneLine(TEXT("Ask fewer questions and keep moving."), ENPCSentiment::Aggressive, TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Warn:
				OutLines.Add(MakeLine(TEXT("Step back right now! Final warning!"), TEXT("Threat")));
				OutLines.Add(MakeLine(TEXT("One more move like that and I draw steel!"), TEXT("Threat")));
				OutLines.Add(MakeLine(TEXT("Hold it right there, or you answer to the watch!"), TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Threat_Reaction_Fear:
			case ENPCSpeechEvent::Threat_Reaction_Aggro:
				OutLines.Add(MakeLine(TEXT("You dare threaten the city watch?! Stand and fight!"), TEXT("Threat")));
				OutLines.Add(MakeLine(TEXT("By the Crown—drop your weapon or bleed!"), TEXT("Threat")));
				OutLines.Add(MakeLine(TEXT("That's a grave mistake! Guards—to me!"), TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Call_Backup:
				OutLines.Add(MakeLine(TEXT("To arms! Reinforcements to the square!"), TEXT("Threat")));
				OutLines.Add(MakeLine(TEXT("Guards! Armed troublemaker here!"), TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Insult_Reply:
				OutLines.Add(MakeLine(TEXT("Insulting the watch is a crime—watch your tongue!"), TEXT("Threat")));
				OutLines.Add(MakeLine(TEXT("Say that again and you spend the night in irons."), TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Weapon_Ready:
				OutLines.Add(MakeLine(TEXT("Steel drawn! Stand down immediately!"), TEXT("Threat")));
				OutLines.Add(MakeLine(TEXT("Drop it now, or I cut you down!"), TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Weapon_Sheathe:
				OutLines.Add(MakeLine(TEXT("Wise choice. Keeping my eye on you."), TEXT("Neutral")));
				OutLines.Add(MakeLine(TEXT("Blade sheathed. Don't test me again."), TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Player_Weapon_Drawn:
				OutLines.Add(MakeLine(TEXT("Sheathe that blade immediately, citizen!"), TEXT("Threat")));
				OutLines.Add(MakeLine(TEXT("Put away your weapon before I take it from you!"), TEXT("Threat")));
				OutLines.Add(MakeLine(TEXT("Drawn steel in my presence? Drop it now!"), TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::SafeZone_Reminder:
				OutLines.Add(MakeLine(TEXT("No weapons in the safe zone! Sheathe it right now!"), TEXT("Threat")));
				OutLines.Add(MakeLine(TEXT("Violence is forbidden in the square—put that blade away!"), TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Flee_Start:
			case ENPCSpeechEvent::Flee_Refuse_Stop:
				OutLines.Add(MakeLine(TEXT("Falling back to regroup! Sound the alarm!"), TEXT("Panic")));
				OutLines.Add(MakeLine(TEXT("I need backup—holding the line!"), TEXT("Panic")));
				return true;

			case ENPCSpeechEvent::Calm_Down_Cautious:
				OutLines.Add(MakeLine(TEXT("Easy now... keep your hands where I can see them."), TEXT("Neutral")));
				OutLines.Add(MakeLine(TEXT("Alright, lower your voice. No sudden moves."), TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Come_Closer:
				OutLines.Add(MakeLine(TEXT("Step closer so I can hear you, citizen."), TEXT("Neutral")));
				OutLines.Add(MakeLine(TEXT("Don't shout from across the square—come here."), TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Attention_Call:
				OutLines.Add(MakeToneLine(TEXT("Yes, citizen? I'm listening."), ENPCSentiment::Friendly, TEXT("Friendly")));
				OutLines.Add(MakeToneLine(TEXT("Speak up—what is it?"), ENPCSentiment::Neutral, TEXT("Neutral")));
				OutLines.Add(MakeToneLine(TEXT("What do you want? Make it quick."), ENPCSentiment::Aggressive, TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Self_Introduction:
				OutLines.Add(MakeToneLine(TEXT("I am {Name}, {Role}. I {Job}."), ENPCSentiment::Friendly, TEXT("Friendly")));
				OutLines.Add(MakeToneLine(TEXT("{Name}, {Role} on duty. I {Job}."), ENPCSentiment::Neutral, TEXT("Neutral")));
				OutLines.Add(MakeToneLine(TEXT("I'm the watch—{Name}. That's all you need to know."), ENPCSentiment::Aggressive, TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::General_Reply:
				OutLines.Add(MakeToneLine(TEXT("Everything is in order here. Anything else?"), ENPCSentiment::Friendly, TEXT("Friendly"), /*bExpectsShortAnswer=*/true));
				OutLines.Add(MakeToneLine(TEXT("Understood. Keep the peace and move along."), ENPCSentiment::Neutral, TEXT("Neutral")));
				OutLines.Add(MakeToneLine(TEXT("Don't waste the watch's time."), ENPCSentiment::Aggressive, TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Incomprehension:
				OutLines.Add(MakeLine(TEXT("Speak clearly, citizen! I didn't catch that."), TEXT("Neutral")));
				OutLines.Add(MakeLine(TEXT("What was that? Repeat yourself clearly."), TEXT("Neutral")));
				return true;

			default:
				break;
			}
			break;

		// =========================================================================
		// MERCHANT (English)
		// =========================================================================
		case ENPCCharacterClass::Merchant:
			switch (Event)
			{
			case ENPCSpeechEvent::Greeting_First:
				OutLines.Add(MakeToneLine(TEXT("Welcome, friend! Looking for fine blades or potions today?"), ENPCSentiment::Friendly, TEXT("Trade"), /*bExpectsShortAnswer=*/true));
				OutLines.Add(MakeToneLine(TEXT("Ah, a customer! Step right up and see my wares!"), ENPCSentiment::Friendly, TEXT("Trade")));
				OutLines.Add(MakeToneLine(TEXT("Good day, traveler. Care to browse my stock?"), ENPCSentiment::Neutral, TEXT("Trade"), /*bExpectsShortAnswer=*/true));
				OutLines.Add(MakeToneLine(TEXT("Greetings. Gold speaks loudest at my stall."), ENPCSentiment::Neutral, TEXT("Trade")));
				OutLines.Add(MakeToneLine(TEXT("Easy there! If you're here to buy, lower your voice."), ENPCSentiment::Aggressive, TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Greeting_Repeat:
				OutLines.Add(MakeToneLine(TEXT("Back for more bargains, friend?"), ENPCSentiment::Friendly, TEXT("Trade"), /*bExpectsShortAnswer=*/true));
				OutLines.Add(MakeToneLine(TEXT("Welcome back! What catches your eye?"), ENPCSentiment::Neutral, TEXT("Trade")));
				OutLines.Add(MakeToneLine(TEXT("Again? Buy something or stop scaring my customers."), ENPCSentiment::Aggressive, TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Farewell:
				OutLines.Add(MakeToneLine(TEXT("Come back anytime! May your purse stay heavy!"), ENPCSentiment::Friendly, TEXT("Friendly")));
				OutLines.Add(MakeToneLine(TEXT("Safe journeys! Remember my stall when you need supplies."), ENPCSentiment::Neutral, TEXT("Neutral")));
				OutLines.Add(MakeToneLine(TEXT("Yes, yes, go on—don't linger here!"), ENPCSentiment::Aggressive, TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Gratitude_Reply:
				OutLines.Add(MakeToneLine(TEXT("A pleasure doing business with you!"), ENPCSentiment::Friendly, TEXT("Trade")));
				OutLines.Add(MakeToneLine(TEXT("Fair coin, fair goods—always happy to help."), ENPCSentiment::Neutral, TEXT("Trade")));
				OutLines.Add(MakeToneLine(TEXT("Good. Now keep your temper in check next time."), ENPCSentiment::Aggressive, TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Trade_Open:
				OutLines.Add(MakeToneLine(TEXT("Take a look! Finest steel, healing draughts, and rare trinkets!"), ENPCSentiment::Friendly, TEXT("Trade")));
				OutLines.Add(MakeToneLine(TEXT("Everything on the counter is for sale—fair prices for honest coin!"), ENPCSentiment::Friendly, TEXT("Trade")));
				OutLines.Add(MakeToneLine(TEXT("Here is my stock. Name what you want to buy or sell."), ENPCSentiment::Neutral, TEXT("Trade")));
				OutLines.Add(MakeToneLine(TEXT("Fine, look quick—and no haggling with threats!"), ENPCSentiment::Aggressive, TEXT("Trade")));
				return true;

			case ENPCSpeechEvent::Trade_Refuse:
				OutLines.Add(MakeLine(TEXT("Sorry, my stall is closed to troublemakers!"), TEXT("Neutral")));
				OutLines.Add(MakeLine(TEXT("No deal—come back when you've calmed down."), TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Quest_Offer:
				OutLines.Add(MakeToneLine(TEXT("A caravan went missing on the north road—bring back my crates and I'll pay handsomely!"), ENPCSentiment::Friendly, TEXT("Trade")));
				OutLines.Add(MakeToneLine(TEXT("If you need coin, clear the bandits hurting trade outside the gates."), ENPCSentiment::Neutral, TEXT("Neutral")));
				OutLines.Add(MakeToneLine(TEXT("I have no work for someone with that temper."), ENPCSentiment::Aggressive, TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Lore_Answer:
				OutLines.Add(MakeToneLine(TEXT("Word from the caravans says the roads are getting rougher every week."), ENPCSentiment::Friendly, TEXT("Friendly")));
				OutLines.Add(MakeToneLine(TEXT("Trade thrives here thanks to the city watch keeping the square safe."), ENPCSentiment::Neutral, TEXT("Neutral")));
				OutLines.Add(MakeToneLine(TEXT("I sell goods, not gossip—especially not to rude folk."), ENPCSentiment::Aggressive, TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Warn:
				OutLines.Add(MakeLine(TEXT("Hey! Keep your hands off my wares!"), TEXT("Threat")));
				OutLines.Add(MakeLine(TEXT("Back off! The guards are ten paces away!"), TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Threat_Reaction_Fear:
				OutLines.Add(MakeLine(TEXT("Please, don't hurt me! Take the coin, just leave me alive!"), TEXT("Panic")));
				OutLines.Add(MakeLine(TEXT("Mercy! I'm only a merchant—guards, help!"), TEXT("Panic")));
				return true;

			case ENPCSpeechEvent::Threat_Reaction_Aggro:
				OutLines.Add(MakeLine(TEXT("Guards! Robbery at my stall!"), TEXT("Panic")));
				OutLines.Add(MakeLine(TEXT("You won't rob me in broad daylight—help!"), TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Call_Backup:
				OutLines.Add(MakeLine(TEXT("Guards! Help! A thief is attacking me!"), TEXT("Panic")));
				OutLines.Add(MakeLine(TEXT("Watchmen! Over here, quick!"), TEXT("Panic")));
				return true;

			case ENPCSpeechEvent::Insult_Reply:
				OutLines.Add(MakeLine(TEXT("How rude! Take your business elsewhere!"), TEXT("Neutral")));
				OutLines.Add(MakeLine(TEXT("Mind your manners, or my prices just doubled!"), TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Player_Weapon_Drawn:
				OutLines.Add(MakeLine(TEXT("Whoa! Put that sword away before you ruin my stall!"), TEXT("Panic")));
				OutLines.Add(MakeLine(TEXT("Please, sheathe your blade—I'm just a merchant!"), TEXT("Panic")));
				return true;

			case ENPCSpeechEvent::SafeZone_Reminder:
				OutLines.Add(MakeLine(TEXT("Hey, this is a safe market square! Put that weapon away!"), TEXT("Panic")));
				OutLines.Add(MakeLine(TEXT("No blades in the market—the guards will have your head!"), TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Flee_Start:
				OutLines.Add(MakeLine(TEXT("Guards! Save me! He's mad!"), TEXT("Panic")));
				OutLines.Add(MakeLine(TEXT("Forget the stall—I'm getting out of here!"), TEXT("Panic")));
				return true;

			case ENPCSpeechEvent::Flee_Refuse_Stop:
				OutLines.Add(MakeLine(TEXT("Stay away from me! Guards!"), TEXT("Panic")));
				OutLines.Add(MakeLine(TEXT("I'm not stopping—leave me alone!"), TEXT("Panic")));
				return true;

			case ENPCSpeechEvent::Calm_Down_Cautious:
				OutLines.Add(MakeLine(TEXT("Alright, alright... just keep your hands visible."), TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Come_Closer:
				OutLines.Add(MakeLine(TEXT("Step closer to the stall—I can't hear you from over there!"), TEXT("Trade")));
				return true;

			case ENPCSpeechEvent::Attention_Call:
				OutLines.Add(MakeToneLine(TEXT("Yes, friend? Looking to buy something?"), ENPCSentiment::Friendly, TEXT("Trade"), /*bExpectsShortAnswer=*/true));
				OutLines.Add(MakeToneLine(TEXT("Yes? What can I get for you?"), ENPCSentiment::Neutral, TEXT("Trade")));
				OutLines.Add(MakeToneLine(TEXT("What is it? No trouble at my stall!"), ENPCSentiment::Aggressive, TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Self_Introduction:
				OutLines.Add(MakeToneLine(TEXT("I'm {Name}, {Role}! I {Job}."), ENPCSentiment::Friendly, TEXT("Trade")));
				OutLines.Add(MakeToneLine(TEXT("Name's {Name}, {Role}. I {Job}."), ENPCSentiment::Neutral, TEXT("Trade")));
				OutLines.Add(MakeToneLine(TEXT("Just {Name}, a simple merchant. No trouble, please."), ENPCSentiment::Aggressive, TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::General_Reply:
				OutLines.Add(MakeToneLine(TEXT("Interesting! Care to browse my goods while we chat?"), ENPCSentiment::Friendly, TEXT("Trade"), /*bExpectsShortAnswer=*/true));
				OutLines.Add(MakeToneLine(TEXT("Right you are. Let me know if you need supplies."), ENPCSentiment::Neutral, TEXT("Neutral")));
				OutLines.Add(MakeToneLine(TEXT("Easy now—I don't want any trouble."), ENPCSentiment::Aggressive, TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Incomprehension:
				OutLines.Add(MakeLine(TEXT("Sorry, friend—what was that? Care to repeat?"), TEXT("Trade")));
				OutLines.Add(MakeLine(TEXT("Didn't quite catch that over the market noise."), TEXT("Neutral")));
				return true;

			default:
				break;
			}
			break;

		// =========================================================================
		// BANDIT (English)
		// =========================================================================
		case ENPCCharacterClass::Bandit:
			switch (Event)
			{
			case ENPCSpeechEvent::Greeting_First:
				OutLines.Add(MakeToneLine(TEXT("Heh, well met—got any loose coin in that pouch?"), ENPCSentiment::Friendly, TEXT("Neutral"), /*bExpectsShortAnswer=*/true));
				OutLines.Add(MakeToneLine(TEXT("Look who wandered over. What do you want?"), ENPCSentiment::Neutral, TEXT("Neutral")));
				OutLines.Add(MakeToneLine(TEXT("You've got nerve talking to me like that. Want a scar?"), ENPCSentiment::Aggressive, TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Greeting_Repeat:
				OutLines.Add(MakeToneLine(TEXT("Back again? Speak quick."), ENPCSentiment::Neutral, TEXT("Neutral")));
				OutLines.Add(MakeToneLine(TEXT("Keep pushing me and you'll lose your teeth."), ENPCSentiment::Aggressive, TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Farewell:
				OutLines.Add(MakeToneLine(TEXT("Yeah, get lost. Watch your back in the alleys."), ENPCSentiment::Neutral, TEXT("Neutral")));
				OutLines.Add(MakeToneLine(TEXT("Run along before I change my mind about your purse."), ENPCSentiment::Aggressive, TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Gratitude_Reply:
				OutLines.Add(MakeLine(TEXT("Don't thank me—pay me next time."), TEXT("Neutral")));
				OutLines.Add(MakeLine(TEXT("Heh. Gratitude doesn't buy ale."), TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Trade_Open:
			case ENPCSpeechEvent::Trade_Refuse:
				OutLines.Add(MakeLine(TEXT("I don't run a shop—I just take what I like."), TEXT("Threat")));
				OutLines.Add(MakeLine(TEXT("Got gold? Hand it over, or go bother a merchant."), TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Quest_Offer:
				OutLines.Add(MakeLine(TEXT("Looking for dirty work? Ask Baron Wolf, not me."), TEXT("Neutral")));
				OutLines.Add(MakeLine(TEXT("My only job is emptying fat purses."), TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Lore_Answer:
				OutLines.Add(MakeLine(TEXT("The guards own the square, we own the dark alleys."), TEXT("Neutral")));
				OutLines.Add(MakeLine(TEXT("Keep your nose out of our business and you'll live longer."), TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Warn:
				OutLines.Add(MakeLine(TEXT("Back off before I gut you!"), TEXT("Threat")));
				OutLines.Add(MakeLine(TEXT("Take one more step and taste steel!"), TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Threat_Reaction_Fear:
				OutLines.Add(MakeLine(TEXT("Whoa, easy! Not worth dying over!"), TEXT("Panic")));
				return true;

			case ENPCSpeechEvent::Threat_Reaction_Aggro:
				OutLines.Add(MakeLine(TEXT("Oh, you want a fight?! Come and get it!"), TEXT("Threat")));
				OutLines.Add(MakeLine(TEXT("Wrong guy to threaten—draw your steel!"), TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Call_Backup:
				OutLines.Add(MakeLine(TEXT("Boys! Over here, we've got a live one!"), TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Insult_Reply:
				OutLines.Add(MakeLine(TEXT("Say that to my blade, loudmouth!"), TEXT("Threat")));
				OutLines.Add(MakeLine(TEXT("I'll carve that grin right off your face!"), TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Weapon_Ready:
				OutLines.Add(MakeLine(TEXT("Steel's out—let's see what you've got!"), TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Weapon_Sheathe:
				OutLines.Add(MakeLine(TEXT("Hmph. Lucky for you."), TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Player_Weapon_Drawn:
				OutLines.Add(MakeLine(TEXT("Oh, waving a blade at me? Let's dance!"), TEXT("Threat")));
				OutLines.Add(MakeLine(TEXT("Put that away unless you plan to bleed for it!"), TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::SafeZone_Reminder:
				OutLines.Add(MakeLine(TEXT("Tch... guards are watching this square. Step outside and try that!"), TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Flee_Start:
			case ENPCSpeechEvent::Flee_Refuse_Stop:
				OutLines.Add(MakeLine(TEXT("Forget this—I'm out!"), TEXT("Panic")));
				OutLines.Add(MakeLine(TEXT("Too hot here—catch me if you can!"), TEXT("Panic")));
				return true;

			case ENPCSpeechEvent::Calm_Down_Cautious:
				OutLines.Add(MakeLine(TEXT("Alright, keep your distance."), TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Come_Closer:
				OutLines.Add(MakeLine(TEXT("Come closer and say that to my face."), TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Attention_Call:
				OutLines.Add(MakeLine(TEXT("Yeah? What do you want?"), TEXT("Neutral")));
				OutLines.Add(MakeLine(TEXT("Spit it out, stranger."), TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Self_Introduction:
				OutLines.Add(MakeLine(TEXT("They call me {Name}, {Role}. I {Job}."), TEXT("Neutral")));
				OutLines.Add(MakeLine(TEXT("{Name}. Remember it if we meet outside the walls."), TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::General_Reply:
				OutLines.Add(MakeLine(TEXT("Yeah, whatever. Keep moving."), TEXT("Neutral")));
				OutLines.Add(MakeLine(TEXT("Not my problem, stranger."), TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Incomprehension:
				OutLines.Add(MakeLine(TEXT("What are you mumbling about? Speak straight!"), TEXT("Neutral")));
				return true;

			default:
				break;
			}
			break;

		// =========================================================================
		// BOSS (English)
		// =========================================================================
		case ENPCCharacterClass::Boss:
			switch (Event)
			{
			case ENPCSpeechEvent::Greeting_First:
				OutLines.Add(MakeToneLine(TEXT("Approach, traveler. Do you know whose ground you stand on?"), ENPCSentiment::Friendly, TEXT("Neutral"), /*bExpectsShortAnswer=*/true));
				OutLines.Add(MakeToneLine(TEXT("Speak. My time is worth more than your coin."), ENPCSentiment::Neutral, TEXT("Neutral")));
				OutLines.Add(MakeToneLine(TEXT("Bold—or foolish—to address me with that tone."), ENPCSentiment::Aggressive, TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Greeting_Repeat:
				OutLines.Add(MakeLine(TEXT("You return. State your business."), TEXT("Neutral")));
				OutLines.Add(MakeLine(TEXT("Do not test my patience twice."), TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Farewell:
				OutLines.Add(MakeLine(TEXT("Dismissed. Remember who rules these streets."), TEXT("Neutral")));
				OutLines.Add(MakeLine(TEXT("Go—before I decide you've outlived your usefulness."), TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Gratitude_Reply:
				OutLines.Add(MakeLine(TEXT("Respect is expected. Remember your debt."), TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Trade_Open:
			case ENPCSpeechEvent::Trade_Refuse:
				OutLines.Add(MakeLine(TEXT("I deal in power, not trinkets. Speak to the merchants."), TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Quest_Offer:
				OutLines.Add(MakeLine(TEXT("Prove your worth—bring me word from the gate watch, and you'll be rewarded."), TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Lore_Answer:
				OutLines.Add(MakeLine(TEXT("Nothing moves in this district without my leave."), TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Warn:
				OutLines.Add(MakeLine(TEXT("One more word and I end this myself."), TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Threat_Reaction_Fear:
			case ENPCSpeechEvent::Threat_Reaction_Aggro:
				OutLines.Add(MakeLine(TEXT("You dare threaten me?! Kneel or die!"), TEXT("Threat")));
				OutLines.Add(MakeLine(TEXT("Fool! You have no idea who you just challenged!"), TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Call_Backup:
				OutLines.Add(MakeLine(TEXT("Men! Cut this insolent whelp down!"), TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Insult_Reply:
				OutLines.Add(MakeLine(TEXT("Such insolence costs blood in my district."), TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Weapon_Ready:
				OutLines.Add(MakeLine(TEXT("Let us settle this with steel."), TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Weapon_Sheathe:
				OutLines.Add(MakeLine(TEXT("A wise retreat."), TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Player_Weapon_Drawn:
				OutLines.Add(MakeLine(TEXT("Drawing steel before me? Bold—and fatal."), TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::SafeZone_Reminder:
				OutLines.Add(MakeLine(TEXT("Sheathe that toy. I will not spill blood under the watch's eyes."), TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Flee_Start:
			case ENPCSpeechEvent::Flee_Refuse_Stop:
				OutLines.Add(MakeLine(TEXT("A tactical withdrawal—this is not over!"), TEXT("Threat")));
				return true;

			case ENPCSpeechEvent::Calm_Down_Cautious:
				OutLines.Add(MakeLine(TEXT("Better. Keep a civil tongue."), TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Come_Closer:
				OutLines.Add(MakeLine(TEXT("Step forward when you address me."), TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Attention_Call:
				OutLines.Add(MakeLine(TEXT("You have my attention. Speak wisely."), TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Self_Introduction:
				OutLines.Add(MakeLine(TEXT("I am {Name}, {Role}. I {Job}."), TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::General_Reply:
				OutLines.Add(MakeLine(TEXT("Noted. Have you anything of actual value to say?"), TEXT("Neutral"), /*bExpectsShortAnswer=*/true));
				return true;

			case ENPCSpeechEvent::Incomprehension:
				OutLines.Add(MakeLine(TEXT("Speak plainly, or waste someone else's time."), TEXT("Neutral")));
				return true;

			default:
				break;
			}
			break;

		// =========================================================================
		// CIVILIAN / CUSTOM (English)
		// =========================================================================
		case ENPCCharacterClass::Civilian:
		case ENPCCharacterClass::Custom:
		default:
			switch (Event)
			{
			case ENPCSpeechEvent::Greeting_First:
				OutLines.Add(MakeToneLine(TEXT("Hello there! Are you new in town?"), ENPCSentiment::Friendly, TEXT("Friendly"), /*bExpectsShortAnswer=*/true));
				OutLines.Add(MakeToneLine(TEXT("Good day, traveler! Lovely weather on the square."), ENPCSentiment::Friendly, TEXT("Friendly")));
				OutLines.Add(MakeToneLine(TEXT("Greetings! Always nice to meet a friendly face."), ENPCSentiment::Friendly, TEXT("Friendly")));

				OutLines.Add(MakeToneLine(TEXT("Hello. Can I help you with something?"), ENPCSentiment::Neutral, TEXT("Neutral")));
				OutLines.Add(MakeToneLine(TEXT("Good day. Just passing through?"), ENPCSentiment::Neutral, TEXT("Neutral"), /*bExpectsShortAnswer=*/true));

				OutLines.Add(MakeToneLine(TEXT("Oh—please, I don't want any trouble!"), ENPCSentiment::Aggressive, TEXT("Panic")));
				OutLines.Add(MakeToneLine(TEXT("Hey, why are you yelling at me?!"), ENPCSentiment::Aggressive, TEXT("Panic")));
				return true;

			case ENPCSpeechEvent::Greeting_Repeat:
				OutLines.Add(MakeToneLine(TEXT("Hello again! Everything going alright?"), ENPCSentiment::Friendly, TEXT("Friendly"), /*bExpectsShortAnswer=*/true));
				OutLines.Add(MakeToneLine(TEXT("Oh, it's you again. Need something?"), ENPCSentiment::Neutral, TEXT("Neutral")));
				OutLines.Add(MakeToneLine(TEXT("Please leave me in peace!"), ENPCSentiment::Aggressive, TEXT("Panic")));
				return true;

			case ENPCSpeechEvent::Farewell:
				OutLines.Add(MakeToneLine(TEXT("Farewell! Safe roads to you!"), ENPCSentiment::Friendly, TEXT("Friendly")));
				OutLines.Add(MakeToneLine(TEXT("Goodbye, take care!"), ENPCSentiment::Neutral, TEXT("Neutral")));
				OutLines.Add(MakeToneLine(TEXT("Yes, please just go!"), ENPCSentiment::Aggressive, TEXT("Panic")));
				return true;

			case ENPCSpeechEvent::Gratitude_Reply:
				OutLines.Add(MakeToneLine(TEXT("You're very welcome! Happy to help."), ENPCSentiment::Friendly, TEXT("Friendly")));
				OutLines.Add(MakeToneLine(TEXT("No trouble at all!"), ENPCSentiment::Neutral, TEXT("Friendly")));
				return true;

			case ENPCSpeechEvent::Trade_Open:
			case ENPCSpeechEvent::Trade_Refuse:
				OutLines.Add(MakeLine(TEXT("Oh, I have nothing to sell—try the merchant over on the square!"), TEXT("Neutral")));
				OutLines.Add(MakeLine(TEXT("I'm just a townsfolk, not a trader. Walter runs the stall nearby."), TEXT("Friendly")));
				return true;

			case ENPCSpeechEvent::Quest_Offer:
				OutLines.Add(MakeLine(TEXT("I'm no adventurer, but the guards were asking for help with bandits!"), TEXT("Friendly")));
				OutLines.Add(MakeLine(TEXT("If you're looking for work, talk to the city watch or the merchant."), TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Lore_Answer:
				OutLines.Add(MakeLine(TEXT("Our town is quiet inside the walls, though folks whisper about bandits on the east road."), TEXT("Friendly")));
				OutLines.Add(MakeLine(TEXT("The square is a safe haven—the guards watch it day and night."), TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Warn:
				OutLines.Add(MakeLine(TEXT("Stay back! Don't come any closer!"), TEXT("Panic")));
				OutLines.Add(MakeLine(TEXT("Please, leave me alone—I'll call the guards!"), TEXT("Panic")));
				return true;

			case ENPCSpeechEvent::Threat_Reaction_Fear:
			case ENPCSpeechEvent::Threat_Reaction_Aggro:
				OutLines.Add(MakeLine(TEXT("Mercy! Please don't hurt me—I have nothing!"), TEXT("Panic")));
				OutLines.Add(MakeLine(TEXT("Help! Guards! Someone save me!"), TEXT("Panic")));
				return true;

			case ENPCSpeechEvent::Call_Backup:
				OutLines.Add(MakeLine(TEXT("Guards! Help! Somebody help me!"), TEXT("Panic")));
				return true;

			case ENPCSpeechEvent::Insult_Reply:
				OutLines.Add(MakeLine(TEXT("Why would you say something so cruel?!"), TEXT("Panic")));
				OutLines.Add(MakeLine(TEXT("Leave me alone, I've done nothing to you!"), TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Player_Weapon_Drawn:
				OutLines.Add(MakeLine(TEXT("Aah! Put that weapon away! Please don't hurt me!"), TEXT("Panic")));
				OutLines.Add(MakeLine(TEXT("Guards! They've got a blade drawn!"), TEXT("Panic")));
				return true;

			case ENPCSpeechEvent::SafeZone_Reminder:
				OutLines.Add(MakeLine(TEXT("Please put that away—weapons aren't allowed in the square!"), TEXT("Panic")));
				return true;

			case ENPCSpeechEvent::Flee_Start:
				OutLines.Add(MakeLine(TEXT("Help! Run! Someone call the guards!"), TEXT("Panic")));
				OutLines.Add(MakeLine(TEXT("Stay away from me! I'm running!"), TEXT("Panic")));
				return true;

			case ENPCSpeechEvent::Flee_Refuse_Stop:
				OutLines.Add(MakeLine(TEXT("No! Stay back—leave me alone!"), TEXT("Panic")));
				OutLines.Add(MakeLine(TEXT("Don't follow me! Guards!"), TEXT("Panic")));
				return true;

			case ENPCSpeechEvent::Calm_Down_Cautious:
				OutLines.Add(MakeLine(TEXT("Phew... alright, you scared me for a moment."), TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Come_Closer:
				OutLines.Add(MakeLine(TEXT("Could you step a bit closer? I can barely hear you."), TEXT("Neutral")));
				return true;

			case ENPCSpeechEvent::Attention_Call:
				OutLines.Add(MakeToneLine(TEXT("Yes? Did you need something?"), ENPCSentiment::Friendly, TEXT("Friendly")));
				OutLines.Add(MakeToneLine(TEXT("Hm? Are you talking to me?"), ENPCSentiment::Neutral, TEXT("Neutral"), /*bExpectsShortAnswer=*/true));
				OutLines.Add(MakeToneLine(TEXT("Y-yes?! Please don't shout!"), ENPCSentiment::Aggressive, TEXT("Panic")));
				return true;

			case ENPCSpeechEvent::Self_Introduction:
				OutLines.Add(MakeToneLine(TEXT("I'm {Name}, just {Role}. I {Job}."), ENPCSentiment::Friendly, TEXT("Friendly")));
				OutLines.Add(MakeToneLine(TEXT("My name is {Name}. I'm {Role} and I {Job}."), ENPCSentiment::Neutral, TEXT("Neutral")));
				OutLines.Add(MakeToneLine(TEXT("I'm {Name}, just a simple citizen—please don't hurt me!"), ENPCSentiment::Aggressive, TEXT("Panic")));
				return true;

			case ENPCSpeechEvent::General_Reply:
				OutLines.Add(MakeToneLine(TEXT("That's nice to hear! Enjoy your stay in town."), ENPCSentiment::Friendly, TEXT("Friendly")));
				OutLines.Add(MakeToneLine(TEXT("Oh, I see. Quiet day around here."), ENPCSentiment::Neutral, TEXT("Neutral")));
				OutLines.Add(MakeToneLine(TEXT("Please, I don't want any trouble!"), ENPCSentiment::Aggressive, TEXT("Panic")));
				return true;

			case ENPCSpeechEvent::Incomprehension:
				OutLines.Add(MakeLine(TEXT("I didn't understand you... are you alright?"), TEXT("Neutral")));
				OutLines.Add(MakeLine(TEXT("Sorry, I didn't catch that. Could you repeat?"), TEXT("Neutral")));
				return true;

			default:
				break;
			}
			break;
		}

		// Shared English fallback for generic events
		switch (Event)
		{
		case ENPCSpeechEvent::Agree:
			OutLines.Add(MakeLine(TEXT("Agreed."), TEXT("Friendly")));
			OutLines.Add(MakeLine(TEXT("You have a deal."), TEXT("Friendly")));
			OutLines.Add(MakeLine(TEXT("Very well, let's do it."), TEXT("Friendly")));
			return true;
		case ENPCSpeechEvent::Refuse:
			OutLines.Add(MakeLine(TEXT("No. Don't even ask."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Not happening."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("I refuse."), TEXT("Neutral")));
			return true;
		case ENPCSpeechEvent::Idle_Bark:
			OutLines.Add(MakeLine(TEXT("Quiet day today…"), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Wonder what the evening will bring."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Could use a short rest."), TEXT("Neutral")));
			return true;
		case ENPCSpeechEvent::Player_Left:
			OutLines.Add(MakeLine(TEXT("Well, alright then…"), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Strange traveler."), TEXT("Neutral")));
			return true;
		case ENPCSpeechEvent::Question_Acknowledge:
			OutLines.Add(MakeLine(TEXT("I see."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Understood."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Fair enough."), TEXT("Neutral")));
			return true;
		default:
			return false;
		}
	}
}

bool UNPCDialogueComponent::GetBuiltInLinesForClass(
	ENPCCharacterClass InClass,
	ENPCSpeechEvent Event,
	TArray<FNPCDialogueLine>& OutLines
) const
{
	OutLines.Empty();

	if (Language.Equals(TEXT("en"), ESearchCase::IgnoreCase))
	{
		return FillEnglishBuiltInLinesForClass(InClass, Event, OutLines);
	}

	switch (InClass)
	{
	// =========================================================================
	// GUARD (Стражник)
	// =========================================================================
	case ENPCCharacterClass::Guard:
		switch (Event)
		{
		case ENPCSpeechEvent::Greeting_First:
			OutLines.Add(MakeToneLine(TEXT("Здравия, путник! Первый раз в нашем городе?"), ENPCSentiment::Friendly, TEXT("Friendly"), /*bExpectsShortAnswer=*/true));
			OutLines.Add(MakeToneLine(TEXT("Добрый день! Рад видеть законопослушного гостя."), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Приветствую, путник. Добро пожаловать под защиту стен."), ENPCSentiment::Friendly, TEXT("Friendly")));

			OutLines.Add(MakeToneLine(TEXT("Стой спокойно. Чем могу помочь, гражданин?"), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("День добрый. Держи оружие при себе."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Здравия. Ты по делу или проездом?"), ENPCSentiment::Neutral, TEXT("Neutral"), /*bExpectsShortAnswer=*/true));

			OutLines.Add(MakeToneLine(TEXT("Сбавь тон, гражданин. Я на посту, а не в трактире."), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Не начинай разговор с грубости — пожалеешь."), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Следи за манерами, пока я ещё спокоен."), ENPCSentiment::Aggressive, TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Greeting_Repeat:
			OutLines.Add(MakeToneLine(TEXT("Снова привет, путник. У тебя всё в порядке?"), ENPCSentiment::Friendly, TEXT("Friendly"), /*bExpectsShortAnswer=*/true));
			OutLines.Add(MakeToneLine(TEXT("Рад снова тебя видеть. Чем могу помочь?"), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Здравия ещё раз, добрый путник."), ENPCSentiment::Friendly, TEXT("Friendly")));

			OutLines.Add(MakeToneLine(TEXT("Снова ты? Надеюсь, без неприятностей."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Я на посту. Говори коротко."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Да, гражданин. Что-то ещё?"), ENPCSentiment::Neutral, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Опять ты с этим гонором? Не испытывай моё терпение."), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Ты специально нарываешься на неприятности?"), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Хватит хамить. Говори по делу или проходи мимо."), ENPCSentiment::Aggressive, TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Farewell:
			OutLines.Add(MakeToneLine(TEXT("Ступай с миром, путник. Доброй дороги."), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Береги себя за стенами города."), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Удачи тебе. Будут вести о разбойниках — доложи."), ENPCSentiment::Friendly, TEXT("Friendly")));

			OutLines.Add(MakeToneLine(TEXT("Проходи, гражданин."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Держись подальше от беды."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Всего доброго. Соблюдай порядок."), ENPCSentiment::Neutral, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Давно пора. И не попадайся мне на глаза с таким гонором."), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Уходи, пока я не выписал тебе ночёвку в темнице."), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Ступай своей дорогой — и следи за языком."), ENPCSentiment::Aggressive, TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Gratitude_Reply:
			OutLines.Add(MakeToneLine(TEXT("Это мой долг, путник. Всегда рад помочь."), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Не за что! Приятно слышать доброе слово."), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Служу городу и его гостям. Удачи тебе."), ENPCSentiment::Friendly, TEXT("Friendly")));

			OutLines.Add(MakeToneLine(TEXT("Это мой долг. Не за что."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Служба такая. Проходи."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Принято. Соблюдай порядок."), ENPCSentiment::Neutral, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Оставь свою насмешку при себе, гражданин."), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Я не терплю ехидства в адрес стражи."), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Ещё одно такое «спасибо» — и поговорим в казарме."), ENPCSentiment::Aggressive, TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Trade_Open:
			OutLines.Add(MakeToneLine(TEXT("Я стражник, друг, а не лавочник — загляни к торговцу на площади."), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("У стражи нет прилавка, но наш торговец тебя с радостью примет."), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("С покупками лучше к торговцу — он здесь неподалёку."), ENPCSentiment::Friendly, TEXT("Friendly")));

			OutLines.Add(MakeToneLine(TEXT("Я стражник, а не лавочник. Иди к торговцу."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Торговля — не моя часть. Обратись к местному купцу."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Здесь пост стражи, а не рынок."), ENPCSentiment::Neutral, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Не командуй стражнику! Иди к торговцу и там качай права."), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Ты адресом ошибся, умник. Я закон блюду, а не торгую."), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Умерь пыл. Моя лавка — городская темница."), ENPCSentiment::Aggressive, TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Quest_Offer:
			OutLines.Add(MakeToneLine(TEXT("Добрые руки нам пригодятся! За мостом шалят разбойники."), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Рад, что предлагаешь помощь — доложи капитану у ворот, дело найдётся."), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Смельчакам в городе всегда рады. Готов взяться за патруль?"), ENPCSentiment::Friendly, TEXT("Friendly"), /*bExpectsShortAnswer=*/true));

			OutLines.Add(MakeToneLine(TEXT("В окрестностях шалят разбойники. Руки нам пригодятся."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Если ищешь работу — доложи капитану у ворот."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Поручения есть, но платят только за результат."), ENPCSentiment::Neutral, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("С таким гонором я тебе и двор мести не доверю."), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Не требуй от стражи заданий — сначала научись вести себя."), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Остынь, гражданин. Буйных мы на службу не берём."), ENPCSentiment::Aggressive, TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Lore_Answer:
			OutLines.Add(MakeToneLine(TEXT("Внутри стен тихо и спокойно — можешь отдыхать без тревог."), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("По секрету: за мостом видели бандитов, будь там начеку."), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Город живёт мирно, пока мы несём дозор. Тебе здесь нравится?"), ENPCSentiment::Friendly, TEXT("Friendly"), /*bExpectsShortAnswer=*/true));

			OutLines.Add(MakeToneLine(TEXT("Внутри стен тихо, но за мостом нынче неспокойно."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Говорят, бандиты сбили шайку у старой башни."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("На площади порядок, но ночью за ворота лучше не выходить."), ENPCSentiment::Neutral, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Допросы здесь веду я, а не ты."), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Смени тон — тогда, может, и расскажу обстановку."), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Я не обязан отчитываться перед тем, кто на меня орёт."), ENPCSentiment::Aggressive, TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::General_Reply:
			OutLines.Add(MakeToneLine(TEXT("Рад слышать, путник. Если понадобится помощь стражи — обращайся."), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Хорошо. Спокойного тебе дня в нашем городе."), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Понял тебя, друг. Держись на светлой стороне."), ENPCSentiment::Friendly, TEXT("Friendly")));

			OutLines.Add(MakeToneLine(TEXT("Принято, гражданин. Что-нибудь по делу?"), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Слушаю. Говори яснее, если нужна помощь."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Хорошо. Не задерживай меня без причины."), ENPCSentiment::Neutral, TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Insult_Reply:
			OutLines.Add(MakeLine(TEXT("Следи за языком, пока не оказался в колодках."), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Оскорбление стражника при исполнении — плохое решение."), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Ещё одно грубое слово — и пойдёшь под арест."), TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Warn:
			OutLines.Add(MakeLine(TEXT("Последнее предупреждение! Угомонись!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Ещё шаг — и пойдёшь в темницу!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Одумайся, пока сталь ещё в ножнах!"), TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Threat_Reaction_Aggro:
		case ENPCSpeechEvent::Weapon_Ready:
			OutLines.Add(MakeLine(TEXT("Именем закона — к оружию!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Ты сам напросился, нарушитель!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Сталь обнажена! Сдавайся немедленно!"), TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Flee_Start:
		case ENPCSpeechEvent::Threat_Reaction_Fear:
			OutLines.Add(MakeLine(TEXT("Отступаю к казарме за подкреплением!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Слишком силён… нужно перегруппироваться!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Отходим! Требуется подмога!"), TEXT("Panic")));
			return true;

		case ENPCSpeechEvent::Flee_Refuse_Stop:
			OutLines.Add(MakeLine(TEXT("Назад! Не приближайся ко мне!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Я не сдамся! Подкрепление уже близко!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Держи дистанцию, нарушитель!"), TEXT("Panic")));
			return true;

		case ENPCSpeechEvent::Call_Backup:
			OutLines.Add(MakeLine(TEXT("Стража! Нарушитель порядка! Сюда!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Тревога! Подкрепление к площади!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Все посты — ко мне! У нас буйный!"), TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::SafeZone_Reminder:
			OutLines.Add(MakeLine(TEXT("Убери оружие! В безопасной зоне оно запрещено!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Немедленно спрячь клинок, гражданин!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Здесь мирная зона — оружие в ножны, иначе арестую!"), TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Player_Weapon_Drawn:
			OutLines.Add(MakeLine(TEXT("Спрячь оружие, путник, пока я не пустил в ход своё!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Зачем обнажил клинок? Не делай глупостей!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Оружие в ножны! Я слежу за каждым твоим шагом!"), TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Weapon_Sheathe:
			OutLines.Add(MakeLine(TEXT("Благоразумное решение. Порядок восстановлен."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Вот и ладно. Больше не доставай оружие на площади."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Убираю сталь. Надеюсь, урок усвоен."), TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Calm_Down_Cautious:
			OutLines.Add(MakeLine(TEXT("Я слежу за тобой. Не делай резких движений."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Ладно, замнём… но ты у меня на заметке."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Остыл? Тогда веди себя достойно."), TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Come_Closer:
			OutLines.Add(MakeLine(TEXT("Подойди поближе, гражданин, не кричи через всю площадь."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Сделай пару шагов ближе — тогда поговорим."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Подойди к посту, если есть дело к страже."), TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Attention_Call:
			OutLines.Add(MakeLine(TEXT("Да? Слушаю, гражданин."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Что случилось?"), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Да? Говори."), TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Self_Introduction:
			if (!Identity.ShortBio.IsEmpty())
			{
				OutLines.Add(MakeLine(TEXT("Я {Name}, {Role}. {Bio}"), TEXT("Neutral"), false, 2.0f));
			}
			OutLines.Add(MakeLine(TEXT("Я {Name}, {Role}. {Job}."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Меня зовут {Name}, я {Role}. Соблюдай закон — и мы поладим."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("{Name}, на службе у города. Я {Role}."), TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Question_Acknowledge:
			OutLines.Add(MakeLine(TEXT("Принято."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Ясно, гражданин."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Понял тебя."), TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Incomprehension:
			OutLines.Add(MakeLine(TEXT("Говори внятно, гражданин, не трать моё время."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Не разобрал. Повтори чётче."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Что ты там сказал? Говори разборчиво."), TEXT("Neutral")));
			return true;

		default:
			break;
		}
		break;

	// =========================================================================
	// MERCHANT (Торговец — строго БЕЗ привязки к конкретным товарам!)
	// =========================================================================
	case ENPCCharacterClass::Merchant:
		switch (Event)
		{
		case ENPCSpeechEvent::Greeting_First:
			OutLines.Add(MakeToneLine(TEXT("Добро пожаловать, путник! Самые лучшие товары на площади!"), ENPCSentiment::Friendly, TEXT("Trade")));
			OutLines.Add(MakeToneLine(TEXT("Рад видеть доброго гостя! Ты проездом в наших краях?"), ENPCSentiment::Friendly, TEXT("Friendly"), /*bExpectsShortAnswer=*/true));
			OutLines.Add(MakeToneLine(TEXT("Заходи, не стесняйся — у меня отборный товар и честные цены!"), ENPCSentiment::Friendly, TEXT("Trade")));

			OutLines.Add(MakeToneLine(TEXT("Приветствую. Что ищешь?"), ENPCSentiment::Neutral, TEXT("Trade")));
			OutLines.Add(MakeToneLine(TEXT("День добрый. Взглянешь на мой прилавок?"), ENPCSentiment::Neutral, TEXT("Trade"), /*bExpectsShortAnswer=*/true));
			OutLines.Add(MakeToneLine(TEXT("Здравствуй, путник. Заглядывай в лавку."), ENPCSentiment::Neutral, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Эй, потише! Я честный торговец, чего ты так сердит?"), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Сбавь тон у прилавка — распугаешь всех покупателей!"), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Если пришёл ссориться — проходи мимо моей лавки."), ENPCSentiment::Aggressive, TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Greeting_Repeat:
			OutLines.Add(MakeToneLine(TEXT("А, снова ты, друг! Рад, что вернулся!"), ENPCSentiment::Friendly, TEXT("Trade")));
			OutLines.Add(MakeToneLine(TEXT("Всегда рад постоянному гостю! Заглянул прицениться?"), ENPCSentiment::Friendly, TEXT("Friendly"), /*bExpectsShortAnswer=*/true));
			OutLines.Add(MakeToneLine(TEXT("Добро пожаловать обратно! Лучший товар всё ещё ждёт тебя."), ENPCSentiment::Friendly, TEXT("Trade")));

			OutLines.Add(MakeToneLine(TEXT("Снова у моего прилавка? Что на этот раз?"), ENPCSentiment::Neutral, TEXT("Trade")));
			OutLines.Add(MakeToneLine(TEXT("Моя лавка открыта для звонкой монеты."), ENPCSentiment::Neutral, TEXT("Trade")));
			OutLines.Add(MakeToneLine(TEXT("Да, путник? Слушаю тебя."), ENPCSentiment::Neutral, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Опять ты шумишь у моей лавки? Успокойся!"), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Хватит грубить, или я вообще закрою прилавок."), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Не нравится мой тон — иди торгуйся в другом месте."), ENPCSentiment::Aggressive, TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Farewell:
			OutLines.Add(MakeToneLine(TEXT("Удачной дороги, друг! Заглядывай ещё!"), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Береги кошелёк и возвращайся с прибылью!"), ENPCSentiment::Friendly, TEXT("Trade")));
			OutLines.Add(MakeToneLine(TEXT("Счастливого пути! Моя лавка всегда для тебя открыта!"), ENPCSentiment::Friendly, TEXT("Friendly")));

			OutLines.Add(MakeToneLine(TEXT("Всего доброго. Будет золото — заходи."), ENPCSentiment::Neutral, TEXT("Trade")));
			OutLines.Add(MakeToneLine(TEXT("До встречи, путник."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Бывай. Понадобятся лучшие товары — знаешь, где меня найти."), ENPCSentiment::Neutral, TEXT("Trade")));

			OutLines.Add(MakeToneLine(TEXT("Скатертью дорога! И без грубостей в следующий раз."), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Уходи, уходи — только воздух у прилавка портишь."), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Ну и ступай. На хамстве торговли не построишь."), ENPCSentiment::Aggressive, TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Gratitude_Reply:
			OutLines.Add(MakeToneLine(TEXT("Всегда пожалуйста! Хорошая сделка радует обоих."), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Рад стараться для доброго покупателя!"), ENPCSentiment::Friendly, TEXT("Trade")));
			OutLines.Add(MakeToneLine(TEXT("На здоровье, путник! Расскажи друзьям про мою лавку."), ENPCSentiment::Friendly, TEXT("Friendly")));

			OutLines.Add(MakeToneLine(TEXT("Не за что. Заглядывай ещё."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Пожалуйста. Честная торговля — залог успеха."), ENPCSentiment::Neutral, TEXT("Trade")));
			OutLines.Add(MakeToneLine(TEXT("Всегда рад помочь за честную цену."), ENPCSentiment::Neutral, TEXT("Trade")));

			OutLines.Add(MakeToneLine(TEXT("Мог бы и без сарказма обойтись, честное слово."), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Не нравится — не бери, я никого силком не держу."), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Хватит язвить, у меня и без тебя забот хватает."), ENPCSentiment::Aggressive, TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Trade_Open:
			OutLines.Add(MakeToneLine(TEXT("Для такого вежливого гостя найдётся и скидка! Выбирай!"), ENPCSentiment::Friendly, TEXT("Trade")));
			OutLines.Add(MakeToneLine(TEXT("Рад хорошему человеку! У меня самые лучшие товары на площади!"), ENPCSentiment::Friendly, TEXT("Trade")));
			OutLines.Add(MakeToneLine(TEXT("Заходи, друг, достану для тебя всё самое лучшее!"), ENPCSentiment::Friendly, TEXT("Trade")));

			OutLines.Add(MakeToneLine(TEXT("Самые лучшие товары — прямо на прилавке! Выбирай."), ENPCSentiment::Neutral, TEXT("Trade")));
			OutLines.Add(MakeToneLine(TEXT("Отборный товар, сам проверял! Показывай золото."), ENPCSentiment::Neutral, TEXT("Trade")));
			OutLines.Add(MakeToneLine(TEXT("Товар честный, цены твёрдые. Что приглянулось?"), ENPCSentiment::Neutral, TEXT("Trade")));

			OutLines.Add(MakeToneLine(TEXT("Полегче с тоном! Или плати как положено, или проходи мимо."), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Не ори у моего прилавка. Деньги на стол — и бери, что надо."), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Хамство скидок не даёт. Показывай монету или уходи."), ENPCSentiment::Aggressive, TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Quest_Offer:
			OutLines.Add(MakeToneLine(TEXT("О, добрый человек! Мой обоз застрял на тракте — щедро награжу за помощь!"), ENPCSentiment::Friendly, TEXT("Trade")));
			OutLines.Add(MakeToneLine(TEXT("Очень вовремя спросил! Нужно передать важный свёрток — заплачу золотом."), ENPCSentiment::Friendly, TEXT("Trade")));
			OutLines.Add(MakeToneLine(TEXT("Если поможешь с доставкой товара, будешь моим лучшим другом!"), ENPCSentiment::Friendly, TEXT("Friendly")));

			OutLines.Add(MakeToneLine(TEXT("Мой обоз застрял на тракте — щедро заплачу за помощь."), ENPCSentiment::Neutral, TEXT("Trade")));
			OutLines.Add(MakeToneLine(TEXT("Дело есть: нужно сопроводить груз до соседней деревни."), ENPCSentiment::Neutral, TEXT("Trade")));
			OutLines.Add(MakeToneLine(TEXT("Ищешь заработок? Мне нужен надёжный курьер."), ENPCSentiment::Neutral, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("С таким характером я тебе свой груз не доверю!"), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Не требуй работы криком — так дела не делаются."), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Успокойся сначала, потом поговорим о заработке."), ENPCSentiment::Aggressive, TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Lore_Answer:
			OutLines.Add(MakeToneLine(TEXT("Караваны шепчутся, что на тракте снова шалят — будь осторожен, друг!"), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Городок у нас торговый, новостей всегда море — особенно в базарный день."), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("По слухам, скоро прибудет большой обоз с юга. Ждёшь гостей?"), ENPCSentiment::Friendly, TEXT("Friendly"), /*bExpectsShortAnswer=*/true));

			OutLines.Add(MakeToneLine(TEXT("Караваны говорят, в горах снова неспокойно."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Торговля идёт, но дороги стали опаснее, чем раньше."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Слыхал, стража ищет добровольцев на окраине."), ENPCSentiment::Neutral, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Я торговец, а не сплетник — не дави на меня!"), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Отстань со своими допросами, ничего я не знаю!"), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Поговори вежливо — тогда и новостями поделюсь."), ENPCSentiment::Aggressive, TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::General_Reply:
			OutLines.Add(MakeToneLine(TEXT("Вот и славно! Если надумаешь что-нибудь прикупить — я здесь."), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Приятно пообщаться с хорошим человеком!"), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Конечно, друг! Моя лавка всегда к твоим услугам."), ENPCSentiment::Friendly, TEXT("Trade")));

			OutLines.Add(MakeToneLine(TEXT("Понял тебя. Показать товар?"), ENPCSentiment::Neutral, TEXT("Trade")));
			OutLines.Add(MakeToneLine(TEXT("Хорошо. Если что-то понадобится — обращайся."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Слушаю тебя. Чем могу быть полезен?"), ENPCSentiment::Neutral, TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Insult_Reply:
			OutLines.Add(MakeLine(TEXT("Как тебе не стыдно! Я честно веду дела!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Прекрати хамить, иначе позову стражу!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Такому грубияну я ничего продавать не стану!"), TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Warn:
			OutLines.Add(MakeLine(TEXT("Пожалуйста, не шути так — здесь рядом стража!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Отойди от прилавка, не вынуждай звать охрану!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Эй, полегче! Мне проблемы не нужны!"), TEXT("Panic")));
			return true;

		case ENPCSpeechEvent::Flee_Start:
		case ENPCSpeechEvent::Threat_Reaction_Fear:
			OutLines.Add(MakeLine(TEXT("Не трогай меня! Бери что хочешь, только не бей!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Помогите! Грабитель на площади!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Спасите! На лавку напали!"), TEXT("Panic")));
			return true;

		case ENPCSpeechEvent::Threat_Reaction_Aggro:
		case ENPCSpeechEvent::Weapon_Ready:
			OutLines.Add(MakeLine(TEXT("Назад! Я буду защищать свою лавку!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Не подходи, иначе пожалеешь!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Прочь от моего товара, разбойник!"), TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Flee_Refuse_Stop:
			OutLines.Add(MakeLine(TEXT("Нет! Держись от меня подальше!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Я тебе не верю! Стража!!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Отстань! Не подходи ко мне!"), TEXT("Panic")));
			return true;

		case ENPCSpeechEvent::Call_Backup:
			OutLines.Add(MakeLine(TEXT("Стража! На помощь! Грабят!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Стражники! Сюда, скорее!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Караул! Помогите, разбойник у лавки!"), TEXT("Panic")));
			return true;

		case ENPCSpeechEvent::SafeZone_Reminder:
			OutLines.Add(MakeLine(TEXT("Эй, убери оружие! У меня здесь мирная лавка!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Пожалуйста, спрячь оружие — ты пугаешь покупателей!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Здесь безопасная зона! Не размахивай оружием у прилавка!"), TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Player_Weapon_Drawn:
			OutLines.Add(MakeLine(TEXT("Эй-эй, поосторожнее с этим! Я просто торговец!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Убери оружие! Если хочешь торговать — спрячь его!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Надеюсь, ты не собираешься грабить честного купца…"), TEXT("Panic")));
			return true;

		case ENPCSpeechEvent::Weapon_Sheathe:
			OutLines.Add(MakeLine(TEXT("Фух, спасибо! Так гораздо спокойнее."), TEXT("Friendly")));
			OutLines.Add(MakeLine(TEXT("Вот и отлично. Теперь можно спокойно торговать."), TEXT("Trade")));
			OutLines.Add(MakeLine(TEXT("Наконец-то… благодарю за понимание."), TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Calm_Down_Cautious:
			OutLines.Add(MakeLine(TEXT("Фух… держи руки на виду, ладно?"), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Ладно, вроде обошлось… но стой чуть подальше."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Сердце чуть не выскочило… больше так не пугай."), TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Come_Closer:
			OutLines.Add(MakeLine(TEXT("Подходи к прилавку — издалека торговаться неудобно!"), TEXT("Trade")));
			OutLines.Add(MakeLine(TEXT("Подойди ближе, путник, тогда покажу лучшие товары!"), TEXT("Trade")));
			OutLines.Add(MakeLine(TEXT("Сделай пару шагов ближе — так я тебя лучше услышу!"), TEXT("Friendly")));
			return true;

		case ENPCSpeechEvent::Attention_Call:
			OutLines.Add(MakeLine(TEXT("Да-да? Чем могу помочь?"), TEXT("Trade")));
			OutLines.Add(MakeLine(TEXT("Слушаю, путник! Что-то приглянулось?"), TEXT("Trade")));
			OutLines.Add(MakeLine(TEXT("Да? Говори, я весь во внимании."), TEXT("Friendly")));
			return true;

		case ENPCSpeechEvent::Self_Introduction:
			if (!Identity.ShortBio.IsEmpty())
			{
				OutLines.Add(MakeLine(TEXT("Меня зовут {Name}, я {Role}. {Bio}"), TEXT("Trade"), false, 2.0f));
			}
			OutLines.Add(MakeLine(TEXT("Меня зовут {Name}, я {Role} — {Job}."), TEXT("Trade")));
			OutLines.Add(MakeLine(TEXT("{Name}, к твоим услугам! Я {Role}, заглядывай к прилавку."), TEXT("Friendly")));
			OutLines.Add(MakeLine(TEXT("Я {Name}, {Role}. У меня всегда самые лучшие товары!"), TEXT("Trade")));
			return true;

		case ENPCSpeechEvent::Question_Acknowledge:
			OutLines.Add(MakeLine(TEXT("Понятно, понятно."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Ясно, буду знать."), TEXT("Friendly")));
			OutLines.Add(MakeLine(TEXT("Вот оно как."), TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Incomprehension:
			OutLines.Add(MakeLine(TEXT("Не разбираю твоего бормотания — покупать будешь?"), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Что-что? Повтори погромче, путник."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Не расслышал тебя. Скажи ещё раз."), TEXT("Neutral")));
			return true;

		default:
			break;
		}
		break;

	// =========================================================================
	// BANDIT (Бандит)
	// =========================================================================
	case ENPCCharacterClass::Bandit:
		switch (Event)
		{
		case ENPCSpeechEvent::Greeting_First:
			OutLines.Add(MakeToneLine(TEXT("Хех, какой вежливый попался. Не боишься с нами говорить?"), ENPCSentiment::Friendly, TEXT("Neutral"), /*bExpectsShortAnswer=*/true));
			OutLines.Add(MakeToneLine(TEXT("Ну здорово, смельчак. Заблудился или по делу?"), ENPCSentiment::Friendly, TEXT("Neutral"), /*bExpectsShortAnswer=*/true));
			OutLines.Add(MakeToneLine(TEXT("Привет-привет… кошелёк-то при тебе, дружок?"), ENPCSentiment::Friendly, TEXT("Threat")));

			OutLines.Add(MakeToneLine(TEXT("Чего вылупился? Кошелёк не жмёт?"), ENPCSentiment::Neutral, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Не туда забрёл, путник…"), ENPCSentiment::Neutral, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Ну? Чего стоишь?"), ENPCSentiment::Neutral, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Ты на кого это голос повышаешь, щенок?!"), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("С таким приветствием долго не живут!"), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Зубы лишние? Повтори ещё раз!"), ENPCSentiment::Aggressive, TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Greeting_Repeat:
			OutLines.Add(MakeToneLine(TEXT("Опять ты, вежливый? Чего на этот раз?"), ENPCSentiment::Friendly, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Хех, прилипчивый ты. Дело есть?"), ENPCSentiment::Friendly, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Снова здорова. Ну, выкладывай."), ENPCSentiment::Friendly, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Опять ты тут крутишься? Вали отсюда!"), ENPCSentiment::Neutral, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Ты ещё здесь? Говори быстрее."), ENPCSentiment::Neutral, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Чего тебе опять надо?"), ENPCSentiment::Neutral, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Ты совсем страх потерял, что ли?!"), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Ещё раз так рявкнешь — клинок попробуешь!"), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Ну всё, сам напросился на разговор покороче!"), ENPCSentiment::Aggressive, TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Farewell:
			OutLines.Add(MakeToneLine(TEXT("Давай, бывай. И смотри по сторонам в темноте."), ENPCSentiment::Friendly, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Ну, счастливо. Встретимся на тракте — не обессудь."), ENPCSentiment::Friendly, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Ладно, шагай с миром, пока я добрый."), ENPCSentiment::Friendly, TEXT("Friendly")));

			OutLines.Add(MakeToneLine(TEXT("Вали, пока цел."), ENPCSentiment::Neutral, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Давай-давай, не задерживайся."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Иди своей дорогой, путник."), ENPCSentiment::Neutral, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Проваливай, пока я тебе спину не разукрасил!"), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Беги-беги, герой! В другой раз не уйдёшь!"), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Сгинь с глаз моих, пока я не передумал!"), ENPCSentiment::Aggressive, TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Gratitude_Reply:
			OutLines.Add(MakeToneLine(TEXT("Хех, ладно, не за что. Только не разболтай, что я подобрел."), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Благодарностью сыт не будешь, но звучит приятно."), ENPCSentiment::Friendly, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Сочтёмся как-нибудь, путник."), ENPCSentiment::Friendly, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Ага, бывай."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Мне твоё спасибо ни к чему — лучше монету кинь."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Ладно, забудь."), ENPCSentiment::Neutral, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Ты мне тут язвить вздумал? Язык прикуси!"), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Ещё раз так поблагодаришь — пожалеешь."), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Смелый больно стал? Смотри, дошутишься."), ENPCSentiment::Aggressive, TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Trade_Open:
			OutLines.Add(MakeToneLine(TEXT("Хех, поторговаться решил? Ну, если золото звонкое — поговорим."), ENPCSentiment::Friendly, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Своими трофеями делюсь редко, но за хорошую цену подумаю."), ENPCSentiment::Friendly, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Ладно, смельчак, посмотрим, что у тебя звенит в карманах."), ENPCSentiment::Friendly, TEXT("Trade")));

			OutLines.Add(MakeToneLine(TEXT("Моя торговля простая: твоё золото — твоя жизнь."), ENPCSentiment::Neutral, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Я на лавочника похож? Хотя монеты возьму и так."), ENPCSentiment::Neutral, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Торговать иди на площадь. Здесь товар отбирают."), ENPCSentiment::Neutral, TEXT("Threat")));

			OutLines.Add(MakeToneLine(TEXT("Ты кому тут приказываешь?! Сейчас сам всё отдашь!"), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("А ну заткнись! Единственная сделка здесь — твой кошелёк!"), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Поторговаться захотел? Сейчас получишь сдачи!"), ENPCSentiment::Aggressive, TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Quest_Offer:
			OutLines.Add(MakeToneLine(TEXT("Хех, ищешь грязную работёнку? Спроси у главаря — таким смелым он рад."), ENPCSentiment::Friendly, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Дельце найдётся, если со стражей не дружишь. Не стукач?"), ENPCSentiment::Friendly, TEXT("Neutral"), /*bExpectsShortAnswer=*/true));
			OutLines.Add(MakeToneLine(TEXT("Нам лишний клинок не помешает — переговори с нашим боссом."), ENPCSentiment::Friendly, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Сначала докажи, что не из стражи, потом про дела спрашивай."), ENPCSentiment::Neutral, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Чужакам мы работу не раздаём."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Есть одно дельце, но не для слабаков."), ENPCSentiment::Neutral, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Да ты обалдел! Сам иди ищи себе приключения на голову!"), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Не указывай мне! Сейчас сам станешь нашим «заданием»!"), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Проваливай, пока мы тебе работу на кладбище не нашли!"), ENPCSentiment::Aggressive, TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Lore_Answer:
			OutLines.Add(MakeToneLine(TEXT("По-дружески скажу: после заката за ворота лучше не суйся."), ENPCSentiment::Friendly, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("В городе скука смертная, а вот на тракте всегда весело."), ENPCSentiment::Friendly, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Стража думает, что всё контролирует — наивные."), ENPCSentiment::Friendly, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Меньше знаешь — крепче спишь, путник."), ENPCSentiment::Neutral, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Чего вынюхиваешь? Я тебе не летописец."), ENPCSentiment::Neutral, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Новостей нет, а если и есть — не про твою честь."), ENPCSentiment::Neutral, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Слышь, не допрашивай меня, а то без языка останешься!"), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Не суй свой нос в чужие дела, понял?!"), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Отвали, пока я добрый!"), ENPCSentiment::Aggressive, TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::General_Reply:
			OutLines.Add(MakeToneLine(TEXT("Хех, ладно. Забавный ты."), ENPCSentiment::Friendly, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Ну, допустим. Дальше что?"), ENPCSentiment::Friendly, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Хорошо, хорошо… не расслабляйся только."), ENPCSentiment::Friendly, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("И что с того?"), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Ближе к делу, путник."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Мне-то какое дело?"), ENPCSentiment::Neutral, TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Insult_Reply:
			OutLines.Add(MakeLine(TEXT("Повтори это моему клинку в лицо!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Ах ты наглец! Сейчас ответишь за базар!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("За такие слова я обычно режу на месте!"), TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Warn:
			OutLines.Add(MakeLine(TEXT("Проваливай, пока рёбра целы!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Не испытывай моё терпение!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Сделай шаг назад, если жить хочешь!"), TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Threat_Reaction_Aggro:
		case ENPCSpeechEvent::Weapon_Ready:
			OutLines.Add(MakeLine(TEXT("Хех, давно клинок не гулял! Получай!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Ну держись, сейчас я с тебя шкуру спущу!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Драки захотел?! Сейчас устроим!"), TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Call_Backup:
			OutLines.Add(MakeLine(TEXT("Эй, парни, сюда! Нашего бьют!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Шайка, ко мне! Нарубим этого умника!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Братва, подтягивайся! Тут клиент дерзкий!"), TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Flee_Start:
		case ENPCSpeechEvent::Threat_Reaction_Fear:
			OutLines.Add(MakeLine(TEXT("Чёрт, нас жмут! Отходим!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Ну его к бесу, рвём когти!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Не мой день… уходим!"), TEXT("Panic")));
			return true;

		case ENPCSpeechEvent::Flee_Refuse_Stop:
			OutLines.Add(MakeLine(TEXT("Ага, щас, разбежался! Отстань!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Не догонишь! Отвали от меня!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Держись подальше, псих!"), TEXT("Panic")));
			return true;

		case ENPCSpeechEvent::SafeZone_Reminder:
			OutLines.Add(MakeLine(TEXT("Ого, железякой машешь? Здесь стража рядом — убери."), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Спрячь клинок, дурень, всех стражников сюда сбежишь!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Не тут, смельчак. За стенами поговорим на клинках."), TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Player_Weapon_Drawn:
			OutLines.Add(MakeLine(TEXT("О, подраться захотел? Ну давай, посмотрим, кто быстрее!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Раз достал сталь — готовься ею пользоваться!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Хех, давно хотел проверить свой клинок на таком умнике!"), TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Weapon_Sheathe:
			OutLines.Add(MakeLine(TEXT("Хех, одумался-таки."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Вот и правильно. Умнее будешь."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Ладно, убираю клинок. Но я тебя запомнил."), TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Calm_Down_Cautious:
			OutLines.Add(MakeLine(TEXT("Ладно, проехали… но спиной ко мне не поворачивайся."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Угомонился? Вот и не лезь больше."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("В следующий раз так легко не отделаешься."), TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Come_Closer:
			OutLines.Add(MakeLine(TEXT("Чё орёшь издалека? Подойди ближе, если смелый."), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Подойди-ка поближе, разговор есть."), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Я с такого расстояния не треплюсь — шагай сюда."), TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Attention_Call:
			OutLines.Add(MakeLine(TEXT("Чё надо?"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Ну, чего звал?"), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Говори быстро, пока я добрый."), TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Self_Introduction:
			if (!Identity.ShortBio.IsEmpty())
			{
				OutLines.Add(MakeLine(TEXT("Зовут меня {Name}, я {Role}. {Bio}"), TEXT("Threat"), false, 2.0f));
			}
			OutLines.Add(MakeLine(TEXT("А тебе какое дело? Зовут меня {Name}, я {Role}."), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("{Name}. Я {Role}, и лишних вопросов не люблю."), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Меня зовут {Name} — {Job}."), TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Question_Acknowledge:
			OutLines.Add(MakeLine(TEXT("Ага, ясно."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Ну, понятно."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Ясненько."), TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Incomprehension:
			OutLines.Add(MakeLine(TEXT("Че ты там промямлил? Язык проглотил?"), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Чё? Говори по-человечески!"), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Ни слова не понял. Повтори нормально."), TEXT("Neutral")));
			return true;

		default:
			break;
		}
		break;

	// =========================================================================
	// BOSS (Главарь / Барон)
	// =========================================================================
	case ENPCCharacterClass::Boss:
		switch (Event)
		{
		case ENPCSpeechEvent::Greeting_First:
			OutLines.Add(MakeToneLine(TEXT("Редкий гость знает цену учтивости. Ты из дальних земель?"), ENPCSentiment::Friendly, TEXT("Neutral"), /*bExpectsShortAnswer=*/true));
			OutLines.Add(MakeToneLine(TEXT("Приветствую. У тебя есть минута, чтобы заинтересовать меня."), ENPCSentiment::Friendly, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Добрые манеры открывают многие двери. Слушаю тебя."), ENPCSentiment::Friendly, TEXT("Friendly")));

			OutLines.Add(MakeToneLine(TEXT("Кто пустил сюда этого бродягу? Говори, зачем пришёл."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("У тебя есть минута, чтобы заинтересовать меня."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Выкладывай суть, я не люблю тратить время зря."), ENPCSentiment::Neutral, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Ты смеешь так со мной разговаривать?! Дерзкий глупец."), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Смелость на грани безумия. Поумерь тон, пока жив."), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("За такое обращение здесь быстро теряют голову."), ENPCSentiment::Aggressive, TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Greeting_Repeat:
			OutLines.Add(MakeToneLine(TEXT("Снова ты? Хорошо, я готов тебя выслушать."), ENPCSentiment::Friendly, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Ты настойчив. Мне это даже нравится."), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Рад видеть, что ты ещё цел. Что нового?"), ENPCSentiment::Friendly, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Опять ты? Надеюсь, у тебя веская причина."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Говори коротко."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Что ещё?"), ENPCSentiment::Neutral, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Ты снова решил испытать моё терпение?"), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Моё снисхождение закончилось. Говори вежливо или убирайся."), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Не выводи меня из себя, бродяга."), ENPCSentiment::Aggressive, TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Farewell:
			OutLines.Add(MakeToneLine(TEXT("Ступай. Наши пути ещё пересекутся."), ENPCSentiment::Friendly, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("До встречи. Не подведи моих ожиданий."), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Доброй дороги. Помни, кто здесь правит."), ENPCSentiment::Friendly, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Свободен."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Иди. У меня дела поважнее."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Разговор окончен."), ENPCSentiment::Neutral, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Исчезни с глаз моих, пока я не передумал тебя отпускать!"), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Убирайся, ничтожество!"), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Уходи, и молись, чтобы мы больше не встретились."), ENPCSentiment::Aggressive, TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Gratitude_Reply:
			OutLines.Add(MakeToneLine(TEXT("Ценю, когда люди помнят добро."), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Хорошо. Моя благосклонность дорогого стоит."), ENPCSentiment::Friendly, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Заслужил. Продолжай в том же духе."), ENPCSentiment::Friendly, TEXT("Friendly")));

			OutLines.Add(MakeToneLine(TEXT("Не стоит слов — отплатишь делом."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Принято."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Мне достаточно твоего уважения."), ENPCSentiment::Neutral, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Твоя язвительность однажды тебя погубит."), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Не смей насмехаться надо мной!"), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Придержи язык, пока он ещё на месте."), ENPCSentiment::Aggressive, TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Trade_Open:
			OutLines.Add(MakeToneLine(TEXT("Я не стою за прилавком, но крупные сделки мне интересны."), ENPCSentiment::Friendly, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Мелкие покупки — к торговцам. Ко мне приходят за властью и золотом."), ENPCSentiment::Friendly, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Поговорим о делах, когда покажешь серьёзную ставку."), ENPCSentiment::Friendly, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Я похож на рыночного торговца? Иди на площадь."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Моё время стоит дороже твоих медяков."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("За покупками обращайся к лавочникам, не ко мне."), ENPCSentiment::Neutral, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Ты посмел торговаться со мной в таком тоне?! Прочь!"), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Наглец! Я забираю, а не выторговываю."), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Оставь свои требования для базара, пока цел."), ENPCSentiment::Aggressive, TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Quest_Offer:
			OutLines.Add(MakeToneLine(TEXT("Вижу, ты человек не робкого десятка — у меня найдётся достойное дело."), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Хороший настрой. Если справишься с поручением — щедро награжу."), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Мне нужны надёжные люди. Готов доказать свою пользу?"), ENPCSentiment::Friendly, TEXT("Neutral"), /*bExpectsShortAnswer=*/true));

			OutLines.Add(MakeToneLine(TEXT("Работа есть всегда, но не для слабаков."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Хочешь поручение? Слушай внимательно и не задавай лишних вопросов."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Докажи делом, что стоишь моего времени."), ENPCSentiment::Neutral, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("С таким тоном ты у меня только полы мести будешь."), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Не указывай мне, какие дела тебе давать. Остынь сначала."), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Наглых наёмников я держу на коротком поводке. Понял?"), ENPCSentiment::Aggressive, TEXT("Threat"), /*bExpectsShortAnswer=*/true));
			return true;

		case ENPCSpeechEvent::Lore_Answer:
			OutLines.Add(MakeToneLine(TEXT("Этот город держится на тонком равновесии — и я знаю все его нити."), ENPCSentiment::Friendly, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Умный вопрос. За стенами зреет буря, и скоро всем придётся выбрать сторону."), ENPCSentiment::Friendly, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Здесь власть принадлежит тому, кто смотрит на три шага вперёд."), ENPCSentiment::Friendly, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Всё, что тебе нужно знать: здесь ничего не происходит без моего ведома."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Слухи — удел толпы. Меня интересуют только факты."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("В этих краях выживает сильнейший."), ENPCSentiment::Neutral, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Ты забылся, задавая мне вопросы в таком тоне."), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Я не даю отчёта всякому встречному!"), ENPCSentiment::Aggressive, TEXT("Threat")));
			OutLines.Add(MakeToneLine(TEXT("Слишком много любопытства вредно для здоровья."), ENPCSentiment::Aggressive, TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::General_Reply:
			OutLines.Add(MakeToneLine(TEXT("Любопытно. Продолжай, если есть что сказать."), ENPCSentiment::Friendly, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Неплохо сказано. Я это запомню."), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Хорошо. Можешь говорить свободно."), ENPCSentiment::Friendly, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Ближе к сути."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("И ради этого ты отнял моё время?"), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Допустим. Дальше что?"), ENPCSentiment::Neutral, TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Insult_Reply:
			OutLines.Add(MakeLine(TEXT("За такую дерзость ты дорого заплатишь!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Ты осмелился оскорбить меня в лицо?!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Последняя ошибка в твоей жалкой жизни."), TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Warn:
			OutLines.Add(MakeLine(TEXT("Знай своё место, пока я добрый."), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Ещё одно неосторожное слово — и пожалеешь."), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Не переходи черту, путник."), TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Threat_Reaction_Aggro:
		case ENPCSpeechEvent::Weapon_Ready:
			OutLines.Add(MakeLine(TEXT("Ты осмелился угрожать МНЕ?! Глупец!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("За такие слова здесь платят головой."), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Что ж… преподам тебе последний урок!"), TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Call_Backup:
			OutLines.Add(MakeLine(TEXT("Охрана! Уберите отсюда этого наглеца!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Люди мои, ко мне! Проучите этого безумца!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Взять его! Живым или мёртвым!"), TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Flee_Start:
		case ENPCSpeechEvent::Threat_Reaction_Fear:
			OutLines.Add(MakeLine(TEXT("Тактическое отступление! Мы ещё не закончили!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Проклятье… я ещё вернусь за твоей головой!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Отходим! Не смей думать, что ты победил!"), TEXT("Panic")));
			return true;

		case ENPCSpeechEvent::Flee_Refuse_Stop:
			OutLines.Add(MakeLine(TEXT("Прочь с дороги! Мы ещё сочтёмся!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Не подходи ко мне, безумец!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Ты ещё пожалеешь об этом дне!"), TEXT("Panic")));
			return true;

		case ENPCSpeechEvent::SafeZone_Reminder:
			OutLines.Add(MakeLine(TEXT("Спрячь оружие. Разбираться будем не на глазах у всех."), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Размахивать сталью здесь — глупая затея."), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Убери игрушку, пока стража не испортила мне вечер."), TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Player_Weapon_Drawn:
			OutLines.Add(MakeLine(TEXT("Ты смеешь обнажать сталь в моём присутствии?!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Если ты вытащил оружие — лучше бы тебе уметь им владеть."), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Глупец. Сам выбрал свою судьбу."), TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Weapon_Sheathe:
			OutLines.Add(MakeLine(TEXT("Благоразумие тебе к лицу."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Вот и правильно. Не будем портить ковёр кровью."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Убираю оружие. Но ты под моим пристальным взглядом."), TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Calm_Down_Cautious:
			OutLines.Add(MakeLine(TEXT("Разум вернулся к тебе? Это к лучшему."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("На этот раз я тебя прощу. Второго шанса не будет."), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Держись на почтительном расстоянии."), TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Come_Closer:
			OutLines.Add(MakeLine(TEXT("Я не перекрикиваюсь с бродягами. Подойди ближе."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Подойди, если хочешь говорить со мной."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Сделай пару шагов вперёд, не кричи через всю площадь."), TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Attention_Call:
			OutLines.Add(MakeLine(TEXT("Что ещё?"), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Говори, зачем отвлекаешь."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Слушаю. Будь краток."), TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Self_Introduction:
			if (!Identity.ShortBio.IsEmpty())
			{
				OutLines.Add(MakeLine(TEXT("Я {Name}, {Role}. {Bio}"), TEXT("Neutral"), false, 2.0f));
			}
			OutLines.Add(MakeLine(TEXT("Ты не знаешь, с кем говоришь? Я {Name}, {Role}."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Меня зовут {Name}. Я {Role} и {Job}."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("{Name}. Запомни это имя, оно здесь много значит."), TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Question_Acknowledge:
			OutLines.Add(MakeLine(TEXT("Ясно."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Понятно. Буду иметь в виду."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Вот как."), TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Incomprehension:
			OutLines.Add(MakeLine(TEXT("Ты что-то невнятное прохрипел. Повтори нормально."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Говори яснее, я не обязан угадывать твои мысли."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Не разобрал ни слова. Соберись и повтори."), TEXT("Neutral")));
			return true;

		default:
			break;
		}
		break;

	// =========================================================================
	// CIVILIAN (Горожанин) + Custom fallback
	// =========================================================================
	case ENPCCharacterClass::Civilian:
	default:
		switch (Event)
		{
		case ENPCSpeechEvent::Greeting_First:
			OutLines.Add(MakeToneLine(TEXT("Добрый день, путник! Приятно видеть доброе лицо."), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Приветствую! Хорошая сегодня погода, правда?"), ENPCSentiment::Friendly, TEXT("Friendly"), /*bExpectsShortAnswer=*/true));
			OutLines.Add(MakeToneLine(TEXT("Здравствуй! Ты не из здешних мест?"), ENPCSentiment::Friendly, TEXT("Friendly"), /*bExpectsShortAnswer=*/true));

			OutLines.Add(MakeToneLine(TEXT("День добрый. Чем могу помочь?"), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Привет. Ты не из здешних мест?"), ENPCSentiment::Neutral, TEXT("Neutral"), /*bExpectsShortAnswer=*/true));
			OutLines.Add(MakeToneLine(TEXT("Здравствуй, путник. Ищешь кого-то?"), ENPCSentiment::Neutral, TEXT("Neutral"), /*bExpectsShortAnswer=*/true));

			OutLines.Add(MakeToneLine(TEXT("Ой… здравствуй. Что-то случилось? Ты чего такой злой?"), ENPCSentiment::Aggressive, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Эм, привет… Я тебе вроде ничего плохого не делал."), ENPCSentiment::Aggressive, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Поспокойнее, прошу… Чего ты от меня хочешь?"), ENPCSentiment::Aggressive, TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Greeting_Repeat:
			OutLines.Add(MakeToneLine(TEXT("О, привет! Чем ещё могу помочь?"), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Рад снова тебя видеть! У тебя всё хорошо?"), ENPCSentiment::Friendly, TEXT("Friendly"), /*bExpectsShortAnswer=*/true));
			OutLines.Add(MakeToneLine(TEXT("Да, друг? Что-то ещё нужно?"), ENPCSentiment::Friendly, TEXT("Friendly")));

			OutLines.Add(MakeToneLine(TEXT("Да? Что-то ещё нужно?"), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Слушаю тебя."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Чем ещё могу помочь?"), ENPCSentiment::Neutral, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Пожалуйста, не кричи на меня… что тебе нужно?"), ENPCSentiment::Aggressive, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Я же ничего не сделал, зачем так грубо?"), ENPCSentiment::Aggressive, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Давай без ссор, ладно?"), ENPCSentiment::Aggressive, TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Farewell:
			OutLines.Add(MakeToneLine(TEXT("Счастливого пути, добрый человек!"), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Береги себя на дорогах!"), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Удачи тебе! Заглядывай ещё на нашу площадь!"), ENPCSentiment::Friendly, TEXT("Friendly")));

			OutLines.Add(MakeToneLine(TEXT("До свидания, путник."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Всего доброго."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Бывай. Хорошей дороги."), ENPCSentiment::Neutral, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Ну и ладно… иди себе с миром."), ENPCSentiment::Aggressive, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Прощай. Надеюсь, ты остынешь."), ENPCSentiment::Aggressive, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Хорошо, уходи. Не хочу с тобой ругаться."), ENPCSentiment::Aggressive, TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Gratitude_Reply:
			OutLines.Add(MakeToneLine(TEXT("Да не за что, всегда рад помочь!"), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Пожалуйста, путник! Доброе слово и кошке приятно."), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Обращайся, если ещё что понадобится!"), ENPCSentiment::Friendly, TEXT("Friendly")));

			OutLines.Add(MakeToneLine(TEXT("Не за что."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Пожалуйста. Рад был помочь."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Пустяки, путник."), ENPCSentiment::Neutral, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Зачем так язвить? Я ведь старался помочь…"), ENPCSentiment::Aggressive, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Ладно, не нравится — не слушай."), ENPCSentiment::Aggressive, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Ох, ну и характер у тебя…"), ENPCSentiment::Aggressive, TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Trade_Open:
			OutLines.Add(MakeToneLine(TEXT("У меня своей лавки нет, друг, но у торговца на площади всё найдётся!"), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Ой, я не торгую — спроси у нашего купца, он здесь неподалёку."), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Я бы рад помочь, но с покупками лучше прямо к торговцу!"), ENPCSentiment::Friendly, TEXT("Friendly")));

			OutLines.Add(MakeToneLine(TEXT("У меня нет лавки — спроси у торговца на площади."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Я обычный житель, ничем не торгую."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("За товарами тебе к торговцу, не ко мне."), ENPCSentiment::Neutral, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Эй, не кричи на меня! У меня правда нет ничего на продажу!"), ENPCSentiment::Aggressive, TEXT("Panic")));
			OutLines.Add(MakeToneLine(TEXT("Я не торговец, оставь меня в покое!"), ENPCSentiment::Aggressive, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Отстань, нет у меня товаров — иди на рынок!"), ENPCSentiment::Aggressive, TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Quest_Offer:
			OutLines.Add(MakeToneLine(TEXT("Как хорошо, что спросил! Стражники недавно искали смелых помощников."), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Я простой житель, но у торговца и стражи всегда есть поручения!"), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Добрые руки в городе ценят — спроси у стражника, там найдётся дело."), ENPCSentiment::Friendly, TEXT("Friendly")));

			OutLines.Add(MakeToneLine(TEXT("Я простой житель, но стражники искали смельчаков."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("У меня работы нет. Попробуй спросить у торговца или стражи."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Поручениями у нас заведует стража."), ENPCSentiment::Neutral, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Не дави на меня! Откуда у простого жителя задания?!"), ENPCSentiment::Aggressive, TEXT("Panic")));
			OutLines.Add(MakeToneLine(TEXT("Полегче! Иди спрашивай у стражи, меня не трогай."), ENPCSentiment::Aggressive, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Нет у меня никакой работы, отстань!"), ENPCSentiment::Aggressive, TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Lore_Answer:
			OutLines.Add(MakeToneLine(TEXT("Наш городок тихий и уютный, особенно днём на площади. Тебе тут нравится?"), ENPCSentiment::Friendly, TEXT("Friendly"), /*bExpectsShortAnswer=*/true));
			OutLines.Add(MakeToneLine(TEXT("По-дружески предупрежу: ночью за воротами лучше не гулять."), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Говорят, стража хорошо следит за стенами, но за мостом шалят разбойники."), ENPCSentiment::Friendly, TEXT("Friendly")));

			OutLines.Add(MakeToneLine(TEXT("Говорят, ночью за воротами лучше не гулять."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Наш город тихий, пока стража начеку."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Особых новостей нет — все заняты своими делами."), ENPCSentiment::Neutral, TEXT("Neutral")));

			OutLines.Add(MakeToneLine(TEXT("Зачем так наседать? Я ничего особенного не знаю!"), ENPCSentiment::Aggressive, TEXT("Panic")));
			OutLines.Add(MakeToneLine(TEXT("Оставь меня, я обычный житель и в чужие дела не лезу."), ENPCSentiment::Aggressive, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Не пугай меня — спроси лучше у стражника."), ENPCSentiment::Aggressive, TEXT("Panic")));
			return true;

		case ENPCSpeechEvent::General_Reply:
			OutLines.Add(MakeToneLine(TEXT("Приятно поболтать с хорошим человеком!"), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Вот и славно! Рад, что ты заглянул."), ENPCSentiment::Friendly, TEXT("Friendly")));
			OutLines.Add(MakeToneLine(TEXT("Да, конечно! Если что — я здесь."), ENPCSentiment::Friendly, TEXT("Friendly")));

			OutLines.Add(MakeToneLine(TEXT("Понял тебя. Что-то ещё?"), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Слушаю, путник."), ENPCSentiment::Neutral, TEXT("Neutral")));
			OutLines.Add(MakeToneLine(TEXT("Хорошо. Чем я могу помочь?"), ENPCSentiment::Neutral, TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Insult_Reply:
			OutLines.Add(MakeLine(TEXT("Зачем так грубо? Я тебе ничего не сделал."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Эй, поосторожнее со словами! Так с людьми не разговаривают."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Не хами мне, пожалуйста. Я просто стоял здесь."), TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Warn:
			OutLines.Add(MakeLine(TEXT("Эй, полегче! Не пугай меня так!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Пожалуйста, отойди — я не хочу беды!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Успокойся, прошу, иначе позову стражу!"), TEXT("Panic")));
			return true;

		case ENPCSpeechEvent::Flee_Start:
			OutLines.Add(MakeLine(TEXT("А-а-а! Бежим! Спасите!!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Не трогай меня! Помогите кто-нибудь!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Пощади! Я ухожу, не бей!"), TEXT("Panic")));
			return true;

		case ENPCSpeechEvent::Flee_Refuse_Stop:
			OutLines.Add(MakeLine(TEXT("Нет! Не подходи ко мне!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Отстань от меня! Я тебе не верю!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Не остановлюсь! Помогите!"), TEXT("Panic")));
			return true;

		case ENPCSpeechEvent::Threat_Reaction_Fear:
			OutLines.Add(MakeLine(TEXT("Пожалуйста, не причиняй мне вреда!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("У меня ничего нет, клянусь!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Не бей! Я всё отдам, только отпусти!"), TEXT("Panic")));
			return true;

		case ENPCSpeechEvent::Threat_Reaction_Aggro:
		case ENPCSpeechEvent::Weapon_Ready:
			OutLines.Add(MakeLine(TEXT("Не подходи, я буду защищаться!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Отойди от меня, сумасшедший!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Держись подальше, я не дам себя в обиду!"), TEXT("Threat")));
			return true;

		case ENPCSpeechEvent::Call_Backup:
			OutLines.Add(MakeLine(TEXT("Стража! На помощь! Сюда!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Кто-нибудь, позовите стражу!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Караул! Помогите, на меня напали!"), TEXT("Panic")));
			return true;

		case ENPCSpeechEvent::Calm_Down_Cautious:
			OutLines.Add(MakeLine(TEXT("Ладно… но не смей подходить ближе!"), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Фух… кажется, пронесло. Держись на расстоянии."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Больше не пугай меня так, ладно?"), TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::SafeZone_Reminder:
			OutLines.Add(MakeLine(TEXT("Убери оружие! Здесь безопасная зона, я позову стражу!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Пожалуйста, спрячь клинок — здесь мирная площадь!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Здесь нельзя с оружием! Стража совсем рядом!"), TEXT("Panic")));
			return true;

		case ENPCSpeechEvent::Player_Weapon_Drawn:
			OutLines.Add(MakeLine(TEXT("Ох! Убери оружие, ты меня пугаешь!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Пожалуйста, не подходи с этим ко мне!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Зачем ты достал оружие?! Я тебе ничего не сделал!"), TEXT("Panic")));
			return true;

		case ENPCSpeechEvent::Weapon_Sheathe:
			OutLines.Add(MakeLine(TEXT("Фух… спасибо, что убрал."), TEXT("Friendly")));
			OutLines.Add(MakeLine(TEXT("Так намного спокойнее."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Благодарю. Не люблю вид оружия."), TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Come_Closer:
			OutLines.Add(MakeLine(TEXT("Подойди поближе, тогда поговорим!"), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Подойди ближе, издалека плохо слышно!"), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Сделай пару шагов ближе, я тебя едва слышу!"), TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Attention_Call:
			OutLines.Add(MakeLine(TEXT("Да?"), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Что?"), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Да, что-то хотел?"), TEXT("Friendly")));
			OutLines.Add(MakeLine(TEXT("Слушаю?"), TEXT("Neutral")));
			return true;

		case ENPCSpeechEvent::Self_Introduction:
			if (!Identity.ShortBio.IsEmpty())
			{
				OutLines.Add(MakeLine(TEXT("Меня зовут {Name}. Я {Role}. {Bio}"), TEXT("Friendly"), false, 2.0f));
			}
			OutLines.Add(MakeLine(TEXT("Меня зовут {Name}. Я {Role}, {Job}."), TEXT("Friendly")));
			OutLines.Add(MakeLine(TEXT("Я {Name}, {Role} — {Job}."), TEXT("Friendly")));
			if (InClass == ENPCCharacterClass::Civilian && Identity.Occupation.IsEmpty())
			{
				OutLines.Add(MakeLine(TEXT("Я {Name}, {Role}. Просто живу здесь и стараюсь не лезть в беду."), TEXT("Friendly")));
			}
			else
			{
				OutLines.Add(MakeLine(TEXT("{Name}, приятно познакомиться! Я {Role}, {Job}."), TEXT("Friendly")));
			}
			return true;

		case ENPCSpeechEvent::Question_Acknowledge:
			OutLines.Add(MakeLine(TEXT("Понятно."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Ясно."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Вот как…"), TEXT("Friendly")));
			return true;

		case ENPCSpeechEvent::Incomprehension:
			OutLines.Add(MakeLine(TEXT("Я тебя не понял... Ты в порядке?"), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Извини, не расслышал. Можешь повторить?"), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Что-то не разобрал твоих слов."), TEXT("Neutral")));
			return true;

		default:
			break;
		}
		break;
	}

	// Shared fallback for remaining generic events (Agree / Refuse / Idle_Bark / Player_Left)
	switch (Event)
	{
	case ENPCSpeechEvent::Agree:
		OutLines.Add(MakeLine(TEXT("Договорились."), TEXT("Friendly")));
		OutLines.Add(MakeLine(TEXT("По рукам."), TEXT("Friendly")));
		OutLines.Add(MakeLine(TEXT("Хорошо, так и сделаем."), TEXT("Friendly")));
		return true;
	case ENPCSpeechEvent::Refuse:
		OutLines.Add(MakeLine(TEXT("Нет. Даже не проси."), TEXT("Neutral")));
		OutLines.Add(MakeLine(TEXT("Не выйдет."), TEXT("Neutral")));
		OutLines.Add(MakeLine(TEXT("Отказываюсь."), TEXT("Neutral")));
		return true;
	case ENPCSpeechEvent::Idle_Bark:
		OutLines.Add(MakeLine(TEXT("Спокойный сегодня денёк…"), TEXT("Neutral")));
		OutLines.Add(MakeLine(TEXT("Интересно, что будет вечером."), TEXT("Neutral")));
		OutLines.Add(MakeLine(TEXT("Надо бы передохнуть."), TEXT("Neutral")));
		return true;
	case ENPCSpeechEvent::Player_Left:
		OutLines.Add(MakeLine(TEXT("Ну, ладно…"), TEXT("Neutral")));
		OutLines.Add(MakeLine(TEXT("Странный какой-то путник."), TEXT("Neutral")));
		OutLines.Add(MakeLine(TEXT("Ушёл, значит."), TEXT("Neutral")));
		return true;
	case ENPCSpeechEvent::Question_Acknowledge:
		OutLines.Add(MakeLine(TEXT("Понятно."), TEXT("Neutral")));
		OutLines.Add(MakeLine(TEXT("Ясно."), TEXT("Neutral")));
		OutLines.Add(MakeLine(TEXT("Вот как…"), TEXT("Neutral")));
		return true;
	default:
		return false;
	}
}
