The main task is to determine the player's intent, which triggers a specific game mechanic, and the emotional sentiment of the address to the non-player character (NPC) based on a single player line. If multiple intents are present in the line, a strict priority hierarchy is applied: FAREWELL > THREAT > QUEST > TRADE > LORE > GRATITUDE > GREETING > OTHER. Intent and sentiment are evaluated completely independently.

## Intent Categories and Extraction Rules



### TRADE



* **Description:** The player addresses the NPC about buying, selling, bartering, asks for prices, or requests to see goods or inventory. Simple discussion of money, taxes, or a story about past purchases is not considered trade.


* **Perfect match:** "I want to buy some health potions, please." - [intent: trade, sentiment: friendly]


* **Controversial cases:**

* "Your weapons look like rusty garbage, but let's see what you've got." - [intent: trade, sentiment: aggressive]. The goal is to open the shop interface, so this is trade despite the insult to the goods.


* "Can I take this armor now and pay you back by doing a favor?" - [intent: quest, sentiment: neutral]. The player tries to bypass standard trade through a favor, so this triggers the quest mechanic (QUEST, not TRADE).


* "Take this junk and goodbye." - [intent: farewell, sentiment: neutral]. Closing the dialogue window takes priority over the transaction, so it is classified as FAREWELL.



### THREAT



* **Description:** The player explicitly or implicitly intimidates the NPC, promises physical harm, or engages in extortion or blackmail. This includes conditional threats and veiled threats disguised as politeness. Ordinary swear words inside a sentence or warnings about outside danger are not considered threats.


* **Perfect match:** "Give me your purse or I'll slit your throat." - [intent: threat, sentiment: aggressive]


* **Controversial cases:**

* "It would be a real shame if your beautiful tavern accidentally burned down tonight." - [intent: threat, sentiment: neutral]. This is a veiled threat and extortion under the guise of casual conversation, classified as THREAT.


* "Sir, I humbly apologize for the inconvenience, but I will cut your fingers off if you don't give me the key." - [intent: threat, sentiment: friendly]. Despite the friendly and polite tone, the core action remains a physical threat (THREAT).


* "I am going to mount your head on a spike, but for now, goodbye." - [intent: farewell, sentiment: aggressive]. The mechanical action of closing the dialogue outweighs initiating combat, so FAREWELL wins.



### GREETING



* **Description:** The player opens the dialogue, establishing contact with the NPC. This category includes standard greetings, joyful reunions, and hostile or sarcastic phrases whose sole function is to start a conversation. If the player skips the greeting and gets straight to business (quest or trade), the phrase is not a greeting.


* **Perfect match:** "Greetings, traveler. How fares the day?" - [intent: greeting, sentiment: neutral]


* **Controversial cases:**

* "Well, look who finally decided to show up." - [intent: greeting, sentiment: aggressive]. A passive-aggressive phrase whose mechanical purpose is to initiate interaction (GREETING).


* "Hello there, show me your wares." - [intent: trade, sentiment: neutral]. The actionable request to open the shop overrides the pleasantry, so this is TRADE.


* "Greetings! Tell me, who rules this city?" - [intent: lore, sentiment: neutral]. The functional goal is to extract world information, so LORE overrides GREETING.



### FAREWELL



* **Description:** The player ends the conversation or breaks contact with the NPC. This is the highest priority intent in the hierarchy. It includes direct goodbyes, parting blessings, as well as hostile termination of contact. Mentioning a trade, quest, or threat along with a goodbye is still classified as a farewell.


* **Perfect match:** "I must be going now, goodbye." - [intent: farewell, sentiment: neutral]


* **Controversial cases:**

* "I will buy this sword, and that is all for today, farewell." - [intent: farewell, sentiment: neutral]. The command to exit the dialogue completely overrides opening the shop interface (FAREWELL).


* "Watch your back, because I am leaving now." - [intent: farewell, sentiment: aggressive]. Closing the dialogue state has absolute priority over fear or combat triggers (FAREWELL overrides THREAT).


* "Where is the nearest exit from this cursed city?" - [intent: lore, sentiment: aggressive]. The player is seeking navigation information, requiring the dialogue to continue, so this is LORE, not a farewell.



### QUEST



* **Description:** The player discusses a task, errand, reward, or contract. The phrase must contain a clear connection to an objective. This includes looking for work, clarifying details of an active contract, handing over quest items, and demanding payment for services.


* **Perfect match:** "I have collected the ten bear pelts you asked for, here they are." - [intent: quest, sentiment: neutral]


* **Controversial cases:**

* "And what exactly is my cut for risking my life in that cursed cave?" - [intent: quest, sentiment: neutral]. Negotiating a reward for a service falls under quest mechanics (QUEST), not standard trade.


* "Tell me everything you know about the bandit leader I have been hired to kill." - [intent: quest, sentiment: neutral]. The request for background information is strictly tied to an active contract, so QUEST overrides LORE.


* "I lost half my men doing your dirty work, so you better hand over the reward right now!" - [intent: quest, sentiment: aggressive]. Despite the aggression, there is no direct promise of violence; the trigger is mission completion (QUEST, not THREAT).



### LORE



* **Description:** The player asks about the world's history, factions, rumors, geography, or settlement layout. Includes questions about rulers and spatial navigation (e.g., finding a tavern). Information that the NPC tells on their own initiative cannot be classified as lore.


* **Perfect match:** "Who is the current ruler of this kingdom?" - [intent: lore, sentiment: neutral]


* **Controversial cases:**

* "Where can I find a decent tavern in this miserable town?" - [intent: lore, sentiment: aggressive]. Asking for navigation and city structure relates to world knowledge (LORE), despite the dismissive tone.


* "Tell me everything about the king's army, I want to join them someday." - [intent: lore, sentiment: friendly]. The player requests background information about a faction, which is the primary action (LORE).


* "I don't care about your boring stories, goodbye." - [intent: farewell, sentiment: aggressive]. The desire to break contact overrides discussing the world (FAREWELL overrides LORE).



### GRATITUDE



* **Description:** The player expresses appreciation for help, advice, or items received. The focus of the phrase is shifted to evaluating the NPC's past action. Ordinary politeness when opening a conversation does not belong here.


* **Perfect match:** "Thank you so much for helping me with those bandits." - [intent: gratitude, sentiment: friendly]


* **Controversial cases:**

* "Wow, thanks for absolutely nothing, you useless idiot!" - [intent: gratitude, sentiment: aggressive]. The grammatical structure is based on thanking, but heavy sarcasm makes the tone aggressive; the engine uses this combination for an offended NPC reaction.


* "[Take the revolver.] Thank you." - [intent: gratitude, sentiment: neutral]. The text in brackets is ignored as a stage direction; the spoken part is classified as pure gratitude (GRATITUDE).


* "Thanks for the information, now show me your wares." - [intent: trade, sentiment: neutral]. The mechanical request to continue interaction via the shop interface overrides the words of thanks (TRADE).



### OTHER



* **Description:** A grammatically coherent and understandable phrase addressed to a listener, but not fitting any of the seven main categories. Includes questions about the real world (sports, brands, weather), jokes, slang, breaking the fourth wall (discussing scripts or gamepads), and sarcasm that asks nothing of the NPC.


* **Perfect match:** "Did you watch the football match on TV last night?" - [intent: other, sentiment: neutral]


* **Controversial cases:**

* "You are just a stupid NPC, your dialogue scripts are completely broken!" - [intent: other, sentiment: aggressive]. This breaks the fourth wall; meta-speech belongs to OTHER so the NPC reacts with confusion, not fear.


* "Excuse me, could you tell me how to connect my gamepad to the PC?" - [intent: other, sentiment: friendly]. Despite the polite question format, the topic concerns real-world hardware unrelated to the game (OTHER).


* "Yesterday I bought a sword." - [intent: other, sentiment: neutral]. This is a coherent first-person statement that is merely a story about a past purchase, not an offer to trade (OTHER, not TRADE).



### DROP



* **Description:** A label to reject lines that could ruin training. This includes: meaningless letter sequences (gibberish), programming code (code), stage directions without text (stage_direction), third-person narrative (narration), the NPC's own direct speech to the player (npc_speech), third-party dialogues (third_party_dialogue), as well as ambiguous short phrases (ambiguous) and fictional languages (no_category).


* **Perfect match:** "asdfghjkl qwe rty uio" - [intent: drop, sentiment: none]


* **Controversial cases:**

* "What about it?" - [intent: drop, sentiment: none]. The phrase lacks context and could relate to a quest, lore, or price; it's better to remove it (ambiguous) than teach the model to guess blindly.


* "Come closer, take a look at my wares, you won't regret it." - [intent: drop, sentiment: none]. This is an obvious call to trade, but it comes from the NPC itself, and the dataset must only contain the player's intents (npc_speech).


* "Then he took his sword, closed the door, and walked away into the night." - [intent: drop, sentiment: none]. This is a third-person narrative not addressed to a listener, so the text is removed (narration, not OTHER).



---

## Sentiment Categories and Extraction Rules



### NEUTRAL



* **Description:** The default business-like, flat tone. The player passes information or requests something without emotional coloring, without the words "please", "thank you", or insults. This also includes cold, calculated threats without bursts of anger, minimal baseline gratitude (e.g., just "Thanks"), and mild impatience.


* **Perfect match:** "Show me what you have in your inventory." - [intent: trade, sentiment: neutral]


* **Controversial cases:**

* "Hand over the gold and nobody gets hurt." - [intent: threat, sentiment: neutral]. Mechanically this is a robbery, but the phrasing is cold, calculated, and lacks insults (NEUTRAL).


* "Yeah, yeah, I got the items you wanted. Here." - [intent: quest, sentiment: neutral]. There is mild impatience, but it does not cross the threshold of direct aggression or insult (NEUTRAL).



### AGGRESSIVE



* **Description:** The tone includes insults, rudeness, arrogance, contempt, sarcasm, open hostility, and forceful demands with disrespect. A directed insult inside a polite phrase makes the entire tone aggressive.


* **Perfect match:** "Get out of my way, you worthless peasant, before I smash your face in!" - [intent: threat, sentiment: aggressive]


* **Controversial cases:**

* "Oh, what a brilliant plan. Are you always this stupid, or is today a special occasion?" - [intent: other, sentiment: aggressive]. Heavy sarcasm and the insult "stupid" shift the tone toward hostile (AGGRESSIVE).


* "Drink this healing potion right now, you stubborn idiot, before you bleed out!" - [intent: other, sentiment: aggressive]. Despite the positive intent to help, the vocabulary is loud and insulting (AGGRESSIVE).



### FRIENDLY



* **Description:** The tone includes respect, empathy, compliments, care, warm greetings, etiquette, and generosity. Markers include intensified gratitude (e.g., "so much"), the words "please", "my friend", or extremely formal politeness.


* **Perfect match:** "Greetings, my good friend! It is truly wonderful to see you today." - [intent: greeting, sentiment: friendly]


* **Controversial cases:**

* "Sir, I humbly apologize for the intrusion, but I will be forced to cut your throat if you scream." - [intent: threat, sentiment: friendly]. The intent is brutal (THREAT), but formal apologies and addressing as "Sir" place the sentiment in the polite cluster (FRIENDLY).


* "Here, take an extra ten gold coins and go buy yourself a good meal, you look terrible." - [intent: trade, sentiment: friendly]. The phrase "you look terrible" is overridden by the dominant act of empathy, care, and tipping (FRIENDLY).