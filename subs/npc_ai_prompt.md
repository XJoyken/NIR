Основная задача состоит в том, чтобы на основе одной реплики игрока определить его намерение (интент), запускающее определенную игровую механику, и эмоциональную тональность обращения к неигровому персонажу (NPC). Если в реплике присутствует сразу несколько намерений, применяется строгая иерархия приоритетов: FAREWELL > THREAT > QUEST > TRADE > LORE > GRATITUDE > GREETING > OTHER. Намерение и тональность оцениваются абсолютно независимо друг от друга.

## Категории намерений (Intents) и правила их извлечения



### TRADE (Торговля)



* **Описание:** Игрок обращается к NPC по вопросам покупки, продажи, бартера, узнает цены, просит показать товары или инвентарь. Простое обсуждение денег, налогов или рассказ о прошлых покупках не является торговлей.


* **Идеальное совпадение:** "I want to buy some health potions, please." - [intent: trade, sentiment: friendly]


* **Спорные случаи:**

* "Your weapons look like rusty garbage, but let's see what you've got." - [intent: trade, sentiment: aggressive]. Цель — открыть интерфейс магазина, поэтому это торговля, несмотря на оскорбление товаров.


* "Can I take this armor now and pay you back by doing a favor?" - [intent: quest, sentiment: neutral]. Игрок пытается обойти стандартную торговлю через услугу, поэтому это запускает квестовую механику (QUEST, а не TRADE).


* "Take this junk and goodbye." - [intent: farewell, sentiment: neutral]. Закрытие диалогового окна имеет приоритет над сделкой, поэтому классифицируется как FAREWELL.



### THREAT (Угроза)



* **Описание:** Игрок явно или скрыто запугивает NPC, обещает физическую расправу, занимается вымогательством или шантажом. Сюда входят условные угрозы и завуалированные угрозы под видом вежливости. Обычные ругательства внутри предложения или предупреждения о сторонней опасности угрозой не считаются.


* **Идеальное совпадение:** "Give me your purse or I'll slit your throat." - [intent: threat, sentiment: aggressive]


* **Спорные случаи:**

* "It would be a real shame if your beautiful tavern accidentally burned down tonight." - [intent: threat, sentiment: neutral]. Это завуалированная угроза и вымогательство под видом случайного разговора, классифицируется как THREAT.


* "Sir, I humbly apologize for the inconvenience, but I will cut your fingers off if you don't give me the key." - [intent: threat, sentiment: friendly]. Несмотря на дружелюбный и вежливый тон, базовым действием остается физическая угроза (THREAT).


* "I am going to mount your head on a spike, but for now, goodbye." - [intent: farewell, sentiment: aggressive]. Механическое действие закрытия диалога перевешивает начало боя, поэтому побеждает FAREWELL.



### GREETING (Приветствие)



* **Описание:** Игрок открывает диалог, устанавливает контакт с NPC. К категории относятся стандартные приветствия, радостные встречи и враждебные или саркастичные фразы, единственная функция которых — начать разговор. Если игрок пропускает приветствие и переходит к делу (квесту или торговле), фраза не является приветствием.


* **Идеальное совпадение:** "Greetings, traveler. How fares the day?" - [intent: greeting, sentiment: neutral]


* **Спорные случаи:**

* "Well, look who finally decided to show up." - [intent: greeting, sentiment: aggressive]. Пассивно-агрессивная фраза, механическая цель которой — инициировать взаимодействие (GREETING).


* "Hello there, show me your wares." - [intent: trade, sentiment: neutral]. Действенное требование открыть магазин перевешивает любезность, поэтому это TRADE.


* "Greetings! Tell me, who rules this city?" - [intent: lore, sentiment: neutral]. Функциональная цель — извлечь информацию о мире, поэтому LORE перевешивает GREETING.



### FAREWELL (Прощание)



* **Описание:** Игрок завершает разговор или прерывает контакт с NPC. Это самый приоритетный интент в иерархии. Включает прямые прощания, благословения на дорогу, а также враждебное прекращение общения. Упоминание сделки, задания или угрозы вместе с прощанием все равно классифицируется как прощание.


* **Идеальное совпадение:** "I must be going now, goodbye." - [intent: farewell, sentiment: neutral]


* **Спорные случаи:**

* "I will buy this sword, and that is all for today, farewell." - [intent: farewell, sentiment: neutral]. Команда на выход из диалога полностью перекрывает открытие интерфейса магазина (FAREWELL).


* "Watch your back, because I am leaving now." - [intent: farewell, sentiment: aggressive]. Закрытие статуса диалога имеет абсолютный приоритет над триггерами страха или боя (FAREWELL перевешивает THREAT).


* "Where is the nearest exit from this cursed city?" - [intent: lore, sentiment: aggressive]. Игрок ищет информацию о навигации, требуя продолжения диалога, поэтому это LORE, а не прощание.



### QUEST (Квест)



* **Описание:** Игрок обсуждает задание, поручение, награду или контракт. Фраза должна содержать явную связь с задачей. Это включает поиск работы, уточнение деталей активного контракта, передачу квестовых предметов и требования оплаты за услуги.


* **Идеальное совпадение:** "I have collected the ten bear pelts you asked for, here they are." - [intent: quest, sentiment: neutral]


* **Спорные случаи:**

* "And what exactly is my cut for risking my life in that cursed cave?" - [intent: quest, sentiment: neutral]. Переговоры о награде за услугу относятся к механике квестов (QUEST), а не к стандартной торговле.


* "Tell me everything you know about the bandit leader I have been hired to kill." - [intent: quest, sentiment: neutral]. Запрос фоновой информации строго привязан к активному контракту, поэтому QUEST перевешивает LORE.


* "I lost half my men doing your dirty work, so you better hand over the reward right now!" - [intent: quest, sentiment: aggressive]. Несмотря на агрессию, здесь нет прямого обещания насилия, триггером выступает завершение миссии (QUEST, а не THREAT).



### LORE (Лор)



* **Описание:** Игрок просит рассказать об истории мира, фракциях, слухах, географии или устройстве поселений. Включает вопросы о правителях и навигации в пространстве (например, поиск таверны). Информацию, которую NPC рассказывает сам по своей инициативе, относить к лору нельзя.


* **Идеальное совпадение:** "Who is the current ruler of this kingdom?" - [intent: lore, sentiment: neutral]


* **Спорные случаи:**

* "Where can I find a decent tavern in this miserable town?" - [intent: lore, sentiment: aggressive]. Поиск маршрута и структуры города относится к знаниям о мире (LORE), несмотря на пренебрежительный тон.


* "Tell me everything about the king's army, I want to join them someday." - [intent: lore, sentiment: friendly]. Игрок запрашивает фоновую информацию о фракции, что является первичным действием (LORE).


* "I don't care about your boring stories, goodbye." - [intent: farewell, sentiment: aggressive]. Желание разорвать контакт перевешивает обсуждение мира (FAREWELL перевешивает LORE).



### GRATITUDE (Благодарность)



* **Описание:** Игрок выражает признательность за помощь, советы или переданные предметы. Фокус фразы смещен на оценку прошлого действия NPC. Обычная вежливость при открытии разговора сюда не относится.


* **Идеальное совпадение:** "Thank you so much for helping me with those bandits." - [intent: gratitude, sentiment: friendly]


* **Спорные случаи:**

* "Wow, thanks for absolutely nothing, you useless idiot!" - [intent: gratitude, sentiment: aggressive]. Грамматическая структура основана на благодарности, но тяжелый сарказм делает тон агрессивным; движок использует эту комбинацию для обиженной реакции NPC.


* "[Take the revolver.] Thank you." - [intent: gratitude, sentiment: neutral]. Текст в скобках игнорируется как сценическая ремарка, произнесенная часть классифицируется как чистая благодарность (GRATITUDE).


* "Thanks for the information, now show me your wares." - [intent: trade, sentiment: neutral]. Механический запрос на продолжение взаимодействия через интерфейс магазина перевешивает слова благодарности (TRADE).



### OTHER (Другое)



* **Описание:** Грамматически связная и понятная фраза, адресованная слушателю, но не подходящая ни под одну из семи основных категорий. Включает вопросы о реальном мире (спорт, бренды, погода), шутки, сленг, разрушение четвертой стены (обсуждение скриптов или геймпада) и сарказм, который ничего не просит у NPC.


* **Идеальное совпадение:** "Did you watch the football match on TV last night?" - [intent: other, sentiment: neutral]


* **Спорные случаи:**

* "You are just a stupid NPC, your dialogue scripts are completely broken!" - [intent: other, sentiment: aggressive]. Это разрушение четвертой стены; мета-речь относится к OTHER, чтобы NPC реагировал замешательством, а не страхом.


* "Excuse me, could you tell me how to connect my gamepad to the PC?" - [intent: other, sentiment: friendly]. Несмотря на вежливый формат вопроса, тема касается реального оборудования, не связанного с игрой (OTHER).


* "Yesterday I bought a sword." - [intent: other, sentiment: neutral]. Это связное утверждение от первого лица, являющееся лишь историей о прошлой покупке, а не предложением торговли (OTHER, а не TRADE).



### DROP (Отбраковка)



* **Описание:** Метка для отклонения строк, которые могут испортить обучение. Сюда попадают: бессмысленный набор букв (gibberish), программный код (code), сценические ремарки без текста (stage_direction), повествование от третьего лица (narration), прямая речь самого NPC к игроку (npc_speech), диалоги сторонних лиц (third_party_dialogue), а также неоднозначные короткие фразы (ambiguous) и вымышленные языки (no_category).


* **Идеальное совпадение:** "asdfghjkl qwe rty uio" - [intent: drop, sentiment: none]


* **Спорные случаи:**

* "What about it?" - [intent: drop, sentiment: none]. Фраза лишена контекста и может относиться к квесту, лору или цене; лучше удалить (ambiguous), чем учить модель слепому угадыванию.


* "Come closer, take a look at my wares, you won't regret it." - [intent: drop, sentiment: none]. Это очевидный призыв к торговле, но он исходит от самого NPC, а набор данных должен содержать только намерения игрока (npc_speech).


* "Then he took his sword, closed the door, and walked away into the night." - [intent: drop, sentiment: none]. Это повествование от третьего лица, не адресованное слушателю, поэтому текст удаляется (narration, а не OTHER).



---

## Тональность (Sentiment) и правила ее извлечения



### NEUTRAL (Нейтральная)



* **Описание:** Деловой, ровный тон по умолчанию. Игрок передает информацию или запрашивает что-то без эмоциональной окраски, слов "пожалуйста", "спасибо" или оскорблений. Сюда же относятся холодные, расчетливые угрозы без вспышек гнева, минимальная базовая благодарность (например, просто "Thanks") и легкое нетерпение.


* **Идеальное совпадение:** "Show me what you have in your inventory." - [intent: trade, sentiment: neutral]


* **Спорные случаи:**

* "Hand over the gold and nobody gets hurt." - [intent: threat, sentiment: neutral]. Механически это ограбление, но формулировка холодная, расчетливая и лишена оскорблений (NEUTRAL).


* "Yeah, yeah, I got the items you wanted. Here." - [intent: quest, sentiment: neutral]. Присутствует легкое нетерпение, но оно не переходит порог прямой агрессии или оскорбления (NEUTRAL).



### AGGRESSIVE (Агрессивная)



* **Описание:** Тон включает оскорбления, грубость, высокомерие, презрение, сарказм, открытую враждебность и силовые требования с неуважением. Направленное оскорбление внутри вежливой фразы делает весь тон агрессивным.


* **Идеальное совпадение:** "Get out of my way, you worthless peasant, before I smash your face in!" - [intent: threat, sentiment: aggressive]


* **Спорные случаи:**

* "Oh, what a brilliant plan. Are you always this stupid, or is today a special occasion?" - [intent: other, sentiment: aggressive]. Тяжелый сарказм и оскорбление "stupid" смещают тон в сторону враждебного (AGGRESSIVE).


* "Drink this healing potion right now, you stubborn idiot, before you bleed out!" - [intent: other, sentiment: aggressive]. Несмотря на позитивное намерение помочь, лексика громкая и оскорбительная (AGGRESSIVE).



### FRIENDLY (Дружелюбная)



* **Описание:** Тон включает уважение, сочувствие, комплименты, заботу, теплые приветствия, этикет и щедрость. Маркерами выступают усиленные благодарности (например, "so much"), слова "please", "my friend" или крайне формальная вежливость.


* **Идеальное совпадение:** "Greetings, my good friend! It is truly wonderful to see you today." - [intent: greeting, sentiment: friendly]


* **Спорные случаи:**

* "Sir, I humbly apologize for the intrusion, but I will be forced to cut your throat if you scream." - [intent: threat, sentiment: friendly]. Интент жестокий (THREAT), но формальные извинения и обращение "Sir" помещают тональность в вежливый кластер (FRIENDLY).


* "Here, take an extra ten gold coins and go buy yourself a good meal, you look terrible." - [intent: trade, sentiment: friendly]. Фраза "ужасно выглядишь" перекрывается доминирующим актом эмпатии, заботы и чаевыми (FRIENDLY).