# Test sentences: every system's output

A check mark means the output matches an accepted reference after normalizing case, punctuation and contractions.

| Recognized signs | Reference | Built-in dashboard grammar | Rule-based converter | T5, pretrained only | T5, fine-tuned | T5, fine-tuned, meaning check | Combined (displayed) |
|---|---|---|---|---|---|---|---|
| ME WANT1 WATER | I want water. | ✓ I want water. | ✓ I want water. | ✓ I want water. | ✓ I want water. | ✓ I want water. | ✓ I want water. |
| ME NEED HELP | I need help. | ✓ I need help. | ✓ I need help. | ✓ I need help. | ✓ I need help. | ✓ I need help. | ✓ I need help. |
| YOU NEED HELP YOU | Do you need help? | ✗ (none) | ✓ Do you need help? | ✗ You need help. | ✓ Do you need help? | ✓ Do you need help? | ✓ Do you need help? |
| ME NOT HUNGRY | I am not hungry. | ✓ I am not hungry. | ✓ I am not hungry. | ✓ I am not hungry. | ✓ I am not hungry. | ✓ I am not hungry. | ✓ I am not hungry. |
| YOU THIRSTY YOU | Are you thirsty? | ✗ (none) | ✓ Are you thirsty? | ✗ You thirsty you. | ✓ Are you thirsty? | ✓ Are you thirsty? | ✓ Are you thirsty? |
| ME GO SCHOOL | I go to school. | ✓ I go to school. | ✓ I go to school. | ✗ I go school. | ✓ I go to school. | ✓ I go to school. | ✓ I go to school. |
| PLEASE HELP ME | Please help me. | ✓ Please help me. | ✓ Please help me. | ✓ Please help me. | ✓ Please help me. | ✓ Please help me. | ✓ Please help me. |
| ME NOTUNDERSTAND YOU | I do not understand you. | ✓ I do not understand you. | ✓ I do not understand you. | ✓ I don't understand you. | ✓ I do not understand you. | ✓ I do not understand you. | ✓ I do not understand you. |
| YOU UNDERSTAND ME YOU | Do you understand me? | ✗ (none) | ✓ Do you understand me? | ✗ You understand me you. | ✓ Do you understand me? | ✓ Do you understand me? | ✓ Do you understand me? |
| HELLO ME HUNGRY | Hello, I am hungry. | ✗ (none) | ✓ Hello, I am hungry. | ✗ Hello me hungry. | ✓ Hello, I am hungry. | ✓ Hello, I am hungry. | ✓ Hello, I am hungry. |
| YES ME LIKE WATER | Yes, I like water. | ✗ (none) | ✓ Yes, I like water. | ✗ I like water. | ✓ Yes, I like water. | ✓ Yes, I like water. | ✓ Yes, I like water. |
| NO ME NOT WANT1 HELP | No, I do not want help. | ✗ (none) | ✓ No, I do not want help. | ✗ I don't want help. | ✓ No, I do not want help. | ✓ No, I do not want help. | ✓ No, I do not want help. |
| SORRY ME NOT UNDERSTAND | Sorry, I do not understand. | ✗ (none) | ✓ Sorry, I do not understand. | ✗ I don't understand. | ✓ Sorry, I do not understand. | ✓ Sorry, I do not understand. | ✓ Sorry, I do not understand. |
| THANKYOU | Thank you. | ✓ Thank you. | ✓ Thank you. | ✓ Thank you. | ✓ Thank you. | ✓ Thank you. | ✓ Thank you. |
| ME LOVE HOME | I love home. | ✓ I love home. | ✓ I love home. | ✓ I love home. | ✓ I love home. | ✓ I love home. | ✓ I love home. |
| ME WANT1 GO HOME | I want to go home. | ✗ (none) | ✓ I want to go home. | ✓ I want to go home. | ✓ I want to go home. | ✓ I want to go home. | ✓ I want to go home. |
| YOU LIKE SCHOOL YOU | Do you like school? | ✗ (none) | ✓ Do you like school? | ✗ You like school you. | ✗ Do you like to go to school? | ✓ Do you like school? | ✓ Do you like school? |
| ME NEED GO SCHOOL | I need to go to school. | ✗ (none) | ✓ I need to go to school. | ✗ I need to go school. | ✓ I need to go to school. | ✓ I need to go to school. | ✓ I need to go to school. |
| ME NAME COLTON | My name is Colton. | ✗ (none) | ✓ My name is Colton. | ✗ I name Colton. | ✓ My name is Colton. | ✓ My name is Colton. | ✓ My name is Colton. |
| BAHAR NEED HELP | Bahar needs help. | ✗ (none) | ✓ Bahar needs help. | ✗ Bahar need help. | ✓ Bahar needs help. | ✓ Bahar needs help. | ✓ Bahar needs help. |
| ME NOT LIKE SCHOOL | I do not like school. | ✓ I do not like school. | ✓ I do not like school. | ✓ I don't like school. | ✗ I do not like to go to school. | ✓ I do not like school. | ✓ I do not like school. |
| YOU GO HOME | You go home. | ✓ You go home. | ✓ You go home. | ✓ You go home. | ✓ You go home. | ✓ You go home. | ✓ You go home. |
| WATER ME WANT1 | I want water. | ✗ (none) | ✓ I want water. | ✓ I want water. | ✓ I want water. | ✓ I want water. | ✓ I want water. |
| ME HUNGRY ME WANT1 GO HOME | I am hungry. I want to go home. | ✗ (none) | ✓ I am hungry. I want to go home. | ✗ I want to go home. | ✓ I am hungry. I want to go home. | ✓ I am hungry. I want to go home. | ✓ I am hungry. I want to go home. |
| PLEASE GO HOME | Please go home. | ✗ (none) | ✓ Please go home. | ✓ Please go home. | ✓ Please go home. | ✓ Please go home. | ✓ Please go home. |
| ME LOVE YOU | I love you. | ✓ I love you. | ✓ I love you. | ✓ I love you. | ✓ I love you. | ✓ I love you. | ✓ I love you. |
| YOU HELP ME | You help me. | ✓ You help me. | ✓ You help me. | ✓ You help me. | ✓ You help me. | ✓ You help me. | ✓ You help me. |
| ME THIRSTY ME NEED WATER | I am thirsty. I need water. | ✗ (none) | ✓ I am thirsty. I need water. | ✗ I need water. | ✓ I am thirsty. I need water. | ✓ I am thirsty. I need water. | ✓ I am thirsty. I need water. |
| ME WANT1 YOU HELP ME | I want you to help me. | ✗ (none) | ✓ I want you to help me. | ✗ I want you help me. | ✗ Do I want you to help me? | ✗ Do I want you to help me? | ✓ I want you to help me. |
| YOU NOT UNDERSTAND ME | You do not understand me. | ✓ You do not understand me. | ✓ You do not understand me. | ✓ You don't understand me. | ✓ You do not understand me. | ✓ You do not understand me. | ✓ You do not understand me. |
| TOMORROW ME GO STORE | Tomorrow I will go to the store. | ✗ (none) | ✓ Tomorrow I will go to the store. | ✗ Tomorrow I go store. | ✓ Tomorrow I will go to the store. | ✓ Tomorrow I will go to the store. | ✓ Tomorrow I will go to the store. |
| YESTERDAY ME EAT PIZZA | Yesterday I ate pizza. | ✗ (none) | ✓ Yesterday I ate pizza. | ✗ Yesterday I eat pizza. | ✓ Yesterday I ate pizza. | ✓ Yesterday I ate pizza. | ✓ Yesterday I ate pizza. |
| YOUR NAME WHAT | What is your name? | ✗ (none) | ✓ What is your name? | ✗ Your name. | ✓ What is your name? | ✓ What is your name? | ✓ What is your name? |
| WHERE BATHROOM | Where is the bathroom? | ✗ (none) | ✓ Where is the bathroom? | ✗ Where bathroom. | ✓ Where is the bathroom? | ✓ Where is the bathroom? | ✓ Where is the bathroom? |
| MY MOTHER SICK | My mother is sick. | ✗ (none) | ✓ My mother is sick. | ✗ My mother sick. | ✓ My mother is sick. | ✓ My mother is sick. | ✓ My mother is sick. |
| SHE TEACHER | She is a teacher. | ✗ (none) | ✓ She is a teacher. | ✗ She teacher. | ✓ She is a teacher. | ✓ She is a teacher. | ✓ She is a teacher. |
| WE LEARN ASL | We learn ASL. | ✗ (none) | ✓ We learn ASL. | ✓ We learn asl. | ✓ We learn ASL. | ✓ We learn ASL. | ✓ We learn ASL. |
| HE NOT LIKE COFFEE | He does not like coffee. | ✗ (none) | ✓ He does not like coffee. | ✓ He doesn't like coffee. | ✓ He does not like coffee. | ✓ He does not like coffee. | ✓ He does not like coffee. |
| WHAT YOU WANT | What do you want? | ✗ (none) | ✓ What do you want? | ✗ What you want. | ✓ What do you want? | ✓ What do you want? | ✓ What do you want? |
| ME CAN HELP YOU | I can help you. | ✗ (none) | ✓ I can help you. | ✓ I can help you. | ✓ I can help you. | ✓ I can help you. | ✓ I can help you. |
| GOOD MORNING | Good morning. | ✗ (none) | ✓ Good morning. | ✓ Good morning. | ✓ Good morning. | ✓ Good morning. | ✓ Good morning. |
| HOW YOU | How are you? | ✗ (none) | ✓ How are you? | ✗ How you. | ✓ How are you? | ✓ How are you? | ✓ How are you? |
| NICE MEET YOU | Nice to meet you. | ✗ (none) | ✓ Nice to meet you. | ✗ Nice meet you. | ✓ Nice to meet you. | ✓ Nice to meet you. | ✓ Nice to meet you. |
| ME FINISH EAT | I already ate. | ✗ (none) | ✓ I already ate. | ✗ I finish eat. | ✓ I already ate. | ✓ I already ate. | ✓ I already ate. |
| THEY HAPPY | They are happy. | ✓ They are happy. | ✓ They are happy. | ✓ They are happy. | ✓ They are happy. | ✓ They are happy. | ✓ They are happy. |
| WHY YOU SAD | Why are you sad? | ✗ (none) | ✓ Why are you sad? | ✗ Why you sad. | ✓ Why are you sad? | ✓ Why are you sad? | ✓ Why are you sad? |
| MY FRIEND DEAF | My friend is deaf. | ✗ (none) | ✓ My friend is deaf. | ✗ My friend deaf. | ✓ My friend is deaf. | ✓ My friend is deaf. | ✓ My friend is deaf. |
| ME HAVE DOG | I have a dog. | ✗ (none) | ✓ I have a dog. | ✓ I have a dog. | ✓ I have a dog. | ✓ I have a dog. | ✓ I have a dog. |
| WHERE YOU LIVE | Where do you live? | ✗ (none) | ✓ Where do you live? | ✗ Where you live. | ✓ Where do you live? | ✓ Where do you live? | ✓ Where do you live? |
| SHE WANT LEARN ASL | She wants to learn ASL. | ✗ (none) | ✓ She wants to learn ASL. | ✗ I want to learn asl. | ✓ She wants to learn ASL. | ✓ She wants to learn ASL. | ✓ She wants to learn ASL. |
| ME TIRED ME WANT SLEEP | I am tired. I want to sleep. | ✗ (none) | ✓ I am tired. I want to sleep. | ✗ I want sleep. | ✓ I am tired. I want to sleep. | ✓ I am tired. I want to sleep. | ✓ I am tired. I want to sleep. |
| YOU CAN SIGN YOU | Can you sign? | ✗ (none) | ✓ Can you sign? | ✗ You can sign you. | ✓ Can you sign? | ✓ Can you sign? | ✓ Can you sign? |
| ME NOT HAVE MONEY | I do not have money. | ✗ (none) | ✓ I do not have money. | ✓ I don't have money. | ✓ I do not have money. | ✓ I do not have money. | ✓ I do not have money. |
| WHO SHE | Who is she? | ✗ (none) | ✓ Who is she? | ✗ Who she. | ✓ Who is she? | ✓ Who is she? | ✓ Who is she? |
| ME CANNOT GO | I cannot go. | ✗ (none) | ✓ I cannot go. | ✓ I cannot go. | ✓ I cannot go. | ✓ I cannot go. | ✓ I cannot go. |
| TOMORROW WE VISIT FAMILY | Tomorrow we will visit family. | ✗ (none) | ✓ Tomorrow we will visit family. | ✗ Tomorrow we visit family. | ✗ Tomorrow we will visit a family. | ✗ Tomorrow we will visit a family. | ✓ Tomorrow we will visit family. |
| ME RIDE BIKE | I ride a bike. | ✗ (none) | ✗ I ride bike. | ✗ I ride bike. | ✓ I ride a bike. | ✓ I ride a bike. | ✓ I ride a bike. |
| ME WANT HAMBURGER | I want a hamburger. | ✗ (none) | ✗ I want hamburger. | ✗ I want hamburger. | ✓ I want a hamburger. | ✓ I want a hamburger. | ✓ I want a hamburger. |
| SHE DANCE | She dances. | ✗ (none) | ✗ She is a dance. | ✗ She dance. | ✓ She dances. | ✓ She dances. | ✓ She dances. |
| ME LIVE DENTON | I live in Denton. | ✗ (none) | ✓ I live in Denton. | ✗ I live denton. | ✗ I live in Dallas. | ✓ I live in Denton. | ✓ I live in Denton. |
| MY SISTER NURSE | My sister is a nurse. | ✗ (none) | ✓ My sister is a nurse. | ✗ My sister nurse. | ✓ My sister is a nurse. | ✓ My sister is a nurse. | ✓ My sister is a nurse. |
| ME LIKE BASKETBALL | I like basketball. | ✗ (none) | ✓ I like basketball. | ✓ I like basketball. | ✗ I like to play basketball. | ✗ I like a basketball. | ✗ I like a basketball. |
| WE TRAVEL TEXAS TOMORROW | We will travel to Texas tomorrow. | ✗ (none) | ✗ We will travel texas tomorrow. | ✗ We travel texas tomorrow. | ✓ We will travel to Texas tomorrow. | ✓ We will travel to Texas tomorrow. | ✓ We will travel to Texas tomorrow. |
| YOU FAVORITE COLOR WHAT | What is your favorite color? | ✗ (none) | ✗ What do you favorite color? | ✗ You favorite color. | ✓ What is your favorite color? | ✓ What is your favorite color? | ✓ What is your favorite color? |
| ME NERVOUS TEST | I am nervous about the test. | ✗ (none) | ✗ I am nervous test. | ✗ I have a nervous test. | ✗ I am nervous. | ✗ I am nervous and test. | ✗ I am nervous and test. |
| TEACHER EXPLAIN HOMEWORK | The teacher explains the homework. | ✗ (none) | ✗ The teacher explains homework. | ✗ Teacher explain homework. | ✗ The teacher explains homework. | ✗ The teacher explains homework. | ✗ The teacher explains homework. |
| WANT1 WATER | I want water. | ✗ (none) | ✓ I want water. | ✓ I want water. | ✓ I want water. | ✓ I want water. | ✓ I want water. |
| HUNGRY | I am hungry. | ✗ (none) | ✓ I am hungry. | ✗ Hungry. | ✓ I am hungry. | ✓ I am hungry. | ✓ I am hungry. |
| ME ME WANT1 WATER WATER | I want water. | ✗ (none) | ✓ I want water. | ✓ I want water. | ✓ I want water. | ✓ I want water. | ✓ I want water. |
| NOTUNDERSTAND | I do not understand. | ✗ (none) | ✓ I do not understand. | ✗ Not understand. | ✓ I do not understand. | ✓ I do not understand. | ✓ I do not understand. |
| NEED HELP | I need help. | ✗ (none) | ✓ I need help. | ✓ I need help. | ✓ I need help. | ✓ I need help. | ✓ I need help. |
| ME / WANT1 / WATER | I want water. | ✗ (none) | ✓ I want water. | ✓ I want water. | ✓ I want water. | ✓ I want water. | ✓ I want water. |
| me want1 water | I want water. | ✗ (none) | ✓ I want water. | ✓ I want water. | ✓ I want water. | ✓ I want water. | ✓ I want water. |
| HELLO HELLO | Hello. | ✗ (none) | ✓ Hello. | ✗ Hello hello. | ✗ Hello, hello. | ✗ Hello, hello. | ✓ Hello. |
| THIRSTY ME | I am thirsty. | ✗ (none) | ✓ I am thirsty. | ✓ I am thirsty. | ✗ Am I thirsty? | ✗ Am I thirsty? | ✓ I am thirsty. |
| GO HOME | Go home. | ✗ (none) | ✓ Go home. | ✓ Go home. | ✓ Go home. | ✓ Go home. | ✓ Go home. |
| YES | Yes. | ✓ Yes. | ✓ Yes. | ✓ Yes. | ✗ Yes, I see. | ✓ Yes. | ✓ Yes. |
| LOVE YOU | I love you. | ✗ (none) | ✓ I love you. | ✗ Love you. | ✓ I love you. | ✓ I love you. | ✓ I love you. |
