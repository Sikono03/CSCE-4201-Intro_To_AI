# Test sentences: every system's output

A check mark means the output matches an accepted reference after normalizing case, punctuation and contractions.

| Recognized signs | Reference | Built-in dashboard grammar | Rule-based converter | T5, pretrained only | T5, fine-tuned | T5, fine-tuned, meaning check | Combined (displayed) |
|---|---|---|---|---|---|---|---|
| ME UNDERSTAND YOU | I understand you. | ✓ I understand you. | ✓ I understand you. | ✓ I understand you. | ✓ I understand you. | ✓ I understand you. | ✓ I understand you. |
| YOU NEED WATER YOU | Do you need water? | ✗ (none) | ✓ Do you need water? | ✗ You need water. | ✓ Do you need water? | ✓ Do you need water? | ✓ Do you need water? |
| ME NOT GO SCHOOL | I do not go to school. | ✓ I do not go to school. | ✓ I do not go to school. | ✗ I don't go school. | ✓ I do not go to school. | ✓ I do not go to school. | ✓ I do not go to school. |
| PLEASE GO SCHOOL | Please go to school. | ✗ (none) | ✓ Please go to school. | ✗ Please go school. | ✓ Please go to school. | ✓ Please go to school. | ✓ Please go to school. |
| YES ME HUNGRY | Yes, I am hungry. | ✗ (none) | ✓ Yes, I am hungry. | ✗ I don't like coffee. | ✓ Yes, I am hungry. | ✓ Yes, I am hungry. | ✓ Yes, I am hungry. |
| SORRY ME NOTUNDERSTAND YOU | Sorry, I do not understand you. | ✗ (none) | ✓ Sorry, I do not understand you. | ✗ Sorry me not understand you. | ✓ Sorry, I do not understand you. | ✓ Sorry, I do not understand you. | ✓ Sorry, I do not understand you. |
| ME LIKE HOME | I like home. | ✓ I like home. | ✓ I like home. | ✓ I like home. | ✓ I like home. | ✓ I like home. | ✓ I like home. |
| YOU LOVE WATER YOU | Do you love water? | ✗ (none) | ✓ Do you love water? | ✗ You love water. | ✓ Do you love water? | ✓ Do you love water? | ✓ Do you love water? |
| HELLO YOU NEED HELP YOU | Hello, do you need help? | ✗ (none) | ✓ Hello, do you need help? | ✗ Hello you need help. | ✓ Hello, do you need help? | ✓ Hello, do you need help? | ✓ Hello, do you need help? |
| ME WANT1 HELP | I want help. | ✓ I want help. | ✓ I want help. | ✓ I want help. | ✓ I want help. | ✓ I want help. | ✓ I want help. |
| SIKONO HUNGRY | Sikono is hungry. | ✗ (none) | ✓ Sikono is hungry. | ✗ Sikono hungry. | ✓ Sikono is hungry. | ✓ Sikono is hungry. | ✓ Sikono is hungry. |
| YOU NOT LIKE SCHOOL | You do not like school. | ✓ You do not like school. | ✓ You do not like school. | ✓ You don't like school. | ✗ You do not like to go to school. | ✓ You do not like school. | ✓ You do not like school. |
| ME NEED YOU HELP ME | I need you to help me. | ✗ (none) | ✓ I need you to help me. | ✗ I need you help me. | ✗ Do I need you to help me? | ✗ Do I need you to help me? | ✓ I need you to help me. |
| HOME ME LOVE | I love home. | ✗ (none) | ✓ I love home. | ✗ Home me love. | ✓ I love home. | ✓ I love home. | ✓ I love home. |
| NO THANKYOU | No, thank you. | ✗ (none) | ✓ No. Thank you. | ✓ No thank you. | ✓ No, thank you. | ✓ No, thank you. | ✓ No. Thank you. |
| ME NAME BAHAR | My name is Bahar. | ✗ (none) | ✓ My name is Bahar. | ✗ I name bahar. | ✓ My name is Bahar. | ✓ My name is Bahar. | ✓ My name is Bahar. |
| YOU UNDERSTAND YOU | Do you understand? | ✗ You understand you. | ✓ Do you understand? | ✗ You understand you. | ✓ Do you understand? | ✓ Do you understand? | ✓ Do you understand? |
| ME LOVE SCHOOL ME LIKE HOME | I love school. I like home. | ✗ (none) | ✓ I love school. I like home. | ✗ I love school me like home. | ✓ I love school. I like home. | ✓ I love school. I like home. | ✓ I love school. I like home. |
| YESTERDAY ME BUY BOOK | Yesterday I bought a book. | ✗ (none) | ✓ Yesterday I bought a book. | ✓ I bought a book yesterday. | ✓ Yesterday I bought a book. | ✓ Yesterday I bought a book. | ✓ Yesterday I bought a book. |
| SHE NOT HAPPY | She is not happy. | ✗ (none) | ✓ She is not happy. | ✓ She is not happy. | ✓ She is not happy. | ✓ She is not happy. | ✓ She is not happy. |
| WHERE YOU WORK | Where do you work? | ✗ (none) | ✓ Where do you work? | ✗ Where you work. | ✓ Where do you work? | ✓ Where do you work? | ✓ Where do you work? |
| MY FATHER DOCTOR | My father is a doctor. | ✗ (none) | ✓ My father is a doctor. | ✗ My father doctor. | ✓ My father is a doctor. | ✓ My father is a doctor. | ✓ My father is a doctor. |
| ME SHOULD STUDY | I should study. | ✗ (none) | ✓ I should study. | ✓ I should study. | ✓ I should study. | ✓ I should study. | ✓ I should study. |
| YOU HAVE PHONE YOU | Do you have a phone? | ✗ (none) | ✓ Do you have a phone? | ✗ You have phone. | ✓ Do you have a phone? | ✓ Do you have a phone? | ✓ Do you have a phone? |
| WE GO PARK TOMORROW | We will go to the park tomorrow. | ✗ (none) | ✓ We will go to the park tomorrow. | ✗ We go park tomorrow. | ✓ We will go to the park tomorrow. | ✓ We will go to the park tomorrow. | ✓ We will go to the park tomorrow. |
| HE CAN DRIVE | He can drive. | ✗ (none) | ✓ He can drive. | ✓ He can drive. | ✓ He can drive. | ✓ He can drive. | ✓ He can drive. |
| WHAT YOU EAT | What do you eat? | ✗ (none) | ✓ What do you eat? | ✗ What you eat. | ✓ What do you eat? | ✓ What do you eat? | ✓ What do you eat? |
| ME NEVER DRINK COFFEE | I never drink coffee. | ✗ (none) | ✓ I never drink coffee. | ✗ I don't drink coffee. | ✓ I never drink coffee. | ✓ I never drink coffee. | ✓ I never drink coffee. |
| THEY NOT UNDERSTAND ENGLISH | They do not understand English. | ✗ (none) | ✓ They do not understand English. | ✓ They don't understand English. | ✓ They do not understand English. | ✓ They do not understand English. | ✓ They do not understand English. |
| YOUR MOTHER WHERE | Where is your mother? | ✗ (none) | ✓ Where is your mother? | ✗ Your mother where. | ✓ Where is your mother? | ✓ Where is your mother? | ✓ Where is your mother? |
| ME TIRED TODAY | I am tired today. | ✗ (none) | ✓ I am tired today. | ✓ I am tired today. | ✓ I am tired today. | ✓ I am tired today. | ✓ I am tired today. |
| SHE LOVE READ | She loves to read. | ✗ (none) | ✓ She loves to read. | ✗ I love read. | ✓ She loves to read. | ✓ She loves to read. | ✓ She loves to read. |
| GOOD NIGHT | Good night. | ✗ (none) | ✓ Good night. | ✓ Good night. | ✓ Good night. | ✓ Good night. | ✓ Good night. |
| ME MUST GO WORK | I must go to work. | ✗ (none) | ✓ I must go to work. | ✗ I must go work. | ✓ I must go to work. | ✓ I must go to work. | ✓ I must go to work. |
| ME PAINT FENCE | I paint the fence. | ✗ (none) | ✗ I paint fence. | ✗ I paint fence. | ✓ I paint a fence. | ✓ I paint a fence. | ✓ I paint a fence. |
| HE PLUMBER | He is a plumber. | ✗ (none) | ✓ He is a plumber. | ✗ He plumber. | ✓ He is a plumber. | ✓ He is a plumber. | ✓ He is a plumber. |
| ME LIVE PLANO | I live in Plano. | ✗ (none) | ✓ I live in Plano. | ✗ I live plano. | ✓ I live in Plano. | ✓ I live in Plano. | ✓ I live in Plano. |
| WE CLIMB MOUNTAIN | We climb a mountain. | ✗ (none) | ✗ We climb mountain. | ✗ We climb mountain. | ✗ We climb to the mountain. | ✗ We climb to the mountain. | ✗ We climb to the mountain. |
| MY BROTHER PLAY GUITAR | My brother plays guitar. | ✗ (none) | ✓ My brother plays guitar. | ✗ My brother play guitar. | ✗ My brother plays a guitar. | ✗ My brother plays a guitar. | ✗ My brother plays a guitar. |
| SHE BAKE MUFFINS | She bakes muffins. | ✗ (none) | ✓ She bakes muffins. | ✗ She bake muffins. | ✓ She bakes muffins. | ✓ She bakes muffins. | ✓ She bakes muffins. |
| ME WANT SWEATER | I want a sweater. | ✗ (none) | ✗ I want sweater. | ✗ I want sweater. | ✓ I want a sweater. | ✓ I want a sweater. | ✓ I want a sweater. |
| KEISHA SNEEZE | Keisha sneezes. | ✗ (none) | ✗ Keisha is a sneeze. | ✗ Keisha sneeze. | ✓ Keisha sneezes. | ✓ Keisha sneezes. | ✓ Keisha sneezes. |
| YOU PLAY VIOLIN YOU | Do you play the violin? | ✗ (none) | ✓ Do you play violin? | ✗ You play violin. | ✗ Do you play a violin? | ✗ Do you play a violin? | ✗ Do you play a violin? |
| ME FROM NEBRASKA | I am from Nebraska. | ✗ (none) | ✓ I am from Nebraska. | ✗ Me from nebraska. | ✓ I am from Nebraska. | ✓ I am from Nebraska. | ✓ I am from Nebraska. |
| NEED WATER | I need water. | ✗ (none) | ✓ I need water. | ✓ I need water. | ✓ I need water. | ✓ I need water. | ✓ I need water. |
| ME WANT1 WANT1 WATER | I want water. | ✗ (none) | ✓ I want water. | ✓ I want water. | ✓ I want water. | ✓ I want water. | ✓ I want water. |
| THIRSTY THIRSTY | I am thirsty. | ✗ (none) | ✓ I am thirsty. | ✗ Thirsty. | ✓ I am thirsty. | ✓ I am thirsty. | ✓ I am thirsty. |
| UNDERSTAND | I understand. | ✗ (none) | ✓ I understand. | ✗ Understand. | ✓ I understand. | ✓ I understand. | ✓ I understand. |
| YOU YOU HUNGRY YOU | Are you hungry? | ✗ (none) | ✓ Are you hungry? | ✗ You hungry you. | ✓ Are you hungry? | ✓ Are you hungry? | ✓ Are you hungry? |
| me not understand | I do not understand. | ✗ (none) | ✓ I do not understand. | ✓ I don't understand. | ✓ I do not understand. | ✓ I do not understand. | ✓ I do not understand. |
| LIKE SCHOOL | I like school. | ✗ (none) | ✓ I like school. | ✗ Like school. | ✗ I like to go to school. | ✗ I like to school. | ✓ I like school. |
| HELLO ME ME HUNGRY | Hello, I am hungry. | ✗ (none) | ✓ Hello, I am hungry. | ✗ Hello me me hungry. | ✓ Hello, I am hungry. | ✓ Hello, I am hungry. | ✓ Hello, I am hungry. |
| PLEASE HELP ME ME | Please help me. | ✗ (none) | ✓ Please help me. | ✗ Please help me me. | ✓ Please help me. | ✓ Please help me. | ✓ Please help me. |
| SORRY | Sorry. | ✓ Sorry. | ✓ Sorry. | ✓ Sorry. | ✗ Sorry, I am sorry. | ✓ Sorry. | ✓ Sorry. |
