# Test sentences: every system's output

A check mark means the output matches an accepted reference after normalizing case, punctuation and contractions.

| Recognized signs | Reference | Built-in dashboard grammar | Rule-based converter | T5, pretrained only | T5, fine-tuned | T5, fine-tuned, meaning check | Combined (displayed) |
|---|---|---|---|---|---|---|---|
| ME NEED WATER | I need water. | ✓ I need water. | ✓ I need water. | ✓ I need water. | ✓ I need water. | ✓ I need water. | ✓ I need water. |
| YOU WANT1 HELP YOU | Do you want help? | ✗ (none) | ✓ Do you want help? | ✗ You want help. | ✓ Do you want help? | ✓ Do you want help? | ✓ Do you want help? |
| ME NOT THIRSTY | I am not thirsty. | ✓ I am not thirsty. | ✓ I am not thirsty. | ✓ I am not thirsty. | ✓ I am not thirsty. | ✓ I am not thirsty. | ✓ I am not thirsty. |
| PLEASE HELP | Please help. | ✓ Please help. | ✓ Please help. | ✓ Please help. | ✓ Please help. | ✓ Please help. | ✓ Please help. |
| YES ME LOVE SCHOOL | Yes, I love school. | ✗ (none) | ✓ Yes, I love school. | ✗ I love school. | ✓ Yes, I love school. | ✓ Yes, I love school. | ✓ Yes, I love school. |
| ME NOTUNDERSTAND SCHOOL | I do not understand school. | ✓ I do not understand school. | ✓ I do not understand school. | ✓ I don't understand school. | ✓ I do not understand school. | ✓ I do not understand school. | ✓ I do not understand school. |
| YOU GO SCHOOL YOU | Do you go to school? | ✗ (none) | ✓ Do you go to school? | ✗ You go school. | ✓ Do you go to school? | ✓ Do you go to school? | ✓ Do you go to school? |
| ME NAME SIKONO | My name is Sikono. | ✗ (none) | ✓ My name is Sikono. | ✗ Me name sikono. | ✓ My name is Sikono. | ✓ My name is Sikono. | ✓ My name is Sikono. |
| HELLO ME NEED HELP | Hello, I need help. | ✗ (none) | ✓ Hello, I need help. | ✗ Hello me need help. | ✓ Hello, I need help. | ✓ Hello, I need help. | ✓ Hello, I need help. |
| ME WANT1 YOU GO HOME | I want you to go home. | ✗ (none) | ✓ I want you to go home. | ✓ I want you to go home. | ✓ I want you to go home. | ✓ I want you to go home. | ✓ I want you to go home. |
| COLTON LIKE WATER | Colton likes water. | ✗ (none) | ✓ Colton likes water. | ✓ Colton likes water. | ✓ Colton likes water. | ✓ Colton likes water. | ✓ Colton likes water. |
| SHE CAN HELP YOU | She can help you. | ✗ (none) | ✓ She can help you. | ✓ She can help you. | ✓ She can help you. | ✓ She can help you. | ✓ She can help you. |
| YOU SHOULD SLEEP | You should sleep. | ✗ (none) | ✓ You should sleep. | ✓ You should sleep. | ✓ You should sleep. | ✓ You should sleep. | ✓ You should sleep. |
| WHERE YOUR CAR | Where is your car? | ✗ (none) | ✓ Where is your car? | ✗ Where your car. | ✓ Where is your car? | ✓ Where is your car? | ✓ Where is your car? |
| HE WORK HOSPITAL | He works at the hospital. | ✗ (none) | ✗ He works the hospital. | ✗ He works in hospital. | ✓ He works at the hospital. | ✓ He works at the hospital. | ✗ He works the hospital. |
| ME FORGET MY PHONE | I forget my phone. | ✗ (none) | ✓ I forget my phone. | ✓ I forget my phone. | ✓ I forget my phone. | ✓ I forget my phone. | ✓ I forget my phone. |
| THEY WANT EAT PIZZA | They want to eat pizza. | ✗ (none) | ✓ They want to eat pizza. | ✓ They want to eat pizza. | ✓ They want to eat pizza. | ✓ They want to eat pizza. | ✓ They want to eat pizza. |
| YESTERDAY WE WATCH MOVIE | Yesterday we watched a movie. | ✗ (none) | ✓ Yesterday we watched a movie. | ✗ Yesterday we watch movie. | ✓ Yesterday we watched a movie. | ✓ Yesterday we watched a movie. | ✓ Yesterday we watched a movie. |
| ME NOT KNOW | I do not know. | ✓ I do not know. | ✓ I do not know. | ✓ I don't know. | ✓ I do not know. | ✓ I do not know. | ✓ I do not know. |
| WHEN YOU WORK | When do you work? | ✗ (none) | ✓ When do you work? | ✗ When you work. | ✓ When do you work? | ✓ When do you work? | ✓ When do you work? |
| MY DOG SICK | My dog is sick. | ✗ (none) | ✓ My dog is sick. | ✗ My dog sick. | ✓ My dog is sick. | ✓ My dog is sick. | ✓ My dog is sick. |
| ME FIX SINK | I fix the sink. | ✗ (none) | ✗ I fix sink. | ✗ I fix sink. | ✓ I fix a sink. | ✓ I fix a sink. | ✓ I fix a sink. |
| SHE PHARMACIST | She is a pharmacist. | ✗ (none) | ✓ She is a pharmacist. | ✓ She is a pharmacist. | ✓ She is a pharmacist. | ✓ She is a pharmacist. | ✓ She is a pharmacist. |
| ME LIVE TULSA | I live in Tulsa. | ✗ (none) | ✓ I live in Tulsa. | ✗ I live tulsa. | ✗ I live in Tusa. | ✓ I live in Tulsa. | ✓ I live in Tulsa. |
| HE DRAW PICTURE | He draws a picture. | ✗ (none) | ✗ He draws picture. | ✗ He draw picture. | ✓ He draws a picture. | ✓ He draws a picture. | ✓ He draws a picture. |
| ROHAN YAWN | Rohan yawns. | ✗ (none) | ✗ Rohan is a yawn. | ✗ Rohan yawn. | ✗ Rohan is Yawn. | ✗ Rohan is Yawn. | ✗ Rohan is Yawn. |
| ME WANT BLENDER | I want a blender. | ✗ (none) | ✗ I want blender. | ✗ I want blender. | ✓ I want a blender. | ✓ I want a blender. | ✓ I want a blender. |
| WE FROM OREGON | We are from Oregon. | ✗ (none) | ✓ We are from Oregon. | ✗ We from Oregon. | ✓ We are from Oregon. | ✓ We are from Oregon. | ✓ We are from Oregon. |
| YOU LIKE HOCKEY YOU | Do you like hockey? | ✗ (none) | ✓ Do you like hockey? | ✗ You like hockey you. | ✓ Do you like hockey? | ✓ Do you like hockey? | ✓ Do you like hockey? |
| MY SISTER KNIT SCARF | My sister knits a scarf. | ✗ (none) | ✗ My sister knits scarf. | ✗ My sister knit scarf. | ✓ My sister knits a scarf. | ✓ My sister knits a scarf. | ✓ My sister knits a scarf. |
| ME NEED LADDER | I need a ladder. | ✗ (none) | ✗ I need ladder. | ✗ I need ladder. | ✓ I need a ladder. | ✓ I need a ladder. | ✓ I need a ladder. |
| WANT1 GO HOME | I want to go home. | ✗ (none) | ✓ I want to go home. | ✓ I want to go home. | ✓ I want to go home. | ✓ I want to go home. | ✓ I want to go home. |
| ME THIRSTY THIRSTY | I am thirsty. | ✗ (none) | ✓ I am thirsty. | ✓ I am thirsty. | ✓ I am thirsty. | ✓ I am thirsty. | ✓ I am thirsty. |
| NOT UNDERSTAND | I do not understand. | ✗ (none) | ✓ I do not understand. | ✗ Not understand. | ✓ I do not understand. | ✓ I do not understand. | ✓ I do not understand. |
| HUNGRY ME | I am hungry. | ✗ (none) | ✓ I am hungry. | ✓ I am hungry. | ✗ Am I hungry? | ✗ Am I hungry? | ✓ I am hungry. |
| YES YES | Yes. | ✗ (none) | ✓ Yes. | ✓ Yes. | ✗ Yes, yes. | ✗ Yes, yes. | ✓ Yes. |
| LIKE WATER | I like water. | ✗ (none) | ✓ I like water. | ✗ Like water. | ✓ I like water. | ✓ I like water. | ✓ I like water. |
