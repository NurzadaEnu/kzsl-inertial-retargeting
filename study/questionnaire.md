# Expert comparison: questionnaire

Blind paired comparison of world-delta transfer (A, equivalent to the Rokoko Studio Live retargeter) and the full method (B, world delta with REST-pose alignment, contact correction and penetration resolution); paper, Section 5.3, Table 13 and Appendix B.

## Procedure

- First page: the participant is told that this is an experiment on retargeting, that is, on the complete transfer of a signer's movement to a 3D avatar, and not a translation or sign synthesis system. The participant group (deaf native signer, interpreter, native signer who also works as an interpreter), age, age of KzSL acquisition and family language are recorded; participation is anonymous.
- One practice sign (радио), not analysed, followed by nine test signs in an order randomised for each participant.
- Each sign is played by two identical avatars side by side ("Avatar 1" on the left, "Avatar 2" on the right), synchronously, at the capture speed, with a static face. Which method is shown on which side is balanced across signs and participants and is not disclosed. Each pair can be played up to three times.
- The answers are converted from sides (Avatar 1 / Avatar 2) to methods (A / B) when they are saved; `method_on_left` in `responses_anonymised.csv` gives the method shown on the left.

## Questions (asked for every sign)

| # | Question (English; asked in Russian, explained in KzSL) | Answer options | Column |
|---|---|---|---|
| 1 | Which sign is this? (chosen by the participant) | the target gloss, three distractor glosses (shuffled), "don't know" | `answer`, `correct` |
| 2 | Which avatar shows the sign more clearly? | Avatar 1 / Avatar 2 / Equal | `clearer` |
| 3 | How natural is the signing? (each avatar) | 1 (unnatural) to 5 (like a real person), for each avatar | `naturalness_A`, `naturalness_B` |
| 4 | Which avatar places the arms and hands more accurately (contact with the face, body or other hand)? | Avatar 1 / Avatar 2 / Equal | `hands_more_accurate` |
| 5 | Does a hand visibly pass through the face, the body or the other hand? | yes / no, for each avatar | `pass_through_A`, `pass_through_B` |
| 6 | What makes the sign hard to understand? (optional) | free text | `comment` |

Original wording: 1. Какое это слово? (выбирает участник); 2. Какой аватар показывает жест понятнее?; 3. Насколько естественно исполнено (каждый аватар): неестественно … как живой человек; 4. У какого аватара положение рук и кистей точнее (касание лица, тела, другой руки)?; 5. Видно, что рука проходит сквозь лицо, тело или другую руку?; 6. Что мешает понять (необязательно).

## Signs and distractors

| Sign (gloss) | English | Distractors |
|---|---|---|
| радио (practice) | radio | ұялу (be ashamed), көке (father, colloquial), италия (Italy) |
| батарея | battery | ыстық (hot), ыңғайсыз (uncomfortable), у яд (poison) |
| денсаулық | health | мамонт (mammoth), шошқа (pig), вагон (carriage) |
| халық | people | ғимарат (building), қол (hand), экран (screen) |
| әдемі | beautiful | ысқыру (whistle), германия (Germany), түрік (Turk) |
| үндемеу | keep silent | үрлеу (blow), уайым (worry), циркуль (compass) |
| бал | honey | тұзды (salty), ұлы (great), арты (behind) |
| микроскоп | microscope | лазер (laser), самокат (scooter), формула (formula) |
| не | what | негіз (basis), солай (so), рөл (role) |
| пайда болу | appear | елшілік (embassy), зат (thing), лифт (lift) |

The motion files of these signs are in `data/sample` (see `data/sample/glosses.csv`).

## Files

- `responses_anonymised.csv`: all answers of the seven participants who completed the session (63 test and 7 practice judgements). Participant codes were replaced with E1–E7 in the order of participation; device tags and time stamps were removed. One further session stopped after the practice sign and is not included.
- `summary.csv`: the values of Table 13, recomputed from `responses_anonymised.csv`. Preferences: two-sided sign test with ties excluded; pass-through: exact McNemar test; naturalness: Wilcoxon signed-rank test over participant means.

The questionnaire page itself is not included, because it contains the Character Creator avatar, whose licence does not permit redistribution.
