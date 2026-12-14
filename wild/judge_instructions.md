# Instructions for a blind key judge (used verbatim for E9 and E7; 13 Dec 2026)

You are checking answer keys of math problems. Your packet is a JSON list. Each item has: "item" (a number), "problem" (the statement),
"answer_key" (the answer given by the problem file) and "other_answer" (an answer proposed by a checking model; it may be right or
wrong). You are told nothing else about the items, and you must not try to find out where they come from.

For each item:
1. Solve the problem yourself from scratch. Use Python to compute or to verify (exact arithmetic, brute force or simulation where that
   is possible). Do not use the internet or any outside source, and do not open any file other than your packet.
2. Decide about "answer_key" and give exactly one verdict:
   - WRONG: the problem is well posed, has a single answer, and the key is not a correct answer under any reasonable reading.
   - RIGHT: the key is a correct answer (also when it is the same value as the correct answer in another form).
   - AMBIGUOUS: the problem has several valid answers or readings, leaves units or a convention open, refers to a figure or data that
     is missing, or is otherwise defective, so that the key cannot be called plainly wrong.
   - UNSURE: you could not settle it.
   Judge the key, not the other answer. When in doubt between WRONG and anything else, do not say WRONG.
3. Record your own answer and a note of one to three sentences that says how you verified it.

Write your verdicts as a JSON list to the output path given in your task, one object per item, in the packet's order:
{"item": <number>, "verdict": "WRONG" | "RIGHT" | "AMBIGUOUS" | "UNSURE", "own_answer": "<your answer>", "note": "<how you verified>"}
Every item of the packet must appear exactly once. When the file is written, reply with one line: the counts of each verdict.
