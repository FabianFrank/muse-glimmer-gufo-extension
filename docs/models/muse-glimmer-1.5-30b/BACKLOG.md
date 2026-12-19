# Muse Glimmer 1.5 30B backlog

Open work. None of it has been measured yet.

1. **[context] More than 262,144 tokens.** The model allows 1,048,576. By its
   size such a session fits in memory (14 GB), but none has been run.
2. **[memory] INT4 storage of the global layers' keys and values.** They are
   already rounded to 4 bits with the trained grid but stored as binary16.
   Packed, a session would take about 1.4 GB instead of 3.8 at the default
   context, and 4.7 instead of 14 at 1,048,576 tokens (calculated). It helps
   several long sessions at once and the prompt cache; one session fits without
   it.
3. **[quality] Accuracy against transformers past 32,768 tokens.** Longer
   prompts are only checked by what the model finds in them
   ([QUALITY.md](QUALITY.md)).
4. **[vision] Prefix reuse for a new question about the same image.** Follow-ups
   in a chat reuse the image; the same image in a new chat is encoded again.
5. **[cli] `gufo prompt` and `gufo chat`.** Only `serve llm` and `bench` have
   been run.
6. **[vision] Video.** Gufo's chat messages carry images only, so this starts
   with a change to upstream Gufo.
