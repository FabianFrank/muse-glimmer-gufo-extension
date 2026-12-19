# Muse Glimmer 1.5 30B backlog

Open work. None of it has been measured yet.

1. **[memory] INT4 storage of the global layers' keys and values.** They are
   already rounded to 4 bits with the trained grid but stored as binary16. Those
   layers hold nearly all of a session's memory, which grows with the context.
2. **[context] The full 1,048,576 tokens.** Only the default of 262,144 and less
   has been used. Needs item 1 to be practical, and a quality check at depth.
3. **[quality] llama.cpp comparison past the sliding window.** The current one
   stops at short prompts ([QUALITY.md](QUALITY.md#llamacpp)).
4. **[vision] Prefix reuse for a new question about the same image.** Follow-ups
   in a chat reuse the image; the same image in a new chat is encoded again.
5. **[cli] `gufo prompt` and `gufo chat`.** Only `serve llm` and `bench` have
   been run.
6. **[vision] Video.** Gufo's chat messages carry images only, so this starts
   with a change to upstream Gufo.
