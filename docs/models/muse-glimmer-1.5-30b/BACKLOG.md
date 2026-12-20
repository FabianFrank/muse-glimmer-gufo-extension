# Muse Glimmer 1.5 30B backlog

Open work. None of it has been measured yet.

1. **[context] More than 262,144 tokens.** The model allows 1,048,576. By its
   size such a session fits in memory (4.7 GB since E18), but none has been run.
2. **[quality] Accuracy against transformers past 32,768 tokens.** Longer
   prompts are only checked by what the model finds in them
   ([QUALITY.md](QUALITY.md)).
3. **[vision] Prefix reuse for a new question about the same image.** Follow-ups
   in a chat reuse the image; the same image in a new chat is encoded again.
4. **[vision] Video.** Gufo's chat messages carry images only, so this starts
   with a change to upstream Gufo.
