"""
generate_ai_speech.py

Batch-generates Telugu AI speech using AI4Bharat's Indic Parler-TTS,
saving multiple takes per sentence into data/ai_generated/ so you can
pick the most natural-sounding one for each.

Improvements over the first version:
- More expressive/descriptive voice prompts (Parler-TTS responds directly
  to how descriptive and specific the prompt is -- vague prompts like
  "calm tone" tend to produce flatter, more monotone pitch than prompts
  that explicitly ask for pitch variation and emotional emphasis).
- Generates N_TAKES variants per sentence, so you can keep the best one
  and discard flat/robotic-sounding takes instead of being stuck with
  whatever came out on the first try.
"""

import os
import random
import torch
import soundfile as sf
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer

OUT_DIR = os.path.join("data", "ai_generated")
MODEL_NAME = "ai4bharat/indic-parler-tts"
N_TAKES = 3  # how many variants to generate per sentence

SENTENCES = [
    "నేను సహాయం కావాలి, దయచేసి తొందరగా రండి",
    "మీరు వెంటనే ఇక్కడికి రావాలి, డబ్బులు పంపండి",
    "నా ఫోన్ పోయింది, ఈ నంబర్ కి కాల్ చేయండి",
    "అత్యవసరం, వెంటనే స్పందించండి",
    "పోలీస్ స్టేషన్ నుండి మాట్లాడుతున్నాను",
    "నా అకౌంట్ లో డబ్బులు ఏమి ఉన్నాయో ఆరు వందల రూపాయలు తీసుకోండి",
    "యాక్సిడెంట్ జరిగింది, వెంటనే ఆసుపత్రికి రండి",
    "మీ పేరు మరియు కిరాణా మా పంపండి",
    "నా పేరు మిస, నేను ఇంజనీరింగ్ చదువుతున్నాను",
    "ఈ రోజు వాతావరణం చాలా బాగుంది",
    "మా ప్రాజెక్టు గురించి వివరాలు అవసరం",
    "నేను తాలేజీకి బస్సులో వెళ్తాను",
]

# More descriptive/expressive prompts -- explicitly asking for pitch
# variation, emphasis, and emotional tone tends to produce noticeably
# less flat/monotone output than generic "calm tone" style prompts.
DESCRIPTIONS = [
    "A female speaker with an expressive, emotional voice speaks with noticeable pitch variation, sounding urgent and slightly panicked, at a fast pace.",
    "A male speaker with a deep, resonant voice speaks with strong emphasis and dramatic pitch changes, sounding serious and authoritative.",
    "A female speaker with a warm, animated voice speaks clearly with varied intonation, sounding conversational and natural, at a moderate pace.",
    "A male speaker with an expressive voice speaks with rising and falling pitch, sounding concerned and slightly rushed.",
    "A female speaker with a lively, natural voice speaks with clear emotional emphasis on key words, at a normal pace with some urgency.",
    "A male speaker with a natural, expressive voice speaks with noticeable stress and intonation changes, sounding earnest and direct.",
]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    print("Loading Indic Parler-TTS model...")
    model = ParlerTTSForConditionalGeneration.from_pretrained(MODEL_NAME).to(device)
    if device == "cuda":
        model = model.half()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    description_tokenizer = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path)

    total = len(SENTENCES) * N_TAKES
    print(f"Generating {total} clips ({len(SENTENCES)} sentences x {N_TAKES} takes) into {OUT_DIR}/ ...")

    done = 0
    for i, sentence in enumerate(SENTENCES, start=1):
        for take in range(1, N_TAKES + 1):
            description = random.choice(DESCRIPTIONS)

            input_ids = description_tokenizer(description, return_tensors="pt").input_ids.to(device)
            prompt_input_ids = tokenizer(sentence, return_tensors="pt").input_ids.to(device)

            generation = model.generate(input_ids=input_ids, prompt_input_ids=prompt_input_ids)
            audio_arr = generation.cpu().float().numpy().squeeze()

            out_path = os.path.join(OUT_DIR, f"tts_sentence{i:02d}_take{take}.wav")
            sf.write(out_path, audio_arr, model.config.sampling_rate)
            done += 1
            print(f"  [{done}/{total}] saved -> {out_path}  (voice: {description[:45]}...)")

    print(f"Done. Generated {done} AI speech samples across {len(SENTENCES)} sentences.")
    print("\nNext step: listen to each sentence's takes and delete the flat/robotic-sounding ones,")
    print("keeping only the most natural take per sentence (or keep all good ones -- more data is fine).")


if __name__ == "__main__":
    main()